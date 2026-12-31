"""Tests for core-library streaming support."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

from manolo_bot.ai.config import BotConfig
from manolo_bot.ai.history_policy import FullTracePolicy
from manolo_bot.ai.llmagent import LLMAgent
from manolo_bot.ai.llmbot import LLMBot
from manolo_bot.ai.llmdeepagent import LLMDeepAgent
from manolo_bot.ai.streaming import (
    Done,
    ImageResult,
    NoAnswer,
    TextDelta,
    classify_response_content,
    extract_text,
    probe_response_marker,
)
from manolo_bot.storage.messages.memory_storage import MemoryMessagesStorage

PLACEHOLDERS = {"😐", "😶", "😳", "😕", "😑"}


def _make_config(**overrides) -> BotConfig:
    defaults = dict(
        bot_uuid="stream-test-bot",
        bot_name="TestBot",
        bot_username="test_bot",
        bot_token="123456:ABC",
        user_id=0,
        use_tools=False,
        enable_mcp=False,
        mcp_servers_config={},
        context_max_tokens=4000,
        context_summarization=False,
        web_content_request_timeout=30,
        can_use_tavily_search=False,
        max_document_size=10 * 1024 * 1024,
        max_voice_size=10 * 1024 * 1024,
    )
    defaults.update(overrides)
    return BotConfig(**defaults)


class FakeStreamingLLM:
    """Minimal chat-model stand-in that streams batches of AIMessageChunks."""

    def __init__(self, batches):
        self.batches = list(batches)
        self.calls = []

    async def astream(self, messages, config=None, **kwargs):
        self.calls.append((messages, config))
        batch = self.batches.pop(0) if self.batches else []
        for chunk in batch:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def bind_tools(self, tools):
        return self


def _chunks(*parts: str) -> list[AIMessageChunk]:
    return [AIMessageChunk(content=part) for part in parts]


class FakeAgent:
    """Minimal LangGraph agent stand-in implementing astream(messages/values)."""

    def __init__(self, chunks, suffix_messages=None, extra_message_events=()):
        self.chunks = list(chunks)
        self.suffix = list(suffix_messages or [])
        self.extra_message_events = list(extra_message_events)
        self.calls = []

    async def astream(self, payload, config=None, stream_mode=None):
        self.calls.append({"payload": payload, "config": config, "stream_mode": stream_mode})
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                # Emit any earlier chunks were already yielded before the error.
                raise chunk
            yield "messages", (AIMessageChunk(content=chunk), {"langgraph_node": "model"})
        for event_message, metadata in self.extra_message_events:
            yield "messages", (event_message, metadata)
        yield "values", {"messages": [*payload["messages"], *self.suffix]}


class _StreamingTestBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.storage = MemoryMessagesStorage(bot_uuid="stream-test-bot", chat_id=1001)
        await self.storage.clear_messages()
        self.config = _make_config()
        self.system = [SystemMessage(content="You are helpful.")]

    def make_bot(self, llm=None) -> LLMBot:
        return LLMBot(
            llm or FakeStreamingLLM([]),
            self.config,
            self.system,
            self.storage,
        )

    def make_agent(self, agent=None, **kwargs) -> LLMAgent:
        instance = LLMAgent(
            FakeStreamingLLM([]),
            self.config,
            self.system,
            self.storage,
            **kwargs,
        )
        instance.agent = agent
        return instance

    async def collect(self, stream) -> list:
        return [event async for event in stream]


class TestStreamingHelpers(unittest.TestCase):
    def test_extract_text_handles_string_and_blocks(self) -> None:
        self.assertEqual(extract_text("hello"), "hello")
        content = [
            {"type": "text", "text": "A"},
            {"type": "thinking", "thinking": "secret"},
            {"type": "tool_use", "name": "search", "input": {}},
            "B",
        ]
        self.assertEqual(extract_text(content), "AB")
        self.assertEqual(extract_text(None), "")

    def test_probe_response_marker_states(self) -> None:
        self.assertEqual(probe_response_marker("GENERATE_"), ("hold", None))
        self.assertEqual(probe_response_marker("GENERATE_IMAGE a cat"), ("match", "GENERATE_IMAGE"))
        self.assertEqual(probe_response_marker("GENERATE_IMAGES a cat"), ("no_match", None))
        self.assertEqual(probe_response_marker("No_ANSWER"), ("no_match", None))
        self.assertEqual(probe_response_marker("  NO_ANSWER"), ("hold", None))
        self.assertEqual(probe_response_marker("  NO_ANSWER "), ("match", "NO_ANSWER"))
        self.assertEqual(probe_response_marker("NO_ANSWER", final=True), ("match", "NO_ANSWER"))
        self.assertEqual(probe_response_marker("NO_ANSWER", final=False), ("hold", None))

    def test_classify_response_content(self) -> None:
        self.assertEqual(classify_response_content("GENERATE_IMAGE cat"), ("image", "GENERATE_IMAGE"))
        self.assertEqual(
            classify_response_content("\nWEBCONTENT_OPINION https://example.com"),
            ("webcontent", "WEBCONTENT_OPINION"),
        )
        self.assertEqual(classify_response_content("NO_ANSWER"), ("no_answer", "NO_ANSWER"))
        self.assertEqual(classify_response_content("hello NO_ANSWER"), ("text", None))


class TestLLMBotStreaming(_StreamingTestBase):
    async def test_stream_normal_text_and_persist(self) -> None:
        llm = FakeStreamingLLM([_chunks("Hel", "lo!", " How are you?")])
        bot = self.make_bot(llm)

        events = await self.collect(bot.answer_message_stream(1001, "hi"))

        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Hello! How are you?")
        self.assertIsInstance(events[-1], Done)
        self.assertEqual(events[-1].message.content, "Hello! How are you?")
        self.assertEqual(events[-1].response, {"type": "text", "data": "Hello! How are you?"})
        messages = self.storage.messages
        self.assertIsInstance(messages[0], HumanMessage)
        self.assertIsInstance(messages[1], AIMessage)
        self.assertEqual(messages[1].content, "Hello! How are you?")

    async def test_raw_stream_without_postprocess_does_not_persist_final(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("NO_ANSWER")]))

        events = await self.collect(bot.answer_message_stream(1001, "hi", postprocess=False))

        self.assertEqual([e.text for e in events if isinstance(e, TextDelta)], ["NO_ANSWER"])
        self.assertIsInstance(events[-1], Done)
        self.assertIsNone(events[-1].response)
        # Raw mode leaves final persistence to the caller, like answer_message.
        self.assertEqual(len(self.storage.messages), 1)
        self.assertIsInstance(self.storage.messages[0], HumanMessage)

    async def test_marker_split_across_chunks_no_answer(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("N", "O_AN", "SWER")]))

        events = await self.collect(bot.answer_message_stream(1001, "hi"))

        self.assertFalse(any(isinstance(e, TextDelta) for e in events))
        no_answer = [e for e in events if isinstance(e, NoAnswer)]
        self.assertEqual(len(no_answer), 1)
        self.assertFalse(no_answer[0].silent)
        done = events[-1]
        self.assertIsInstance(done, Done)
        self.assertIn(done.response["data"], PLACEHOLDERS)
        self.assertEqual(self.storage.messages[-1].content, "NO_ANSWER")

    async def test_silent_no_answer(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("NO_ANSWER")]))

        events = await self.collect(bot.answer_message_stream(1001, "hi", silent_on_no_answer=True))

        self.assertEqual(events, [NoAnswer(silent=True), Done(events[-1].message, None)])
        self.assertIsNone(events[-1].response)
        self.assertEqual(self.storage.messages[-1].content, "NO_ANSWER")

    async def test_prefix_divergence_flushes_buffer_and_ignores_later_marker(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("N", "ot really NO_ANSWER")]))

        events = await self.collect(bot.answer_message_stream(1001, "hi"))

        self.assertFalse(any(isinstance(e, NoAnswer) for e in events))
        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Not really NO_ANSWER")
        self.assertEqual(events[-1].response, {"type": "text", "data": "Not really NO_ANSWER"})

    async def test_generate_image_branch(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("GENERATE_", "IMAGE a cat")]))
        bot.generate_image = AsyncMock(return_value="base64-image")

        events = await self.collect(bot.answer_message_stream(1001, "draw a cat"))

        bot.generate_image.assert_awaited_once_with("a cat")
        self.assertFalse(any(isinstance(e, TextDelta) for e in events))
        image_events = [e for e in events if isinstance(e, ImageResult)]
        self.assertEqual(image_events, [ImageResult(data="base64-image")])
        self.assertEqual(events[-1].response, {"type": "image", "data": "base64-image"})
        self.assertEqual(self.storage.messages[-1].content, "GENERATE_IMAGE a cat")

    async def test_webcontent_branch_emits_resolved_text(self) -> None:
        content = "WEBCONTENT_RESUME https://example.com"
        bot = self.make_bot(FakeStreamingLLM([_chunks(content)]))
        bot.answer_webcontent = AsyncMock(return_value="Resolved summary")

        events = await self.collect(bot.answer_message_stream(1001, "resume it"))

        bot.answer_webcontent.assert_awaited_once_with("resume it", content)
        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual(deltas, ["Resolved summary"])
        self.assertEqual(events[-1].response, {"type": "text", "data": "Resolved summary"})
        self.assertEqual(self.storage.messages[-1].content, "Resolved summary")

    async def test_tool_round_preserves_history_and_streams_second_answer(self) -> None:
        tool_call_chunk = AIMessageChunk(
            content="",
            tool_call_chunks=[
                {
                    "name": "lookup",
                    "args": '{"q": "x"}',
                    "id": "call-1",
                    "index": 0,
                    "type": "tool_call_chunk",
                }
            ],
        )
        first_batch = [AIMessageChunk(content="Checking "), tool_call_chunk]
        second_batch = _chunks("Result")
        llm = FakeStreamingLLM([first_batch, second_batch])
        bot = self.make_bot(llm)
        fake_tool = MagicMock()
        fake_tool.ainvoke = AsyncMock(return_value=ToolMessage(content="tool-output", tool_call_id="call-1"))

        with patch("manolo_bot.ai.llmbot.get_tool", return_value=fake_tool):
            events = await self.collect(bot.answer_message_stream(1001, "do it"))

        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Checking Result")
        self.assertEqual(events[-1].message.content, "Result")
        messages = self.storage.messages
        self.assertIsInstance(messages[1], AIMessage)
        self.assertTrue(messages[1].tool_calls)
        self.assertIsInstance(messages[2], ToolMessage)
        self.assertEqual(messages[3].content, "Result")

    async def test_early_close_does_not_persist_assistant_message(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([_chunks("Hello", " world")]))
        stream = bot.answer_message_stream(1001, "hi")

        first = await stream.__anext__()
        self.assertEqual(first, TextDelta("Hello"))
        await stream.aclose()

        self.assertEqual(len(self.storage.messages), 1)
        self.assertIsInstance(self.storage.messages[0], HumanMessage)

    async def test_mid_stream_error_propagates_without_persisting_final(self) -> None:
        bot = self.make_bot(FakeStreamingLLM([[AIMessageChunk(content="Hello"), RuntimeError("boom")]]))

        with self.assertRaises(RuntimeError):
            await self.collect(bot.answer_message_stream(1001, "hi"))

        self.assertEqual(len(self.storage.messages), 1)
        self.assertIsInstance(self.storage.messages[0], HumanMessage)


class TestLLMAgentStreaming(_StreamingTestBase):
    async def test_stream_agent_parity_with_answer_message(self) -> None:
        fake_agent = FakeAgent(
            chunks=["Hel", "lo"],
            suffix_messages=[AIMessage(content="Hello")],
        )
        agent = self.make_agent(fake_agent, schedule_scope="scope-1")

        events = await self.collect(agent.answer_message_stream(1001, "hi"))

        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Hello")
        self.assertEqual(events[-1].message.content, "Hello")
        self.assertEqual(events[-1].response, {"type": "text", "data": "Hello"})
        self.assertEqual(self.storage.messages[-1].content, "Hello")
        call = fake_agent.calls[0]
        self.assertEqual(call["stream_mode"], ["messages", "values"])
        self.assertEqual(call["config"]["metadata"]["chat_id"], 1001)
        self.assertEqual(call["config"]["metadata"]["schedule_scope"], "scope-1")

    async def test_agent_stream_ignores_non_ai_message_chunks(self) -> None:
        fake_agent = FakeAgent(
            chunks=["Visible"],
            suffix_messages=[AIMessage(content="Visible")],
            extra_message_events=[
                (
                    ToolMessage(content="tool output", tool_call_id="call-1"),
                    {"langgraph_node": "tools"},
                )
            ],
        )
        agent = self.make_agent(fake_agent)

        events = await self.collect(agent.answer_message_stream(1001, "hi"))

        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Visible")

    async def test_full_trace_policy_stages_trace_before_final(self) -> None:
        tool_call = {
            "name": "lookup",
            "args": {"q": "x"},
            "id": "call-1",
            "type": "tool_call",
        }
        fake_agent = FakeAgent(
            chunks=["working", "done"],
            suffix_messages=[
                AIMessage(content="", tool_calls=[tool_call]),
                ToolMessage(content="tool-output", tool_call_id="call-1"),
                AIMessage(content="Done"),
            ],
        )
        agent = self.make_agent(fake_agent, history_policy=FullTracePolicy())

        events = await self.collect(agent.answer_message_stream(1001, "hi"))

        self.assertEqual(events[-1].message.content, "Done")
        messages = self.storage.messages
        self.assertIsInstance(messages[0], HumanMessage)
        self.assertTrue(messages[1].tool_calls)
        self.assertIsInstance(messages[2], ToolMessage)
        self.assertEqual(messages[3].content, "Done")

    async def test_agent_stream_without_values_state_raises(self) -> None:
        class NoValuesAgent:
            async def astream(self, payload, config=None, stream_mode=None):
                yield "messages", (AIMessageChunk(content="Hi"), {"langgraph_node": "model"})

        agent = self.make_agent(NoValuesAgent())

        with self.assertRaises(RuntimeError):
            await self.collect(agent.answer_message_stream(1001, "hi"))

    async def test_deep_agent_inherits_streaming(self) -> None:
        fake_agent = FakeAgent(chunks=["Deep", " answer"], suffix_messages=[AIMessage(content="Deep answer")])
        deep_agent = LLMDeepAgent(
            FakeStreamingLLM([]),
            self.config,
            self.system,
            self.storage,
        )
        deep_agent.agent = fake_agent

        events = await self.collect(deep_agent.answer_message_stream(1001, "hi"))

        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        self.assertEqual("".join(deltas), "Deep answer")
        self.assertEqual(events[-1].message.content, "Deep answer")

    async def test_scheduled_stream_strips_echoed_trigger_marker_and_id(self) -> None:
        echoed = "[SCHEDULED ACTION TRIGGERED] id=abc123 Hello from schedule"
        fake_agent = FakeAgent(
            chunks=["[SCHEDULED ACTION ", "TRIGGERED] id=abc123 ", "Hello from schedule"],
            suffix_messages=[AIMessage(content=echoed)],
        )
        agent = self.make_agent(fake_agent)

        events = await self.collect(agent.answer_scheduled_action_stream(1001, "say hello", "abc123"))

        self.assertEqual(events[-1].message.content, "Hello from schedule")
        self.assertEqual(events[-1].response, {"type": "text", "data": "Hello from schedule"})
        self.assertEqual("".join(e.text for e in events if isinstance(e, TextDelta)), "Hello from schedule")
        self.assertTrue(self.storage.messages[0].content.startswith("[SCHEDULED ACTION TRIGGERED]"))
        self.assertEqual(self.storage.messages[-1].content, "Hello from schedule")

    async def test_scheduled_stream_forwards_non_trigger_answer(self) -> None:
        fake_agent = FakeAgent(
            chunks=["[not ", "a trigger] hello"],
            suffix_messages=[AIMessage(content="[not a trigger] hello")],
        )
        agent = self.make_agent(fake_agent)

        events = await self.collect(agent.answer_scheduled_action_stream(1001, "prompt"))

        self.assertEqual(
            "".join(e.text for e in events if isinstance(e, TextDelta)),
            "[not a trigger] hello",
        )
        self.assertEqual(events[-1].message.content, "[not a trigger] hello")

    async def test_scheduled_stream_strips_trigger_before_no_answer_postprocess(self) -> None:
        echoed = "[SCHEDULED ACTION TRIGGERED] id=abc123 NO_ANSWER"
        fake_agent = FakeAgent(
            chunks=[echoed],
            suffix_messages=[AIMessage(content=echoed)],
        )
        agent = self.make_agent(fake_agent)

        events = await self.collect(
            agent.answer_scheduled_action_stream(1001, "prompt", "abc123", silent_on_no_answer=True)
        )

        self.assertIn(NoAnswer(silent=True), events)
        self.assertFalse(any(isinstance(e, TextDelta) for e in events))
        self.assertEqual(self.storage.messages[-1].content, "NO_ANSWER")


if __name__ == "__main__":
    unittest.main()
