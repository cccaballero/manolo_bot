import base64
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from typing import TYPE_CHECKING

import aiohttp
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from manolo_bot.ai.config import BotConfig
from manolo_bot.ai.document_loaders import DocumentLoader, UnsupportedFileError
from manolo_bot.ai.llmbot import FileTooLargeError, LLMBot
from manolo_bot.ai.streaming import NO_ANSWER_MARKER, StreamEvent, TextDelta, _RawDone, extract_text
from manolo_bot.scheduler.base import SCHEDULED_TRIGGER_PREFIX, strip_trigger_marker
from manolo_bot.storage.documents.base import BaseDocumentStorage
from manolo_bot.storage.messages.base import BaseMessagesStorage

if TYPE_CHECKING:
    from manolo_bot.ai.history_policy import BaseHistoryPolicy
    from manolo_bot.rag.base import BaseRAGBackend
    from manolo_bot.rag.sources import RAGSource
    from manolo_bot.scheduler.service import SchedulerService


class LLMAgent(LLMBot):
    """
    Advanced Telegram LLM Chat Bot using a LangGraph-based agent.

    This bot can use tools and dynamically integrate with MCP servers.
    """

    bind_tools_on_init = False

    def _base_messages(self) -> list[BaseMessage]:
        """Hook for subclasses to customise the messages prepended before every agent call."""
        return self.system_instructions

    def __init__(
        self,
        llm: BaseChatModel,
        bot_config: BotConfig,
        system_instructions: list[BaseMessage],
        messages_storage: BaseMessagesStorage,
        tools: list[BaseTool] | None = None,
        documents_storage: BaseDocumentStorage | None = None,
        system_instructions_mapping=None,
        rag_backend: "BaseRAGBackend | None" = None,
        rag_sources: "Sequence[RAGSource] | None" = None,
        history_policy: "BaseHistoryPolicy | None" = None,
        scheduler: "SchedulerService | None" = None,
        schedule_scope: str | int | None = None,
    ) -> None:
        super().__init__(
            llm,
            bot_config,
            system_instructions,
            messages_storage,
            tools=tools,
            documents_storage=documents_storage,
            system_instructions_mapping=system_instructions_mapping,
        )
        # Don't create agent yet - wait for async initialization
        self.agent = None
        # First-class RAG backend (appended as a retriever tool at init time,
        # separate from the `tools=` custom-tools channel).
        self._rag_backend = rag_backend
        # Structured sources for tool naming/scoping; the library channel owns
        # records explicitly (env strings never reach the agents).
        self._rag_sources = rag_sources
        # History policy for agent loop traces (lazy import to avoid cycles;
        # None keeps backward compat by defaulting to FinalOnlyPolicy).
        if history_policy is None:
            from manolo_bot.ai.history_policy import FinalOnlyPolicy

            history_policy = FinalOnlyPolicy()
        self.history_policy = history_policy
        # Chat-scoped scheduler service (appended as tools at init time; None
        # keeps scheduling disabled without touching the custom-tools channel).
        self._scheduler = scheduler
        # Scheduler scopes are opaque strings; when unset the agents fall back
        # to the conversation storage key (see _compose_system_instructions)
        # and no schedule_scope metadata is injected.
        if schedule_scope is None:
            self._schedule_scope: str | None = None
        else:
            # Same canonical form as normalize_scope() in the scheduler: a
            # padded value must not become a distinct scope.
            normalized_scope = str(schedule_scope).strip()
            self._schedule_scope = normalized_scope or None
        # Keep the caller's untouched instructions so feature prompts can be
        # recomposed without duplicating (e.g. after a refresh).
        self._base_system_instructions = list(system_instructions)

    def _stage_agent_trace(self, full: list[BaseMessage], sent_len: int) -> BaseMessage:
        """Apply history policy to the agent tail and stage it for persistence.

        ``full`` is ``result["messages"]`` and ``tail = full[sent_len:]`` is
        the new loop trace. Persists all selected messages EXCEPT the last
        one and returns the last: the final message is left for
        ``LLMBot.postprocess_response`` to persist (it owns the text-only
        ``AIMessage`` write in main.py flow), avoiding a double-persist.
        Falls back to ``full[-1]`` when the policy selects nothing.
        """
        tail = full[sent_len:]
        selected = self.history_policy.select(tail)
        if not selected:
            return full[-1]
        for m in selected[:-1]:
            self.messages_storage.add_message(m)
        return selected[-1]

    @staticmethod
    def _strip_scheduled_trigger_echo(response: BaseMessage) -> BaseMessage:
        """Remove a leading trigger marker the model may have echoed.

        The marker is an internal routing signal, not chat content. Models
        occasionally copy it (and the action id) into the first line of their
        answer; strip it before it reaches the chat or the stored history.
        """
        if not isinstance(response, AIMessage):
            return response
        content = response.content
        if isinstance(content, str):
            cleaned = strip_trigger_marker(content)
            return response if cleaned == content else response.model_copy(update={"content": cleaned})
        if isinstance(content, list):
            blocks = []
            stripped = False
            for block in content:
                if not stripped and isinstance(block, str):
                    cleaned = strip_trigger_marker(block)
                    stripped = cleaned != block
                    blocks.append(cleaned if stripped else block)
                elif not stripped and isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    cleaned = strip_trigger_marker(text)
                    if cleaned != text:
                        block = {**block, "text": cleaned}
                        stripped = True
                    blocks.append(block)
                else:
                    blocks.append(block)
            if stripped:
                return response.model_copy(update={"content": blocks})
        return response

    def _get_langchain_config(self, chat_id: str | int) -> RunnableConfig:
        """Add the opaque scheduler scope to the config metadata when set.

        Scheduler tools resolve their scope from ``metadata["schedule_scope"]``
        first, falling back to ``metadata["chat_id"]``. ``super()`` returns a
        fresh dict, so the mutation below never touches shared state.
        """
        config = super()._get_langchain_config(chat_id)
        if self._schedule_scope is not None:
            config["metadata"]["schedule_scope"] = self._schedule_scope
        return config

    def _resolve_rag_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        """Append global + per-source RAG retriever tools (each skips on MCP clash)."""
        if self._rag_backend is None:
            return tools
        from manolo_bot.rag.base import RAG_TOOL_NAME
        from manolo_bot.rag.prompting import build_rag_tool_description

        sources = list(self._rag_sources or [])
        resolved = tools
        if any(getattr(t, "name", None) == RAG_TOOL_NAME for t in resolved):
            logging.info("RAG tool %r already provided (e.g. by MCP); skipping backend tool", RAG_TOOL_NAME)
        else:
            description = build_rag_tool_description(sources)
            resolved = resolved + [self._rag_backend.as_tool(RAG_TOOL_NAME, description)]
        for tool in self._rag_backend.as_source_tools(sources):
            if any(getattr(t, "name", None) == tool.name for t in resolved):
                logging.info("RAG tool %r already provided (e.g. by MCP); skipping backend tool", tool.name)
                continue
            resolved = resolved + [tool]
        return resolved

    def _resolve_scheduler_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        """Append the scheduler tools (each skips on a same-named MCP/custom tool).

        Always builds a new list when a scheduler is present so neither the
        caller's list nor ``self.tools`` is mutated.
        """
        if self._scheduler is None:
            return tools
        resolved = list(tools)
        for tool in self._scheduler.as_tools():
            if any(getattr(t, "name", None) == tool.name for t in resolved):
                logging.info("Scheduler tool %r already provided (e.g. by MCP); skipping service tool", tool.name)
                continue
            resolved.append(tool)
        return resolved

    async def _compose_system_instructions(self) -> list[BaseMessage]:
        """Assemble the caller's instructions plus injected feature prompts.

        Feature wording is owned by the backend/service (``as_instructions``),
        so library users customize it by subclassing those classes instead of
        rebuilding prompt strings by hand.
        """
        base = list(self._base_system_instructions)
        if not base:
            return base
        first = base[0]
        if not isinstance(first, SystemMessage) or not isinstance(first.content, str):
            return base

        content = first.content
        if self._rag_backend is not None:
            content += self._rag_backend.as_instructions(self._rag_sources or [])
        if self._scheduler is not None:
            scope = self._schedule_scope if self._schedule_scope is not None else self.messages_storage.chat_id
            content += self._scheduler.as_instructions()
            try:
                content += await self._scheduler.active_instructions(str(scope))
            except Exception:
                logging.exception("Failed to load active schedules for chat %s", scope)
        return [first.model_copy(update={"content": content}), *base[1:]]

    async def initialize_async_resources(self) -> None:
        """Initialize async resources and create agent with all tools."""
        await super().initialize_async_resources()
        self._system_instructions = await self._compose_system_instructions()

        # Create agent with all tools (custom + MCP)
        from manolo_bot.ai.tools import get_all_tools

        # Use the tools passed in __init__ if available, otherwise get default ones
        tools = await get_all_tools(
            self._mcp_manager, self.bot_config, document_storage=self.documents_storage, custom_tools=self.tools
        )
        tools = self._resolve_rag_tools(tools)
        tools = self._resolve_scheduler_tools(tools)

        self.agent = create_agent(
            model=self.llm,
            tools=tools,
        )
        logging.debug(f"Agent created with {len(tools)} tools")

    # is probably better to not use the agent for this
    # def generate_feedback_message(self, prompt: str, max_length: int = 200) -> str:
    #     logging.debug("Generating feedback message")
    #
    #     response = self.agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    #
    #     # Clean up the response if needed
    #     feedback_message = response["messages"][-1].content.strip()
    #
    #     # Ensure the message isn't too long
    #     if len(feedback_message) > max_length:
    #         feedback_message = feedback_message[: max_length - 3] + "..."
    #
    #     logging.debug(f"Generated feedback message: {feedback_message}")
    #     return feedback_message

    async def answer_message(self, chat_id: str | int, message: str) -> BaseMessage:
        self.messages_storage.add_message(HumanMessage(content=message))
        await self.truncate_chat_context()

        config = self._get_langchain_config(chat_id)
        sent = self._base_messages() + self.messages_storage.messages
        sent_len = len(sent)
        result = await self.agent.ainvoke(
            {"messages": sent},
            config=config,
        )
        full = result["messages"]
        return self._stage_agent_trace(full, sent_len)

    async def _stream_answer_body(self, chat_id: str | int) -> AsyncIterator[StreamEvent | _RawDone]:
        """Stream the LangGraph agent turn and stage its final trace.

        Token deltas come from ``stream_mode="messages"``; the authoritative
        final message list comes from the last ``"values"`` event so the
        configured history policy stages the same trace as ``answer_message``.
        """
        config = self._get_langchain_config(chat_id)
        sent = self._base_messages() + self.messages_storage.messages
        sent_len = len(sent)
        final_state: dict | None = None
        async for item in self.agent.astream(
            {"messages": sent},
            config=config,
            stream_mode=["messages", "values"],
        ):
            if not (isinstance(item, tuple) and len(item) == 2):
                continue
            mode, data = item
            if mode == "messages":
                chunk, _metadata = data
                if isinstance(chunk, AIMessage):
                    text = extract_text(getattr(chunk, "content", ""))
                    if text:
                        yield TextDelta(text)
            elif mode == "values":
                final_state = data

        if not isinstance(final_state, dict) or "messages" not in final_state:
            raise RuntimeError("Agent stream ended without a final values state")
        response = self._stage_agent_trace(final_state["messages"], sent_len)
        yield _RawDone(message=response)

    async def answer_scheduled_action_stream(
        self,
        chat_id: str | int,
        prompt: str,
        action_id: str | None = None,
        *,
        postprocess: bool = True,
        silent_on_no_answer: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a fired scheduled action turn, stripping an echoed trigger marker.

        Mirrors :meth:`answer_message_stream` for the scheduled trigger prompt.
        The internal ``[SCHEDULED ACTION TRIGGERED]`` marker (and optional action
        id) is stripped from both streamed deltas and the final message before
        post-processing/persistence.
        """
        marker = SCHEDULED_TRIGGER_PREFIX
        if action_id:
            marker = f"{marker}id={action_id} "
        self.messages_storage.add_message(HumanMessage(content=f"{marker}{prompt}"))
        await self.truncate_chat_context()
        stripped = self._strip_scheduled_trigger_stream(self._stream_answer_body(chat_id))
        if postprocess:
            stream = self._stream_with_postprocess(
                stripped,
                message_text=prompt,
                chat_id=chat_id,
                silent_on_no_answer=silent_on_no_answer,
            )
        else:
            stream = self._stream_raw_public(stripped)
        async with aclosing(stream):
            async for event in stream:
                yield event

    async def _strip_scheduled_trigger_stream(
        self, raw_stream: AsyncIterator[StreamEvent | _RawDone]
    ) -> AsyncIterator[StreamEvent | _RawDone]:
        """Streaming counterpart of :func:`strip_trigger_marker`.

        Holds only the leading text that could still be an echoed
        ``[SCHEDULED ACTION TRIGGERED]`` marker plus optional action id; once
        it diverges, the buffer is flushed and later deltas pass through.
        The final message is stripped with the existing helper for parity.
        """
        literal = SCHEDULED_TRIGGER_PREFIX.strip()
        lower_literal = literal.lower()
        hex_digits = "0123456789abcdefABCDEF"
        state = "prefix"
        buffer = ""
        async with aclosing(raw_stream):
            async for event in raw_stream:
                if isinstance(event, _RawDone):
                    if state == "prefix" and buffer:
                        yield TextDelta(buffer)
                    elif state == "after_marker":
                        remainder = strip_trigger_marker(literal + buffer)
                        if remainder:
                            yield TextDelta(remainder)
                    # "strip_ws" drops trailing whitespace consumed after an id.
                    yield _RawDone(message=self._strip_scheduled_trigger_echo(event.message))
                    continue
                if not isinstance(event, TextDelta):
                    yield event
                    continue
                if state == "pass":
                    yield event
                    continue
                buffer += event.text
                while True:
                    if state == "prefix":
                        probe = buffer.lstrip()
                        if not probe:
                            break
                        lower_probe = probe.lower()
                        if len(probe) < len(literal) and lower_literal.startswith(lower_probe):
                            break
                        if lower_probe.startswith(lower_literal):
                            buffer = probe[len(literal) :]
                            state = "after_marker"
                            continue
                        yield TextDelta(buffer)
                        buffer = ""
                        state = "pass"
                        break
                    if state == "after_marker":
                        ls = buffer.lstrip()
                        if not ls:
                            break
                        ls_lower = ls.lower()
                        if ls_lower.startswith("id="):
                            if len(ls) == 3:
                                break
                            if ls[3].isspace():
                                yield TextDelta(ls)
                                buffer = ""
                                state = "pass"
                                break
                            ws_idx = next((i for i in range(3, len(ls)) if ls[i].isspace()), None)
                            if ws_idx is None:
                                break
                            remainder = ls[ws_idx:].lstrip()
                            buffer = ""
                            if remainder:
                                yield TextDelta(remainder)
                                state = "pass"
                            else:
                                state = "strip_ws"
                            break
                        if ls_lower in ("i", "id"):
                            break
                        is_hex = all(c in hex_digits for c in ls)
                        if is_hex and len(ls) < 32:
                            break
                        if len(ls) >= 32 and all(c in hex_digits for c in ls[:32]):
                            remainder = ls[32:].lstrip()
                            buffer = ""
                            if remainder:
                                yield TextDelta(remainder)
                                state = "pass"
                            else:
                                state = "strip_ws"
                            break
                        yield TextDelta(ls)
                        buffer = ""
                        state = "pass"
                        break
                    if state == "strip_ws":
                        stripped = buffer.lstrip()
                        buffer = ""
                        if not stripped:
                            break
                        yield TextDelta(stripped)
                        state = "pass"
                        break

    async def answer_scheduled_action(
        self, chat_id: str | int, prompt: str, action_id: str | None = None
    ) -> BaseMessage:
        """Run a fired scheduled action as an agent turn in ``chat_id``.

        The prompt is prefixed with :data:`SCHEDULED_TRIGGER_PREFIX` so the
        model can tell it apart from a user message (the system prompt
        explains that such a turn is a commitment made earlier). When
        ``action_id`` is provided it is embedded in the marker so the model can
        cancel that exact action without listing first.
        """
        marker = SCHEDULED_TRIGGER_PREFIX
        if action_id:
            marker = f"{marker}id={action_id} "
        response = await self.answer_message(chat_id, f"{marker}{prompt}")
        return self._strip_scheduled_trigger_echo(response)

    async def answer_image_message(self, chat_id: str | int, text: str, image: str) -> BaseMessage:
        """
        Answer an image message.
        :param chat_id: Chat or storage key
        :param text: Text to answer
        :param image: Image to answer
        :return: Response
        """
        logging.debug(f"Image message: {text}")

        try:
            async with aiohttp.ClientSession() as session:
                timeout = self._get_session_timeout()

                async with session.get(image, timeout=timeout, headers=self._download_headers()) as response:
                    response.raise_for_status()
                    image_bytes = await response.read()
                    image_data = base64.b64encode(image_bytes).decode("utf-8")

                llm_message = HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": text,
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                        },
                    ]
                )
                self.messages_storage.add_message(llm_message)
                await self.truncate_chat_context()
                config = self._get_langchain_config(chat_id)
                # Preserve existing behavior: image path omits _base_messages().
                sent_messages = self.messages_storage.messages
                sent_len = len(sent_messages)
                result = await self.agent.ainvoke({"messages": sent_messages}, config=config)
                full = result["messages"]
                response = self._stage_agent_trace(full, sent_len)
        except (aiohttp.ClientError, Exception) as e:
            if isinstance(e, aiohttp.ClientError):
                logging.error(f"Failed to get image: {image}")
            logging.exception(e)
            response = BaseMessage(content=NO_ANSWER_MARKER, type="text")

        logging.debug(f"Image message response: {response}")
        return response

    async def answer_voice_message(self, chat_id: str | int, text: str, audio: str) -> BaseMessage:
        """
        Answer a voice message.
        :param chat_id: Chat or storage key
        :param text: Text to answer
        :param audio: Audio to answer
        :return: Response
        """
        logging.debug(f"Voice message: {text}")

        try:
            async with aiohttp.ClientSession() as session:
                audio_bytes = await self._download_file(audio, session, size_limit=self.bot_config.max_voice_size)
                audio_data = base64.b64encode(audio_bytes).decode("utf-8")

                llm_message = HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": text,
                        },
                        {
                            "type": "media",
                            "mime_type": "audio/ogg",
                            "data": audio_data,
                        },
                    ]
                )
                self.messages_storage.add_message(llm_message)
                await self.truncate_chat_context()
                config = self._get_langchain_config(chat_id)
                sent = self._base_messages() + self.messages_storage.messages
                sent_len = len(sent)
                result = await self.agent.ainvoke({"messages": sent}, config=config)
                full = result["messages"]
                response = self._stage_agent_trace(full, sent_len)
        except FileTooLargeError:
            error_prompt = (
                f"Generate a brief, friendly response in {self.bot_config.preferred_language} "
                f"explaining that the voice message is too long and you cannot process it. "
                f"Keep it under 150 characters and maintain your character's style."
            )
            feedback = await self.generate_feedback_message(error_prompt, chat_id=chat_id)
            response = AIMessage(content=feedback)
        except (aiohttp.ClientError, Exception) as e:
            if isinstance(e, aiohttp.ClientError):
                logging.error(f"Failed to get audio: {audio}")
            logging.exception(e)
            response = BaseMessage(content=NO_ANSWER_MARKER, type="text")

        logging.debug(f"Voice message response: {response}")
        return response

    async def answer_document_message(
        self, chat_id: str | int, text: str, document_url: str, filename: str
    ) -> BaseMessage:
        """
        Answer a document message using the agent.

        :param chat_id: Chat or storage key
        :param text: Text to answer
        :param document_url: Document URL
        :param filename: Original filename
        :return: Response
        """
        logging.debug(f"Document message: {filename}")

        try:
            doc_key, _ = await self._process_and_store_document(chat_id, document_url, filename)

            # Add a pointer message to history
            pointer_message = HumanMessage(
                content=f"User uploaded a document: {filename}. "
                f"Use the read_document tool with filename '{doc_key}' to access it."
            )
            self.messages_storage.add_message(pointer_message)
            await self.truncate_chat_context()

            # We don't stuff the prompt for the agent, we just add the user message
            # and the agent will use the tool if needed.
            self.messages_storage.add_message(HumanMessage(content=text))

            config = self._get_langchain_config(chat_id)
            sent = self._base_messages() + self.messages_storage.messages
            sent_len = len(sent)
            result = await self.agent.ainvoke({"messages": sent}, config=config)
            full = result["messages"]
            response = self._stage_agent_trace(full, sent_len)
        except UnsupportedFileError:
            extension = filename.split(".")[-1].lower()
            supported = ", ".join([ext.upper() for ext in DocumentLoader.SUPPORTED_EXTENSIONS])
            error_prompt = (
                f"Generate a brief, friendly response in {self.bot_config.preferred_language} "
                f"explaining that you cannot read .{extension} files yet. "
                f"Mention that you support {supported}. "
                f"Keep it under 150 characters and maintain your character's style."
            )
            feedback = await self.generate_feedback_message(error_prompt, chat_id=chat_id)
            response = AIMessage(content=feedback)

        except FileTooLargeError:
            error_prompt = (
                f"Generate a brief, friendly response in {self.bot_config.preferred_language} "
                f"explaining that the document is too large and you cannot process it. "
                f"Keep it under 150 characters and maintain your character's style."
            )
            feedback = await self.generate_feedback_message(error_prompt, chat_id=chat_id)
            response = AIMessage(content=feedback)

        except (aiohttp.ClientError, Exception) as e:
            if isinstance(e, aiohttp.ClientError):
                logging.error(f"Failed to get document: {document_url}")
            logging.exception(e)
            response = BaseMessage(content=NO_ANSWER_MARKER, type="text")

        logging.debug(f"Document message response: {response}")
        return response
