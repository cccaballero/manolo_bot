import base64
import copy
import logging
import re
import secrets
from collections.abc import AsyncIterator
from contextlib import aclosing
from types import TracebackType
from typing import TYPE_CHECKING
from urllib.parse import urljoin

import aiohttp
from google.genai.types import HarmBlockThreshold, HarmCategory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, get_buffer_string
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from manolo_bot.ai.config import BotConfig, LLMConfig
from manolo_bot.ai.document_loaders import DocumentLoader, UnsupportedFileError, clean_text
from manolo_bot.ai.streaming import (
    GENERATE_IMAGE_MARKER,
    NO_ANSWER_MARKER,
    WEBCONTENT_MARKERS,
    Done,
    ImageResult,
    NoAnswer,
    StreamEvent,
    TextDelta,
    _RawDone,
    chunk_to_message,
    classify_response_content,
    extract_text,
    flatten_response_content,
    probe_response_marker,
)
from manolo_bot.ai.tools import get_tool, get_tools
from manolo_bot.storage.documents.utils import generate_document_key
from manolo_bot.storage.messages.base import BaseMessagesStorage, expand_tool_block, find_safe_drop_index

if TYPE_CHECKING:
    from manolo_bot.ai.mcp_manager import MCPManager
    from manolo_bot.storage.documents.base import BaseDocumentStorage


class FileTooLargeError(ValueError):
    """Exception raised when a file exceeds the allowed size."""

    pass


_NO_ANSWER_PLACEHOLDERS = ("😐", "😶", "😳", "😕", "😑")


class LLMBuilder:
    """Factory class for creating LangChain Chat Model instances."""

    def __init__(self, llm_config: LLMConfig) -> None:
        self.llm_config = llm_config

    def _get_rate_limiter(self) -> InMemoryRateLimiter:
        return InMemoryRateLimiter(
            requests_per_second=self.llm_config.rate_limiter_requests_per_second,
            check_every_n_seconds=self.llm_config.rate_limiter_check_every_n_seconds,
            max_bucket_size=self.llm_config.rate_limiter_max_bucket_size,
        )

    def _get_chat_ollama(self) -> ChatOllama:
        return ChatOllama(model=self.llm_config.ollama_model)

    def _get_chat_google_generativeai(self) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=self.llm_config.google_api_model,
            api_key=self.llm_config.google_api_key,
            safety_settings={
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            },
            rate_limiter=self._get_rate_limiter(),
        )

    def _get_chat_openai(self) -> ChatOpenAI:
        api_key = self.llm_config.openai_api_key if self.llm_config.openai_api_key else "not-needed"
        base_url = self.llm_config.openai_api_base_url
        model = self.llm_config.openai_api_model
        params = {
            "openai_api_key": api_key,
        }
        if base_url:
            params["base_url"] = base_url
        if model:
            params["model"] = model
        return ChatOpenAI(rate_limiter=self._get_rate_limiter(), **params)

    def get_llm(self) -> BaseChatModel:
        """
        Creates and returns an instance of the configured LLM.

        :return: A LangChain BaseChatModel instance.
        :raises Exception: If no LLM configuration is found.
        """
        if self.llm_config.ollama_model:
            llm = self._get_chat_ollama()
        elif self.llm_config.google_api_key:
            llm = self._get_chat_google_generativeai()
        elif self.llm_config.openai_api_key or self.llm_config.openai_api_base_url:
            llm = self._get_chat_openai()
        else:
            raise Exception("No LLM backend data found")
        return llm


class LLMBot:
    """
    Base class for a Telegram LLM Chat Bot.

    Handles interaction with the LLM, message processing, and context management.
    """

    bind_tools_on_init = True

    # Content-block types that carry binary payloads inline. ``count_tokens_approximately``
    # flat-rates ``image``/``image_url`` blocks (base64 never measured), but every other
    # dict block is measured with ``len(repr(block))`` — a 2MB base64 audio ``data``
    # payload would otherwise count as ~700k phantom tokens.
    _IMAGE_BLOCK_TYPES = frozenset({"image", "image_url"})
    _MEDIA_BLOCK_TYPES = frozenset({"media", "video", "audio", "file_data", "inline_data", "input_audio", "file"})
    _LARGE_PAYLOAD_KEYS = ("data", "file_data", "inline_data", "input_audio")
    _LARGE_PAYLOAD_THRESHOLD = 1000
    _AUDIO_COUNTING_PLACEHOLDER = "[audio content]"
    _MEDIA_COUNTING_PLACEHOLDER = "[media content]"

    @staticmethod
    def _sanitize_content_block_for_counting(block: object) -> object:
        """Return a counting-safe copy of a single message content block.

        Image blocks are returned as-is (the approximate counter flat-rates them).
        Any other dict block carrying a large binary payload — a ``data`` key (also
        checked one level deep for ``video``/``file``-style nesting) whose string
        value exceeds ``_LARGE_PAYLOAD_THRESHOLD`` chars, or a media-shaped block
        whose ``repr`` is oversized — is replaced with a short text placeholder so
        ``len(repr(block))`` never sees base64. Small blocks pass through untouched.
        """
        if not isinstance(block, dict):
            return block
        block_type = block.get("type", "")
        if block_type in LLMBot._IMAGE_BLOCK_TYPES:
            return block

        def _is_large(value: object) -> bool:
            try:
                return len(str(value)) > LLMBot._LARGE_PAYLOAD_THRESHOLD
            except Exception:
                return True

        for key in LLMBot._LARGE_PAYLOAD_KEYS:
            if key in block and block[key] is not None and _is_large(block[key]):
                text = (
                    LLMBot._AUDIO_COUNTING_PLACEHOLDER
                    if block_type in {"media", "audio"}
                    else LLMBot._MEDIA_COUNTING_PLACEHOLDER
                )
                return {"type": "text", "text": text}
        # Defensive: binary payload nested one level deep (e.g. {"type": "video",
        # "source": {"data": ...}}) or media-shaped blocks without a top-level key.
        for value in block.values():
            if isinstance(value, dict):
                for key in LLMBot._LARGE_PAYLOAD_KEYS:
                    if key in value and value[key] is not None and _is_large(value[key]):
                        return {"type": "text", "text": LLMBot._MEDIA_COUNTING_PLACEHOLDER}
        if block_type in LLMBot._MEDIA_BLOCK_TYPES:
            try:
                oversized = len(repr(block)) > LLMBot._LARGE_PAYLOAD_THRESHOLD
            except Exception:
                oversized = True
            if oversized:
                text = (
                    LLMBot._AUDIO_COUNTING_PLACEHOLDER
                    if block_type in {"media", "audio"}
                    else LLMBot._MEDIA_COUNTING_PLACEHOLDER
                )
                return {"type": "text", "text": text}
        return block

    def __init__(
        self,
        llm: BaseChatModel,
        bot_config: BotConfig,
        system_instructions: list[BaseMessage],
        messages_storage: BaseMessagesStorage,
        tools: list[BaseTool] | None = None,
        documents_storage: "BaseDocumentStorage | None" = None,
        system_instructions_mapping=None,
    ) -> None:
        self.bot_config = bot_config
        self._system_instructions = system_instructions
        # self.messages_buffer = messages_buffer
        self.llm = llm
        self.messages_storage: BaseMessagesStorage = messages_storage
        # self._load_llm()
        self.tools = tools
        self.documents_storage = documents_storage
        self._mcp_manager: MCPManager | None = None
        self._async_resources_initialized = False
        self.system_instructions_mapping = system_instructions_mapping or {}

        if self.bind_tools_on_init and self.bot_config.use_tools:
            self._load_tools()

    @property
    def _effective_token_limit(self) -> int:
        """Truncation budget: 85% of the configured max.

        Token counting is approximate, so truncation gates on a headroom-discounted
        budget. ``context_max_tokens`` stays the user-facing config; no new knobs.
        """
        return int(self.bot_config.context_max_tokens * 0.85)

    @property
    def system_instructions(self) -> list[BaseMessage]:
        """Get the system instructions mapping."""
        instructions = copy.deepcopy(self._system_instructions)
        instructions_content = instructions[0].content
        for old, new in self.system_instructions_mapping.items():
            instructions_content = instructions_content.replace(old, new(self))
        instructions[0].content = instructions_content
        return instructions

    def _get_langchain_config(self, chat_id: str | int) -> RunnableConfig:
        """Helper to create LangChain config with metadata and tags."""
        bot_uuid = self.bot_config.bot_uuid
        user_id = self.bot_config.user_id
        return RunnableConfig(
            tags=[f"bot:{bot_uuid}", f"user:{user_id}"],
            metadata={
                "bot_uuid": bot_uuid,
                "bot_username": self.bot_config.bot_username,
                "user_id": user_id,
                "chat_id": chat_id,
            },
        )

    def _get_session_timeout(self) -> aiohttp.ClientTimeout:
        """Get the timeout for aiohttp sessions."""
        return aiohttp.ClientTimeout(total=self.bot_config.web_content_request_timeout)

    def _download_headers(self) -> dict:
        """Headers sent when downloading attachments (images/audio/documents).

        Returns a copy of the ``attachment_headers`` mapping (``{}`` when
        nothing is configured).

        Subclasses may override this hook for custom auth schemes.
        """
        raw_headers = getattr(self.bot_config, "attachment_headers", None)
        return dict(raw_headers) if isinstance(raw_headers, dict) else {}

    async def _download_file(self, url: str, session: aiohttp.ClientSession, size_limit: int = 0) -> bytes:
        """
        Downloads a file from a URL with a size limit.
        Checks Content-Length header first, then streams in chunks.

        :param url: URL to download
        :param session: aiohttp ClientSession
        :param size_limit: Maximum allowed size in bytes, 0 for no limit
        :return: File content as bytes
        :raises FileTooLargeError: If the file exceeds the maximum allowed size
        """
        timeout = self._get_session_timeout()
        async with session.get(url, timeout=timeout, headers=self._download_headers()) as response:
            response.raise_for_status()

            # 1. Header Check (First layer of security)
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if size_limit and int(content_length) > size_limit:
                        raise FileTooLargeError(f"File is too large ({content_length} bytes)")
                except ValueError:
                    # If Content-Length is not an integer, we ignore it and rely on the stream check
                    pass

            # 2. Chunked Download (Second layer of security)
            file_content = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                file_content.extend(chunk)
                if size_limit and len(file_content) > size_limit:
                    raise FileTooLargeError(f"File exceeds maximum allowed size ({len(file_content)} bytes)")

            return bytes(file_content)

    async def initialize_async_resources(self) -> None:
        """Initialize all async resources (MCP, etc.)."""
        if self._async_resources_initialized:
            return

        logging.debug("Initializing async resources...")

        # Initialize MCP if enabled
        if self.bot_config.enable_mcp:
            logging.info("Initializing MCP...")
            try:
                from manolo_bot.ai.mcp_manager import MCPManager

                # TODO: We probably don't want to initialize MCP in each call, maybe we can cache this somehow?
                self._mcp_manager = MCPManager(self.bot_config)
                await self._mcp_manager.connect()
                logging.info("MCP initialized successfully")

                # Reload tools to include MCP tools
                if self.bot_config.use_tools:
                    await self._reload_tools_with_mcp()

            except Exception as e:
                logging.warning(
                    f"MCP initialization failed, continuing without MCP: {e}",
                    exc_info=True,
                )
                self._mcp_manager = None

        self._async_resources_initialized = True

    # async def cleanup(self) -> None:
    #     """Clean up all async resources."""
    #     if not self._async_resources_initialized:
    #         return
    #
    #     logging.debug("Cleaning up async resources...")
    #
    #     # Clean up MCP if it was initialized
    #     if self._mcp_manager is not None:
    #         try:
    #             await self._mcp_manager.close()
    #             logging.info("MCP resources cleaned up successfully")
    #         except Exception as e:
    #             logging.error(f"Error cleaning up MCP resources: {e}", exc_info=True)
    #
    #     self._async_resources_initialized = False

    async def _reload_tools_with_mcp(self) -> None:
        """Reload tools including MCP tools."""
        from manolo_bot.ai.tools import get_all_tools

        tools = await get_all_tools(
            self._mcp_manager, self.bot_config, document_storage=self.documents_storage, custom_tools=self.tools
        )
        if self.bind_tools_on_init:
            # LLMBot drives the model directly, so it needs tools bound.
            # Agents (create_agent/create_deep_agent) receive tools separately:
            # binding here would wrap self.llm in a RunnableBinding that
            # deepagents' resolve_model() rejects (it only passes through
            # BaseChatModel instances, treating anything else as a model string).
            self.llm = self.llm.bind_tools(tools)
        logging.debug(f"Reloaded {len(tools)} tools (including MCP)")

    async def close(self) -> None:
        """Close all async resources."""
        if self._mcp_manager:
            await self._mcp_manager.disconnect()

        logging.debug("Async resources closed")

    async def __aenter__(self) -> "LLMBot":
        """Async context manager entry - initialize async resources."""
        await self.initialize_async_resources()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Async context manager exit - cleanup resources."""
        await self.close()

    def _extract_url(self, text: str) -> str | None:
        """
        Extract the URL from the text.
        :param text: Text to extract the URL from
        :return: URL if found, None otherwise
        """
        url = re.search(
            r"https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*(),]|%[0-9a-fA-F][0-9a-fA-F])+",
            text,
        )
        return url.group(0) if url else None

    def _remove_urls(self, text: str) -> str:
        """
        Remove URLs from the text.
        :param text: Text to remove URLs from
        :return: Text without URLs
        """
        return re.sub(
            r"https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*(),]|%[0-9a-fA-F][0-9a-fA-F])+",
            "",
            text,
        )

    async def truncate_chat_context(self) -> None:
        """
        Compact the chat context when it exceeds the token limit.

        When summarization is enabled, the oldest messages are folded into an
        incremental LLM-generated summary that is persisted at the front of the
        message list and included in subsequent prompts. At most **one**
        summarization LLM call is made per invocation: the number of recent
        messages kept intact is reduced (down to a floor of 2) to the largest
        retention that can plausibly fit together with a summary capped at
        ``summary_max_tokens``, so a single pass has the best chance to bring
        the context under budget. Drop-oldest is only used as a last resort:
        when summarization is disabled, fails, or is exhausted.
        """
        if self.count_tokens(self.messages_storage.messages) <= self._effective_token_limit:
            return

        if not self.bot_config.context_summarization:
            self._drop_oldest_messages()
            return

        try:
            messages = self.messages_storage.messages
            summary = self.messages_storage.get_summary()
            keep_n = max(self.bot_config.summary_keep_messages, 2)
            # Reduce retention to the largest value that still fits together
            # with a worst-case (capped) summary, so one summarization call
            # suffices instead of looping with repeated LLM invocations.
            while (
                keep_n > 2
                and self.count_tokens(messages[-keep_n:]) + self.bot_config.summary_max_tokens
                > self._effective_token_limit
            ):
                keep_n -= 1
            # The summary (if any) lives at the front; never fold it into itself.
            fold_start = 1 if summary else 0
            fold_end = len(messages) - keep_n
            # Widen the fold window to atomic AI->Tool* block edges so the
            # fold boundary never orphans a tool call from its results. This
            # only adjusts which messages the single summarization call below
            # covers (no extra LLM calls).
            if fold_end > fold_start:
                block_start, _ = expand_tool_block(messages, fold_start)
                # Never pull the persisted summary (index 0) into the fold.
                fold_start = max(block_start, 1 if summary else 0)
                if fold_end < len(messages):
                    # fold_end is exclusive: when the last folded message's
                    # block extends into the kept tail, fold the whole block
                    # so neither side keeps a half-pair. A block starting
                    # exactly at fold_end is already clean on both sides.
                    _, block_end = expand_tool_block(messages, fold_end - 1)
                    if block_end >= fold_end:
                        fold_end = min(block_end + 1, len(messages))
            if fold_end > fold_start:
                fold_messages = messages[fold_start:fold_end]
                prompt = self._build_summary_prompt(fold_messages, summary)
                response = await self.llm.ainvoke([HumanMessage(content=prompt)])
                text = self._cap_summary(self._extract_summary_text(response))
                if not text:
                    logging.warning(
                        f"Context summarization returned an empty summary for chat "
                        f"{self.messages_storage.chat_id}, falling back to drop-oldest"
                    )
                else:
                    # Delete folded messages from the highest index down so the
                    # non-deleted indices used by delete_message stay valid.
                    for i in range(fold_end - 1, fold_start - 1, -1):
                        self.messages_storage.delete_message(i)
                    self.messages_storage.set_summary(text)
                    logging.debug(f"Chat context summarized for chat {self.messages_storage.chat_id}")
        except Exception as e:
            logging.warning(
                f"Context summarization failed for chat {self.messages_storage.chat_id}, "
                f"falling back to drop-oldest: {e}",
                exc_info=True,
            )

        # Last-resort safety net: a no-op when summarization succeeded and
        # brought the context under budget. Only actually deletes when
        # summarization is disabled, failed, or was not enough (only the
        # summary and the kept recent messages are left and they still exceed
        # the limit). Never makes LLM calls.
        if self.count_tokens(self.messages_storage.messages) > self._effective_token_limit:
            logging.warning(
                f"Context still over the token limit for chat "
                f"{self.messages_storage.chat_id} after summarization; "
                f"dropping oldest messages as a last resort"
            )
            self._drop_oldest_messages()

    def _drop_oldest_messages(self) -> None:
        """
        Drop the oldest messages until the context fits within the token limit.

        The persisted conversation summary (if any) is preserved. Drops are
        atomic at AI->Tool* block edges: a candidate drop index inside a tool
        block is widened to the whole span (deleted highest-index-first) so a
        tool call is never orphaned from its results (provider 400s).
        """
        while self.count_tokens(self.messages_storage.messages) > self._effective_token_limit:
            messages = self.messages_storage.messages
            candidate = 1 if self.messages_storage.get_summary() is not None else 0
            if candidate >= len(messages):
                # Only the summary remains and it still exceeds the limit; stop.
                break
            safe = find_safe_drop_index(messages, candidate)
            # Defensive: never drop the persisted summary at index 0 (a block
            # containing the candidate cannot include the SystemMessage summary,
            # but the guard keeps the summary-at-0/1 invariant explicit).
            if safe < candidate:
                safe = candidate
            start, end = expand_tool_block(messages, safe)
            if start < candidate:
                start = candidate
            end = min(end, len(messages) - 1)
            for i in range(end, start - 1, -1):
                self.messages_storage.delete_message(i)
            logging.debug(f"Chat context truncated for chat {self.messages_storage.chat_id}")

    def _build_summary_prompt(self, messages: list[BaseMessage], summary: str | None) -> str:
        """
        Build the prompt used to (incrementally) summarize the given messages.
        """
        buffer = get_buffer_string(messages)
        if summary:
            instruction = (
                "This is a summary of the conversation to date:\n"
                f"{summary}\n\n"
                "Extend the summary by taking into account the new messages above:"
            )
        else:
            instruction = (
                "Summarize the key information of the conversation above in a concise paragraph, "
                "focusing on essential facts, decisions and user preferences."
            )
        return f"{buffer}\n\n{instruction}"

    def _extract_summary_text(self, response: BaseMessage) -> str:
        """
        Extract plain text from an LLM response, handling both string and
        list-of-content-block content.
        """
        content = response.content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                else:
                    parts.append(block.get("text", ""))
            return "".join(parts)
        if content is None:
            return ""
        return str(content)

    def _cap_summary(self, text: str) -> str:
        """
        Hard-truncate the summary so it fits within ``summary_max_tokens``.

        Uses a simple proportional character cut when the summary exceeds the
        configured token budget.
        """
        max_tokens = self.bot_config.summary_max_tokens
        try:
            tokens = self.count_tokens([SystemMessage(content=text)])
        except Exception:
            tokens = len(text.split())
        if tokens > max_tokens:
            ratio = max_tokens / max(tokens, 1)
            cut = max(int(len(text) * ratio), 0)
            text = text[:cut]
        return text

    async def clean_context(self) -> None:
        """
        Clean the chat context.
        """
        await self.messages_storage.clear_messages()
        if self.documents_storage:
            await self.documents_storage.clear(self.messages_storage.chat_id)
        logging.debug(f"Chat context and documents cleaned for chat {self.messages_storage.chat_id}")

    async def answer_message(self, chat_id: str | int, message: str) -> BaseMessage:
        """
        Processes a text message and returns the LLM's response.

        :param chat_id: Chat or storage key.
        :param message: The text of the message to process.
        :return: The response message from the LLM.
        """
        self.messages_storage.add_message(HumanMessage(content=message))
        await self.truncate_chat_context()
        config = self._get_langchain_config(chat_id)
        ai_msg = await self.llm.ainvoke(self.system_instructions + self.messages_storage.messages)
        if ai_msg.tool_calls:
            self.messages_storage.add_message(ai_msg)
            for tool_call in ai_msg.tool_calls:
                selected_tool = get_tool(tool_call["name"], self.bot_config, self.documents_storage)
                tool_msg = await selected_tool.ainvoke(tool_call, config=config)
                self.messages_storage.add_message(tool_msg)
            ai_msg = await self.llm.ainvoke(self.system_instructions + self.messages_storage.messages, config=config)
        return ai_msg

    async def answer_message_stream(
        self,
        chat_id: str | int,
        message: str,
        *,
        postprocess: bool = True,
        silent_on_no_answer: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        """Stream the model output for a text message.

        Yields :class:`TextDelta` events as visible text is produced and ends
        with a :class:`Done` event carrying the aggregated final message and
        the post-processed response (if enabled).

        With ``postprocess=True`` (default), streaming mirrors
        :meth:`postprocess_response`: leading marker prefixes
        (``GENERATE_IMAGE``, ``WEBCONTENT_*``, ``NO_ANSWER``) are detected after
        holding a bounded prefix, special branches are buffered and surfaced as
        :class:`ImageResult` / :class:`NoAnswer` events (or a resolved
        :class:`TextDelta` for web content), and the final assistant message is
        persisted at completion. With ``postprocess=False`` raw model text is
        streamed (markers are not intercepted) and the final message is not
        persisted here (caller owns it, matching :meth:`answer_message`).
        """
        self.messages_storage.add_message(HumanMessage(content=message))
        await self.truncate_chat_context()
        raw_stream = self._stream_answer_body(chat_id)
        if postprocess:
            stream = self._stream_with_postprocess(
                raw_stream,
                message_text=message,
                chat_id=chat_id,
                silent_on_no_answer=silent_on_no_answer,
            )
        else:
            stream = self._stream_raw_public(raw_stream)
        async with aclosing(stream):
            async for event in stream:
                yield event

    async def _stream_chat_model(
        self, messages: list[BaseMessage], config: RunnableConfig
    ) -> AsyncIterator[StreamEvent | _RawDone]:
        """Stream one chat-model invocation, aggregating chunks into a message."""
        accumulated: BaseMessage | None = None
        async for chunk in self.llm.astream(messages, config=config):
            text = extract_text(getattr(chunk, "content", ""))
            if text:
                yield TextDelta(text)
            accumulated = chunk if accumulated is None else accumulated + chunk
        yield _RawDone(message=chunk_to_message(accumulated))

    async def _stream_answer_body(self, chat_id: str | int) -> AsyncIterator[StreamEvent | _RawDone]:
        """Raw streaming body for ``AI_MODE=llm`` (one optional tool round)."""
        config = self._get_langchain_config(chat_id)
        sent = self.system_instructions + self.messages_storage.messages
        final_message: BaseMessage | None = None
        async for event in self._stream_chat_model(sent, config):
            if isinstance(event, _RawDone):
                final_message = event.message
            else:
                yield event
        if final_message is None:
            final_message = AIMessage(content="")
        if final_message.tool_calls:
            self.messages_storage.add_message(final_message)
            for tool_call in final_message.tool_calls:
                selected_tool = get_tool(tool_call["name"], self.bot_config, self.documents_storage)
                tool_msg = await selected_tool.ainvoke(tool_call, config=config)
                self.messages_storage.add_message(tool_msg)
            sent = self.system_instructions + self.messages_storage.messages
            final_message = None
            async for event in self._stream_chat_model(sent, config):
                if isinstance(event, _RawDone):
                    final_message = event.message
                else:
                    yield event
            if final_message is None:
                final_message = AIMessage(content="")
        yield _RawDone(message=final_message)

    @staticmethod
    async def _stream_raw_public(
        raw_stream: AsyncIterator[StreamEvent | _RawDone],
    ) -> AsyncIterator[StreamEvent]:
        """Expose a raw streaming body without post-processing."""
        async with aclosing(raw_stream):
            async for event in raw_stream:
                if isinstance(event, _RawDone):
                    yield Done(message=event.message, response=None)
                else:
                    yield event

    async def _stream_with_postprocess(
        self,
        raw_stream: AsyncIterator[StreamEvent | _RawDone],
        *,
        message_text: str,
        chat_id: str | int,
        silent_on_no_answer: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        """Apply streaming-aware post-processing to a raw event stream.

        The leading text is held only while it could still be a marker prefix;
        once it diverges the gate flushes the buffer and forwards every later
        delta untouched. Marker branches buffer the rest of the answer and run
        the same finalization as :meth:`postprocess_response`.
        """
        state = "hold"
        marker: str | None = None
        buffer = ""
        final_message: BaseMessage | None = None
        async with aclosing(raw_stream):
            async for event in raw_stream:
                if isinstance(event, _RawDone):
                    final_message = event.message
                    continue
                if not isinstance(event, TextDelta):
                    yield event
                    continue
                if state == "pass":
                    yield event
                    continue
                buffer += event.text
                if state == "special":
                    continue
                verdict, matched = probe_response_marker(buffer)
                if verdict == "hold":
                    continue
                if verdict == "match":
                    state = "special"
                    marker = matched
                    continue
                state = "pass"
                yield TextDelta(buffer)
                buffer = ""

        if final_message is None:
            return

        response_content = flatten_response_content(final_message.content)

        if state == "pass":
            self.messages_storage.add_message(AIMessage(content=response_content))
            yield Done(message=final_message, response={"type": "text", "data": response_content})
            return

        if marker is None:
            kind, matched_marker = classify_response_content(response_content)
            if kind == "text":
                visible = buffer or response_content
                if visible:
                    yield TextDelta(visible)
                self.messages_storage.add_message(AIMessage(content=response_content))
                yield Done(message=final_message, response={"type": "text", "data": response_content})
                return
            marker = matched_marker

        if marker == GENERATE_IMAGE_MARKER:
            stripped = response_content.lstrip()
            prompt = stripped[len(GENERATE_IMAGE_MARKER) :].lstrip()
            image = await self.generate_image(prompt)
            final_response = {"type": "image", "data": image} if image else None
            self.messages_storage.add_message(AIMessage(content=response_content))
            yield ImageResult(data=image)
            yield Done(message=final_message, response=final_response)
        elif marker in WEBCONTENT_MARKERS:
            resolved = await self.answer_webcontent(message_text, response_content)
            resolved = resolved if resolved else "😐"
            self.messages_storage.add_message(AIMessage(content=resolved))
            if resolved:
                yield TextDelta(resolved)
            yield Done(message=final_message, response={"type": "text", "data": resolved})
        elif marker == NO_ANSWER_MARKER:
            self.messages_storage.add_message(AIMessage(content=response_content))
            if silent_on_no_answer:
                yield NoAnswer(silent=True)
                yield Done(message=final_message, response=None)
            else:
                placeholder = secrets.choice(_NO_ANSWER_PLACEHOLDERS)
                yield NoAnswer(silent=False)
                yield Done(message=final_message, response={"type": "text", "data": placeholder})
        else:  # pragma: no cover - classify/probe only return known markers
            self.messages_storage.add_message(AIMessage(content=response_content))
            yield Done(message=final_message, response={"type": "text", "data": response_content})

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
                image_bytes = await self._download_file(image, session)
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
                response = await self.llm.ainvoke(
                    self.messages_storage.messages,
                    config=self._get_langchain_config(chat_id),
                )
        except (aiohttp.ClientError, Exception) as e:
            if isinstance(e, aiohttp.ClientError):
                logging.error(f"Failed to get image: {image}")
            logging.exception(e)
            response = BaseMessage(content=NO_ANSWER_MARKER, type="text")

        logging.debug(f"Image message response: {response}")
        return response

    async def answer_voice_message(self, chat_id: str | int, text: str, audio: str):
        """
        Answer a voice message.
        :param chat_id: Chat or storage key
        :param audio: Voice message audio
        """
        logging.debug(f"Voice message: {audio}")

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
                response = await self.llm.ainvoke(
                    self.system_instructions + self.messages_storage.messages,
                    config=self._get_langchain_config(chat_id),
                )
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

    async def _process_and_store_document(
        self, chat_id: str | int, document_url: str, filename: str
    ) -> tuple[str, str]:
        """
        Downloads, processes, and stores a document.

        :param chat_id: Chat or storage key
        :param document_url: URL to download the document
        :param filename: Original filename
        :return: A tuple of (doc_key, extracted_text)
        :raises UnsupportedFileError: If the format is not supported
        :raises ValueError: If the document is too large
        """
        extension = filename.split(".")[-1].lower()
        if extension not in DocumentLoader.SUPPORTED_EXTENSIONS:
            raise UnsupportedFileError(f"Extension .{extension} is not supported")

        async with aiohttp.ClientSession() as session:
            file_content = await self._download_file(
                document_url, session, size_limit=self.bot_config.max_document_size
            )

        # Extract text
        loader = DocumentLoader()
        extracted_text = loader.extract_text(file_content, filename)
        extracted_text = clean_text(extracted_text)

        # Generate a unique key for the document to avoid collisions
        doc_key = generate_document_key(filename)

        # Store document text
        if self.documents_storage:
            await self.documents_storage.store(chat_id, doc_key, extracted_text)

        return doc_key, extracted_text

    async def answer_document_message(
        self, chat_id: str | int, text: str, document_url: str, filename: str
    ) -> BaseMessage:
        """
        Answer a document message.

        :param chat_id: Chat or storage key
        :param text: Text to answer (user prompt/caption)
        :param document_url: URL to download the document
        :param filename: Original filename
        :return: Response
        """
        logging.debug(f"Document message: {filename}")

        try:
            doc_key, extracted_text = await self._process_and_store_document(chat_id, document_url, filename)

            # For LLMBot (simple), we "stuff" the context for this turn only
            # but we don't save the massive text to chat history
            prompt = (
                f"The user uploaded a document: {filename} (ID: {doc_key})\n"
                f"--- DOCUMENT START ---\n"
                f"{extracted_text}\n"
                f"--- DOCUMENT END ---\n\n"
                f"User message: {text}"
            )

            # Add a pointer message to history instead of full text
            pointer_message = HumanMessage(
                content=f"User uploaded a document: {filename}. "
                f"Use the read_document tool with filename '{doc_key}' to access it."
            )
            self.messages_storage.add_message(pointer_message)
            await self.truncate_chat_context()

            # We invoke with the stuffed prompt for this specific turn
            messages = self.system_instructions + self.messages_storage.messages[:-1] + [HumanMessage(content=prompt)]

            response = await self.llm.ainvoke(
                messages,
                config=self._get_langchain_config(chat_id),
            )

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

        except Exception as e:
            logging.error(f"Error processing document {filename}: {e}")
            logging.exception(e)
            response = BaseMessage(content=NO_ANSWER_MARKER, type="text")

        return response

    async def postprocess_response(
        self,
        response: BaseMessage,
        message_text: str,
        chat_id: str | int,
        *,
        silent_on_no_answer: bool = False,
    ) -> dict | None:
        """
        Postprocess the response from the LLM.

        :param response: Response from the LLM
        :param message_text: Text of the user message
        :param chat_id: Chat or storage key
        :param silent_on_no_answer: When True, a NO_ANSWER response returns None (no delivery) but is
            still persisted as the assistant's closing message, so the turn is not left dangling.
        :return: Final response data
        """

        # response.content is sometimes a list instead of a string (multimodal/text blocks).
        response_content = flatten_response_content(response.content)

        final_response = None
        kind, marker = classify_response_content(response_content)
        if kind == "image":
            logging.debug(f"{GENERATE_IMAGE_MARKER} response, generating image for chat {chat_id}")
            stripped = response_content.lstrip()
            image = await self.generate_image(stripped[len(GENERATE_IMAGE_MARKER) :].lstrip())
            if image:
                final_response = {
                    "type": "image",
                    "data": image,
                }
        elif kind == "webcontent":
            logging.debug(f"{marker} response, generating web content answer for chat {chat_id}")
            response_content = await self.answer_webcontent(message_text, response_content)
            # TODO: find a way to graciously handle failed web content requests
            response_content = response_content if response_content else "😐"
            final_response = {"type": "text", "data": response_content}
        elif kind == "no_answer":
            if silent_on_no_answer:
                # Scheduled turn whose condition was not met: stay silent instead
                # of posting the usual placeholder emoji. Persist the NO_ANSWER as
                # the assistant's closing message so the scheduled trigger is not
                # left as a dangling user turn that the next message would merge
                # with; the non-silent path persists the same content below.
                logging.debug(f"{NO_ANSWER_MARKER} response for chat {chat_id}; scheduled delivery suppressed")
                self.messages_storage.add_message(AIMessage(content=response_content))
                return None
            logging.debug(f"{NO_ANSWER_MARKER} response for chat {chat_id}")
            final_response = {
                "type": "text",
                "data": secrets.choice(_NO_ANSWER_PLACEHOLDERS),
            }
        else:
            logging.debug(f"Response for chat {chat_id}")
            final_response = {"type": "text", "data": response_content}

        self.messages_storage.add_message(AIMessage(content=response_content))

        return final_response

    async def answer_webcontent(self, message_text: str, response_content: str) -> str | None:
        """
        Answer a web content message.
        :param message_text: Text to answer
        :param response_content: Response content
        :param chat_id: Chat ID
        :return: New response content if the call was successful, None otherwise
        """
        url = self._extract_url(response_content)
        try:
            if url:
                logging.debug(f"Obtaining web content for {url} using pseudotool")

                loader = WebBaseLoader(web_path=url)

                # alazy_load returns an async iterator of Document objects
                docs = []
                async for doc in loader.alazy_load():
                    docs.append(doc)

                template = self._remove_urls(message_text) + "\n" + '"{text}"'
                prompt = PromptTemplate.from_template(template)
                logging.debug(f"Web content prompt: {prompt}")

                await self.truncate_chat_context()

                # TODO: Add full chat context
                stuff_chain = create_stuff_documents_chain(
                    llm=self.llm, prompt=prompt, document_variable_name="text", output_parser=StrOutputParser()
                )

                # The key should match the document_variable_name parameter
                response = await stuff_chain.ainvoke({"text": docs})
                logging.debug(f"Web content response: {response}")
                return response
            else:
                logging.debug(f"No URL found for web content: {message_text}")
        except aiohttp.ClientError as e:
            logging.error("Connection error connecting to web content")
            logging.exception(e)
            error_prompt = (
                f"Generate a brief response in {self.bot_config.preferred_language} "
                f"explaining that you couldn't connect to the webpage {url}. "
                f"Suggest checking the URL or trying again later. "
                f"Keep your response under 150 characters and maintain your character's style."
            )
            return await self.generate_feedback_message(error_prompt)
        except TimeoutError as e:
            logging.error("Timeout error connecting to web content")
            logging.exception(e)
            error_prompt = (
                f"Generate a brief response in {self.bot_config.preferred_language} "
                f"explaining that the webpage {url} took too long to respond. "
                f"Suggest it might be unavailable or too large. "
                f"Keep your response under 150 characters and maintain your character's style."
            )
            return await self.generate_feedback_message(error_prompt)
        except Exception as e:
            logging.error("Error connecting to web content")
            logging.exception(e)
            error_prompt = (
                f"Generate a brief response in {self.bot_config.preferred_language} "
                f"explaining that you had trouble processing the webpage {url}. "
                f"Suggest trying again later or trying a different URL. "
                f"Keep your response under 150 characters and maintain your character's style."
            )
            return await self.generate_feedback_message(error_prompt)
        return None

    async def call_sdapi(self, prompt: str) -> dict | None:
        """
        Call the StableDiffusion API.
        :param prompt: The prompt to send to the StableDiffusion API.
        :return: The response from the StableDiffusion API.
        """
        if self.bot_config.sdapi_url:
            try:
                params = self.bot_config.sdapi_params.copy()
                params["prompt"] = prompt
                if self.bot_config.sdapi_negative_prompt:
                    params["negative_prompt"] = self.bot_config.sdapi_negative_prompt

                # Use aiohttp for async HTTP requests
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        urljoin(self.bot_config.sdapi_url, "/sdapi/v1/txt2img"),
                        json=params,
                    ) as response:
                        if response.status == 200:
                            return await response.json()
            except Exception as e:
                logging.error("Failed to call SDAPI")
                logging.exception(e)
        return None

    async def generate_image(self, prompt: str) -> str | None:
        """
        Generate an image.
        :param prompt: Prompt to generate the image
        :return: Image representation in base64 format if the call was successful, None otherwise
        """
        logging.debug(f"Generate image: {prompt}")
        response = await self.call_sdapi(prompt)
        if response and "images" in response:
            return response["images"][0]
        return None

    def _sanitized_messages_for_counting(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Build counting-safe copies of ``messages`` without mutating the originals.

        List-content messages get sanitized block copies; string-content messages
        are passed through untouched.
        """
        sanitized: list[BaseMessage] = []
        for message in messages:
            try:
                content = message.content
            except Exception:
                sanitized.append(message)
                continue
            if not isinstance(content, list):
                sanitized.append(message)
                continue
            new_content = [self._sanitize_content_block_for_counting(block) for block in content]
            if all(new is old for new, old in zip(new_content, content)):
                sanitized.append(message)
                continue
            try:
                sanitized.append(message.model_copy(update={"content": new_content}))
            except Exception:
                try:
                    dup = copy.deepcopy(message)
                    dup.content = new_content
                    sanitized.append(dup)
                except Exception:
                    sanitized.append(message)
        return sanitized

    def count_tokens(self, messages: list[BaseMessage]) -> int:
        """
        Approximate the number of tokens in the messages with a pure-local estimator.

        Uses ``count_tokens_approximately`` on sanitized copies (large media/base64
        payloads replaced by placeholders), so counting never performs network I/O
        and never inspects provider state. Bound tools are folded into the estimate
        only when already available in memory (``self.tools``); otherwise ``None``
        is passed — counting must never initialize providers or MCP. On unexpected
        (non-programming) counting failures, falls back to a naive chars/4
        estimate instead of raising, so truncation can always make progress.

        :param messages: List of messages
        :return: Approximate number of tokens
        """
        sanitized = self._sanitized_messages_for_counting(messages)
        # Only in-memory tools are cheap/safe; never build or fetch tools here.
        tools = self.tools if self.tools is not None else None
        try:
            return count_tokens_approximately(
                sanitized,
                chars_per_token=4.0,
                extra_tokens_per_message=3.0,
                tokens_per_image=258,
                tools=tools,
                use_usage_metadata_scaling=False,
            )
        except Exception:
            logging.warning("Local token counting failed; falling back to naive estimate", exc_info=True)
            total = 0
            for message in sanitized:
                try:
                    total += len(str(message.content)) // 4 + 3
                except Exception:
                    continue
            return total

    async def generate_feedback_message(
        self, prompt: str, max_length: int = 200, chat_id: str | int | None = None
    ) -> str:
        """
        Generate a feedback message using the LLM.

        :param prompt: Prompt to generate the feedback message
        :param max_length: Maximum length of the feedback message
        :param chat_id: Optional chat or storage key for metadata
        :return: Generated feedback message
        """
        logging.debug("Generating feedback message")

        # Create a simple message list with just the prompt
        messages = [HumanMessage(content=prompt)]
        config = self._get_langchain_config(chat_id) if chat_id else None
        response = await self.llm.ainvoke(messages, config=config)

        # Clean up the response if needed
        feedback_message = response.content.strip()

        # Ensure the message isn't too long
        if len(feedback_message) > max_length:
            feedback_message = feedback_message[: max_length - 3] + "..."

        logging.debug(f"Generated feedback message: {feedback_message}")
        return feedback_message

    def _get_time_from_wpm(self, text: str, wpm: float) -> float:
        """
        Get the time it takes to write a text with a given WPM.
        :param text: Text to write
        :param wpm: Words per minute
        :return: Time in seconds
        """
        return (len(text.split()) / wpm) * 60

    def _load_tools(self) -> None:
        tools_to_bind = (
            self.tools
            if self.tools is not None
            else get_tools(self.bot_config, document_storage=self.documents_storage)
        )
        self.llm = self.llm.bind_tools(tools_to_bind)  # add wikipedia?
