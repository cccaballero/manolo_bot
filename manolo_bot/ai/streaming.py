"""Streaming events and text helpers for library streaming support.

This module is intentionally bot-agnostic: it defines the public streaming
event types and the pure helpers used to extract visible text from streamed
messages and to classify post-processing marker prefixes.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage

GENERATE_IMAGE_MARKER = "GENERATE_IMAGE"
WEBCONTENT_RESUME_MARKER = "WEBCONTENT_RESUME"
WEBCONTENT_OPINION_MARKER = "WEBCONTENT_OPINION"
NO_ANSWER_MARKER = "NO_ANSWER"

WEBCONTENT_MARKERS = (WEBCONTENT_RESUME_MARKER, WEBCONTENT_OPINION_MARKER)
RESPONSE_MARKERS = (GENERATE_IMAGE_MARKER, *WEBCONTENT_MARKERS, NO_ANSWER_MARKER)

_TEXT_BLOCK_TYPES = frozenset({"text", "text_delta", "output_text"})


@dataclass
class TextDelta:
    """A piece of visible answer text emitted during streaming."""

    text: str


@dataclass
class ImageResult:
    """Emitted when post-processing turns a ``GENERATE_IMAGE`` answer into an image."""

    data: str | None = None


@dataclass
class NoAnswer:
    """Emitted when post-processing classifies the answer as ``NO_ANSWER``."""

    silent: bool = False


@dataclass
class Done:
    """Final streaming event.

    ``message`` is the aggregated final message (the same object
    ``answer_message`` would return; for special branches it is the raw model
    message before post-processing rewrote the persisted content).

    ``response`` is the post-processed response dictionary (same shape as
    :meth:`LLMBot.postprocess_response`) when post-processing is enabled, or
    ``None`` when it is disabled.
    """

    message: BaseMessage
    response: dict | None = None


@dataclass
class _RawDone:
    """Internal terminal event emitted by raw streaming bodies (not public)."""

    message: BaseMessage


type StreamEvent = TextDelta | ImageResult | NoAnswer | Done


def extract_text(content: object) -> str:
    """Return visible text from message content (string or content-block list).

    Only text-carrying blocks are included; thinking/reasoning, tool-call and
    binary blocks are skipped. This is the streaming counterpart of flattening
    a full response for display.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type in _TEXT_BLOCK_TYPES or (block_type is None and isinstance(block.get("text"), str)):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            continue
        block_type = getattr(block, "type", None)
        if block_type in _TEXT_BLOCK_TYPES:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def flatten_response_content(content: object) -> str:
    """Flatten message content for storage / post-processing.

    Mirrors the historical ``postprocess_response`` flattening: list content
    blocks are joined with a blank line so the result matches the stored
    assistant message.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for i, content_item in enumerate(content):
            if isinstance(content_item, str):
                parts.append(content_item)
            elif isinstance(content_item, dict):
                parts.append(str(content_item.get("text", "")))
            else:
                getter = getattr(content_item, "get", None)
                parts.append(str(getter("text", "") if callable(getter) else ""))
            if i + 1 != len(content):
                parts.append("\n\n")
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def chunk_to_message(message: BaseMessage | None) -> AIMessage:
    """Convert an accumulated streaming chunk into a regular ``AIMessage``."""
    if message is None:
        return AIMessage(content="")
    if isinstance(message, AIMessageChunk):
        return AIMessage(
            content=message.content,
            additional_kwargs=message.additional_kwargs,
            response_metadata=message.response_metadata,
            tool_calls=message.tool_calls,
            invalid_tool_calls=message.invalid_tool_calls,
            usage_metadata=message.usage_metadata,
            id=message.id,
            name=message.name,
        )
    if isinstance(message, AIMessage):
        return message
    return AIMessage(content=extract_text(getattr(message, "content", "")))


def _is_marker_boundary(char: str) -> bool:
    return not (char.isalnum() or char == "_")


def probe_response_marker(text: str, *, final: bool = False) -> tuple[str, str | None]:
    """Classify the leading text of a response for post-processing markers.

    Returns ``(state, marker)``:

    - ``("match", marker)``: leading text starts with ``marker`` followed by a
      word boundary (or ends right after the marker when ``final``).
    - ``("hold", None)``: leading text may still become a marker; more streamed
      text is required before deciding.
    - ``("no_match", None)``: no marker can match; it is a normal answer.

    Leading whitespace is ignored while probing so models that emit a newline
    before a marker are still classified (the original text is preserved for
    emission/persistence by the caller).
    """
    probe = text.lstrip()
    if not probe:
        return ("no_match" if final else "hold"), None
    for marker in RESPONSE_MARKERS:
        if probe.startswith(marker):
            remainder = probe[len(marker) :]
            if not remainder:
                return ("match", marker) if final else ("hold", None)
            if _is_marker_boundary(remainder[0]):
                return "match", marker
            # Marker followed by a word character is not this marker.
        elif not final and marker.startswith(probe):
            return "hold", None
    return "no_match", None


def classify_response_content(content: str) -> tuple[str, str | None]:
    """Return ``(kind, marker)`` for a complete response text.

    ``kind`` is one of ``"image"``, ``"webcontent"``, ``"no_answer"`` or ``"text"``.
    Markers are anchored to the start of the response (after leading whitespace).
    """
    state, marker = probe_response_marker(content, final=True)
    if state == "match" and marker is not None:
        if marker == GENERATE_IMAGE_MARKER:
            return "image", marker
        if marker in WEBCONTENT_MARKERS:
            return "webcontent", marker
        if marker == NO_ANSWER_MARKER:
            return "no_answer", marker
    return "text", None
