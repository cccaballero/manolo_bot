"""Static onboarding messages for the Telegram adapter.

``/start`` and ``/help`` must work without an LLM call: they stay fast and
remain available even when the configured LLM provider is down.
"""

import html

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

_SPANISH_LANGUAGES = {"es", "spa", "spanish", "español", "espanol"}


def _is_spanish(language: str | None) -> bool:
    """Return True when the configured language looks Spanish."""
    normalized = (language or "").strip().lower()
    return normalized in _SPANISH_LANGUAGES or normalized.startswith(("es-", "es_"))


def _escaped_bot_name(bot_name: str) -> str:
    """Escape the bot name before embedding it in an HTML message."""
    return html.escape((bot_name or "Manolo").strip(), quote=False)


def build_start_text(bot_name: str, language: str | None = None) -> str:
    """Build the /start welcome message in the configured language."""
    name = _escaped_bot_name(bot_name)
    if _is_spanish(language):
        return (
            f"¡Hola! Soy <b>{name}</b>, un agente de IA autoalojado para Telegram.\n\n"
            "Puedo buscar en la web, leer documentos, usar herramientas MCP y recordar el contexto de la "
            "conversación.\n\n"
            "En privado, escríbeme directamente. En grupos, mencióname o responde a uno de mis mensajes.\n\n"
            "Si te resulto útil, una ⭐ en GitHub ayuda a que más gente me encuentre."
        )
    return (
        f"Hi! I'm <b>{name}</b>, a self-hosted AI agent for Telegram.\n\n"
        "I can search the web, read documents, use MCP tools, and remember conversation context.\n\n"
        "In private, just message me. In groups, mention me or reply to one of my messages.\n\n"
        "If you find me useful, a ⭐ on GitHub helps other people discover the project."
    )


def build_help_text(bot_name: str, language: str | None = None) -> str:
    """Build the /help command reference in the configured language."""
    name = _escaped_bot_name(bot_name)
    if _is_spanish(language):
        return (
            f"<b>{name} — ayuda</b>\n\n"
            "<b>Comandos</b>\n"
            "/start — mensaje de bienvenida y enlaces del proyecto\n"
            "/help — esta ayuda\n"
            "/flushcontext — borra el contexto de la conversación (admins en grupos)\n"
            "/flushmemory — reinicia la memoria a largo plazo (modo deep_agent; admins en grupos)\n"
            "/flushschedules — elimina las acciones programadas (admins en grupos)\n\n"
            "<b>Consejos</b>\n"
            "• En grupos, mencióname o responde a uno de mis mensajes.\n"
            "• Envíame un documento o una foto y pregúntame sobre ello.\n"
            "• Pídeme que recuerde algo para más tarde.\n\n"
            "Más información en la documentación."
        )
    return (
        f"<b>{name} — help</b>\n\n"
        "<b>Commands</b>\n"
        "/start — welcome message and project links\n"
        "/help — this help\n"
        "/flushcontext — clears the conversation context (admins in groups)\n"
        "/flushmemory — resets long-term memory (deep_agent mode; admins in groups)\n"
        "/flushschedules — removes scheduled actions (admins in groups)\n\n"
        "<b>Tips</b>\n"
        "• In groups, mention me or reply to one of my messages.\n"
        "• Send me a document or photo and ask about it.\n"
        "• Ask me to remember something for later.\n\n"
        "More details in the documentation."
    )


def build_project_keyboard(
    bot_username: str,
    github_url: str = "",
    docs_url: str = "",
) -> InlineKeyboardMarkup | None:
    """Build the project-links keyboard, omitting empty or missing links.

    A username without the leading ``@`` is used to build the Telegram
    ``?startgroup=true`` link. Returns ``None`` when there is nothing to show.
    """
    github_url = (github_url or "").strip()
    docs_url = (docs_url or "").strip()
    username = (bot_username or "").strip().lstrip("@")

    rows: list[list[InlineKeyboardButton]] = []
    if github_url:
        rows.append([InlineKeyboardButton(text="⭐ Star on GitHub", url=github_url)])
    if docs_url:
        rows.append([InlineKeyboardButton(text="📖 Documentation", url=docs_url)])
    if username:
        rows.append(
            [
                InlineKeyboardButton(
                    text="➕ Add to group",
                    url=f"https://t.me/{username}?startgroup=true",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows) if rows else None
