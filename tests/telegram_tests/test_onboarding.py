import unittest

from manolo_bot.telegram.onboarding import (
    build_help_text,
    build_project_keyboard,
    build_start_text,
)


class TestOnboarding(unittest.TestCase):
    def test_start_text_mentions_bot_name(self):
        text = build_start_text("Manolo")
        self.assertIn("<b>Manolo</b>", text)
        self.assertIn("self-hosted AI agent", text)

    def test_start_text_escapes_bot_name(self):
        text = build_start_text("Mano<lo>")
        self.assertIn("Mano&lt;lo&gt;", text)
        self.assertNotIn("<lo>", text)

    def test_start_text_spanish(self):
        text = build_start_text("Manolo", "Spanish")
        self.assertIn("agente de IA autoalojado", text)
        self.assertIn("GitHub", text)

    def test_help_text_lists_commands(self):
        text = build_help_text("Manolo")
        for command in ("/start", "/help", "/flushcontext", "/flushmemory", "/flushschedules"):
            self.assertIn(command, text)

    def test_project_keyboard_contains_links(self):
        keyboard = build_project_keyboard(
            "@ManoloBot",
            "https://github.com/cccaballero/manolo_bot",
            "https://manolo-bot.readthedocs.io/",
        )
        self.assertIsNotNone(keyboard)
        urls = [button.url for row in keyboard.inline_keyboard for button in row]
        self.assertIn("https://github.com/cccaballero/manolo_bot", urls)
        self.assertIn("https://manolo-bot.readthedocs.io/", urls)
        self.assertIn("https://t.me/ManoloBot?startgroup=true", urls)

    def test_project_keyboard_omits_empty_links(self):
        keyboard = build_project_keyboard("ManoloBot", "", "")
        self.assertIsNotNone(keyboard)
        self.assertEqual(len(keyboard.inline_keyboard), 1)
        self.assertEqual(keyboard.inline_keyboard[0][0].url, "https://t.me/ManoloBot?startgroup=true")

    def test_project_keyboard_returns_none_without_links(self):
        self.assertIsNone(build_project_keyboard("", "", ""))


if __name__ == "__main__":
    unittest.main()
