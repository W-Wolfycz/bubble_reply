from __future__ import annotations

import unittest

from bubble_reply.services.markdown_typst import escape_markup, render_markdown_typst


class EscapeMarkupTests(unittest.TestCase):
    def test_comment_shorthand_cannot_swallow_the_rest_of_the_line(self) -> None:
        """URL 里的 `//` 漏转义会把该行后半截整段吞掉，正文静默少一截。"""
        rendered = escape_markup("看 https://a.com/b 这段")
        self.assertNotIn("//", rendered)
        self.assertIn(r"https:\/\/a.com\/b", rendered)
        self.assertIn("这段", rendered)


class InlineFormattingTests(unittest.TestCase):
    def test_unsafe_link_scheme_keeps_only_the_label(self) -> None:
        """危险链接方案是安全边界：不能进文档，也不能把 URL 留在可见文本里。"""
        rendered = render_markdown_typst("[点我](javascript:alert(1))")
        self.assertNotIn("#link", rendered)
        self.assertNotIn("javascript", rendered)
        self.assertIn("点我", rendered)


if __name__ == "__main__":
    unittest.main()
