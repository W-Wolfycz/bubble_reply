from __future__ import annotations

import unittest

from bubble_reply.domain.text_rules import (
    escape_literal_newlines,
    prepare_text_for_planning,
    strip_bubble_reply_xml_tags,
)


class TextRuleTests(unittest.TestCase):
    def test_placeholder_newlines_restore_per_config(self) -> None:
        """占位符还原错 → 正文里多出/丢掉字面量 \\r\\n，肉眼要逐字比对才发现。"""
        # 占位符 = 主 LLM 原文的字面量，按配置还原为字面量或真实换行。
        value = (
            "a<bubble-cr/>b<bubble-lf/>c"
            "<bubble-crlf/>d<bubble-lfcr/>e"
        )
        self.assertEqual(
            prepare_text_for_planning(value),
            "a\\rb\\nc\\r\\nd\\n\\re",
        )
        self.assertEqual(
            prepare_text_for_planning(value, interpret_literals=True),
            "a\nb\nc\nd\ne",
        )

    def test_escape_literal_newlines_ordered(self) -> None:
        """转义顺序反转 → 真实换行与字面量互换，正文形态静默改变。"""
        value = escape_literal_newlines("a\\r\\nb\\n\\rc\\nd\\re")
        self.assertEqual(
            value,
            "a<bubble-crlf/>b<bubble-lfcr/>c<bubble-lf/>d<bubble-cr/>e",
        )

    def test_bubble_reply_xml_fallback_respects_namespace_boundary(self) -> None:
        # 守标签正则的边界：丢了会把 <bubble-replying> 这种用户正文静默吃掉。
        value = strip_bubble_reply_xml_tags(
            "<bubble-replying>保留</bubble-replying>"
        )
        self.assertEqual(value, "<bubble-replying>保留</bubble-replying>")

if __name__ == "__main__":
    unittest.main()
