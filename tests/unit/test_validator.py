"""验证器：严格模式逐字保留正文，放宽模式只放行长度变化在容差内的候选。"""

from __future__ import annotations

import unittest

from bubble_reply.domain.text_rules import NEWLINE_PLACEHOLDERS
from bubble_reply.domain.validator import (
    validate_layout_only_change,
    validate_relaxed_candidate,
)


class ValidatorTests(unittest.TestCase):
    def test_validate_layout_only_change_rejects_every_text_edit(self) -> None:
        """validate_layout_only_change 漏一条拒绝分支，分段模型就能静默改掉要发出去的正文。"""
        cases = [
            ("你好。", "你好！"),  # 改字
            ("ab", "a b"),  # 加空格
            ("abc", "ac"),  # 删字
            ("abc", "<output>abc</output>"),  # 加壳
        ]
        for original, candidate in cases:
            with self.subTest(original=original, candidate=candidate):
                # 只守「必须被拒」：具体 reason 是源码字面量，读一眼即可核对。
                self.assertFalse(validate_layout_only_change(original, candidate).accepted)
        # 占位符种类与保护列表必须一致：漏掉一种，正文里的换行转义会被静默删掉。
        for placeholder in NEWLINE_PLACEHOLDERS:
            with self.subTest(placeholder=placeholder):
                result = validate_layout_only_change(f"a{placeholder}b", "ab")
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason_code, "placeholder_modified")

    def test_validate_relaxed_candidate_rejects_excessive_length_changes(self) -> None:
        """validate_relaxed_candidate 的容差算反，越界候选被采纳后正文被静默换成模型版本。"""
        expanded = validate_relaxed_candidate("a" * 100, "b" * 111)
        contracted = validate_relaxed_candidate("a" * 100, "b" * 89)
        self.assertEqual(expanded.reason_code, "excessive_length_change")
        self.assertEqual(contracted.reason_code, "excessive_length_change")


if __name__ == "__main__":
    unittest.main()
