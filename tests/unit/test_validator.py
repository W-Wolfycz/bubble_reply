from __future__ import annotations

import unittest

from bubble_reply.domain.validator import (
    validate_layout_only_change,
    validate_relaxed_candidate,
)


class ValidatorTests(unittest.TestCase):
    def test_rejects_text_changes_with_the_right_reason(self) -> None:
        """严格模式必须逐字保留正文：每一行对应一个独立拒绝分支，reason 漂移会让排查失去依据。"""
        cases = [
            ("你好。", "你好！", "changed_character"),
            ("ab", "a b", "added_character"),
            ("abc", "ac", "removed_character"),
            ("abc", "<output>abc</output>", "unexpected_wrapper"),
        ]
        for original, candidate, reason in cases:
            with self.subTest(reason=reason):
                result = validate_layout_only_change(original, candidate)
                self.assertFalse(result.accepted)
                self.assertEqual(result.reason_code, reason)

    def test_relaxed_mode_rejects_excessive_length_changes(self) -> None:
        """放宽模式仍有长度容差：越界被放行后正文会被静默换成另一种分段。"""
        expanded = validate_relaxed_candidate("a" * 100, "b" * 111)
        contracted = validate_relaxed_candidate("a" * 100, "b" * 89)
        self.assertEqual(expanded.reason_code, "excessive_length_change")
        self.assertEqual(contracted.reason_code, "excessive_length_change")

if __name__ == "__main__":
    unittest.main()
