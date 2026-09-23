from __future__ import annotations

import unittest

from bubble_reply.services.cjk_fonts import has_cjk_family


class HasCjkFamilyTests(unittest.TestCase):
    def test_family_detection_covers_platforms_and_normalises_names(self) -> None:
        """认不出 → 白下载 6MB；误判 → 豆腐块。两个方向都要守。"""
        for families in (
            ["Times New Roman", "KaiTi"],
            ["Times New Roman", "宋体"],
            ["Helvetica", "PingFang SC"],
            ["DejaVu Sans", "Noto Sans CJK SC"],
            ["Ubuntu", "WenQuanYi Micro Hei"],
            ["  kaiti  "],
        ):
            with self.subTest(families=families):
                self.assertTrue(has_cjk_family(families))
        self.assertFalse(has_cjk_family(["DejaVu Sans", "Libertinus Serif", "New Computer Modern"]))

if __name__ == "__main__":
    unittest.main()
