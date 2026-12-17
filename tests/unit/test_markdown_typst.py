from __future__ import annotations

import unittest

from bubble_reply.services.markdown_typst import render_markdown_typst


class UnsafeLinkTests(unittest.TestCase):
    def test_render_markdown_typst_drops_unsafe_link_schemes(self) -> None:
        """render_markdown_typst 的前缀白名单漏一项，javascript: 这类链接就被写进文档。"""
        cases = [
            # (输入, 必须消失的协议)
            ("[点我](javascript:alert)", "javascript"),
            ("[文档](ftp://a.com/x)", "ftp"),
            ("前[点我](vbscript:msgbox)后", "vbscript"),
        ]
        for text, scheme in cases:
            with self.subTest(scheme=scheme):
                rendered = render_markdown_typst(text)
                self.assertNotIn("#link", rendered)
                self.assertNotIn(scheme, rendered)
        # 反向：允许的协议必须真的生成链接，否则上面的断言在同一条错误实现下也会通过。
        self.assertIn("#link", render_markdown_typst("[文档](https://a.com/x)"))


if __name__ == "__main__":
    unittest.main()
