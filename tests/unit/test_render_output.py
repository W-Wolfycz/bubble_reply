from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bubble_reply.services.render_output import is_usable_image_file

_PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
    "0000000c4944415478da63f8cfc0000003010100f70341430000000049454e44ae426082"
)


class IsUsableImageFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = Path(self._dir.name)

    def _write(self, name: str, payload: bytes) -> str:
        path = self.root / name
        path.write_bytes(payload)
        return str(path)

    def test_error_response_body_is_rejected(self) -> None:
        # 守真实缺陷：return_url=False 不检查状态码，4xx/5xx 错误体会落成 .jpg，
        # 不校验就会把坏图挂出去而不是回退原文。
        bodies = {
            "json.jpg": b'{"error": "internal server error"}',
            "html.jpg": b"<html><body>502 Bad Gateway</body></html>",
        }
        for name, payload in bodies.items():
            with self.subTest(name=name):
                self.assertFalse(is_usable_image_file(self._write(name, payload)))

if __name__ == "__main__":
    unittest.main()
