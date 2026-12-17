"""
校验文转图产出是否真的是可用图片。

AstrBot 的 `download_image_by_url`（`return_url=False` 路径）不检查 HTTP 状态码：
t2i 端点返回 4xx/5xx 时，错误响应体会被原样写进 `.jpg` 并当作成功结果返回。不校验就直接挂进消息链，
用户会收到一张打不开的坏图，而不是回退原文。
"""

from __future__ import annotations

import os

# 渲染是发送路径上的同步等待，端点挂起时不能无限拖住回复。
RENDER_TIMEOUT_SECONDS = 30.0

_IMAGE_HEADERS: tuple[bytes, ...] = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF87a",
    b"GIF89a",
    b"BM",  # BMP
)
_MIN_HEADER_BYTES = 12


def is_usable_image_file(path: str) -> bool:
    """路径存在、非空且文件头是已知图片格式时返回 True。"""
    if not path:
        return False
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < _MIN_HEADER_BYTES:
            return False
        with open(path, "rb") as handle:
            header = handle.read(_MIN_HEADER_BYTES)
    except OSError:
        return False
    if header.startswith(_IMAGE_HEADERS):
        return True
    # WEBP: RIFF????WEBP
    return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
