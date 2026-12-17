"""
读取插件自身的显示名与版本，供出图页眉使用。

单独成模块是为了可测：这段逻辑原本写在 main.py 里，而 main.py 依赖 astrbot、本地不能导入，
于是「正则写错 → 页眉静默变空」这类问题只能靠肉眼发现。这里只做纯解析，不碰 AstrBot。
"""

from __future__ import annotations

import re
from pathlib import Path

_METADATA_FILENAME = "metadata.yaml"


def parse_plugin_identity(text: str) -> tuple[str, str]:
    """
    从 metadata.yaml 文本里取「显示名, 版本」。

    显示名优先 `display_name`，缺失时退回 `name`；版本允许被引号包着。任何一项读不到就返回空串，
    页眉相应地少显示一段，而不是报错。
    """
    display = re.search(r"^display_name:\s*(.+?)\s*$", text, re.MULTILINE)
    name = re.search(r"^name:\s*(.+?)\s*$", text, re.MULTILINE)
    version = re.search(r"^version:\s*[\"']?(.+?)[\"']?\s*$", text, re.MULTILINE)
    label = display or name
    return (
        label.group(1).strip().strip("\"'") if label else "",
        version.group(1).strip() if version else "",
    )


def read_plugin_identity(plugin_dir: Path) -> tuple[str, str]:
    """读插件目录下的 metadata.yaml；文件不可读时返回两个空串。"""
    try:
        text = (plugin_dir / _METADATA_FILENAME).read_text(encoding="utf-8")
    except OSError:
        return "", ""
    return parse_plugin_identity(text)
