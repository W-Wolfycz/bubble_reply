"""
中文字体可用性判断与兜底字体下载。

不把字体打进仓库：微软楷体/宋体/雅黑与 Times New Roman 是商业字体不能分发，
开源字体也会白白把插件包撑大（实测随包一份开源中文衬线体就要 6MB）。所以：

1. 优先用系统已装的中文字体（Windows 自带楷体/宋体/雅黑，macOS 自带苹方/宋体，
   Linux 通常有 Noto CJK 或文泉驿）；西文用系统 Times New Roman。
2. 确认系统一个中文字体族都没有时，才把开源的站酷小薇下载到 plugin_data 下缓存并复用。
3. 下载失败就不做本地渲染，交给 AstrBot 内置渲染——**绝不输出豆腐块**。

实测教训：Typst 二进制里虽然带着 `STKaiti`/`Fandol` 之类的中文字体名，但不可用作回退，
指定这些族名同样只能拿到豆腐块，所以"系统没有时必须自己准备一份"这件事绕不过去。
"""

from __future__ import annotations

import asyncio
import shutil
import urllib.request
from collections.abc import Iterable, Sequence
from pathlib import Path

FALLBACK_FAMILY = "ZCOOL XiaoWei"
FALLBACK_FILENAME = "ZCOOLXiaoWei-Regular.ttf"
FALLBACK_URL = (
    "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/zcoolxiaowei/"
    "ZCOOLXiaoWei-Regular.ttf"
)
# 站酷小薇是 SIL OFL 1.1，来源 https://github.com/google/fonts/tree/main/ofl/zcoolxiaowei
# 低于这个大小基本只可能是错误页/半截文件（实测断点续传写坏过一次）。
FALLBACK_MIN_BYTES = 512 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 120.0

# 常见的中文字体族名（统一小写比较）。命中任意一个就说明这台机器不需要下载兜底字体。
CJK_FAMILY_CANDIDATES = frozenset(
    name.casefold()
    for name in (
        "KaiTi",
        "楷体",
        "Kaiti SC",
        "STKaiti",
        "SimSun",
        "宋体",
        "Songti SC",
        "STSong",
        "NSimSun",
        "Microsoft YaHei",
        "微软雅黑",
        "Microsoft JhengHei",
        "PingFang SC",
        "PingFang TC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "Noto Serif CJK SC",
        "Source Han Sans SC",
        "Source Han Serif SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "AR PL UMing CN",
        "AR PL UKai CN",
        "FandolSong",
        "FandolHei",
        "SimHei",
        "黑体",
        "Droid Sans Fallback",
        "Unifont",
    )
)

_SFNT_MAGICS = (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")


def has_cjk_family(families: Iterable[str]) -> bool:
    """可用字体族里是否已有中文字体（大小写与首尾空白都不敏感）。"""
    return bool({name.strip().casefold() for name in families} & CJK_FAMILY_CANDIDATES)


def is_readable_font_file(path: Path) -> bool:
    """文件存在、够大且 sfnt 头正确——防的是错误页被当字体缓存下来。"""
    try:
        if not path.is_file() or path.stat().st_size < FALLBACK_MIN_BYTES:
            return False
        with path.open("rb") as handle:
            return handle.read(4) in _SFNT_MAGICS
    except OSError:
        return False


def available_families(font_dirs: Sequence[Path]) -> set[str]:
    """问 Typst 现在能用到哪些字体族（含系统字体与内嵌字体）。"""
    import typst

    existing = [str(path) for path in font_dirs if path.is_dir()]
    fonts = typst.Fonts(
        include_system_fonts=True,
        include_embedded_fonts=True,
        **({"font_paths": existing} if existing else {}),
    )
    return {str(name) for name in fonts.families()}


def cached_fallback_path(cache_dir: Path) -> Path:
    return cache_dir / FALLBACK_FILENAME


def _download_sync(url: str, target: Path, timeout: float) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        data = response.read()
    target.write_bytes(data)


async def ensure_fallback_font(
    cache_dir: Path,
    *,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path | None:
    """确保兜底字体在缓存里；已缓存则直接用，下载失败返回 None。"""
    target = cached_fallback_path(cache_dir)
    if is_readable_font_file(target):
        return target
    if target.exists():
        target.unlink(missing_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # 先写临时文件再改名：中途失败不会留下一个能被当缓存命中的半截字体。
        await asyncio.to_thread(_download_sync, FALLBACK_URL, partial, timeout)
        if not is_readable_font_file(partial):
            partial.unlink(missing_ok=True)
            return None
        shutil.move(str(partial), str(target))
    except Exception:
        partial.unlink(missing_ok=True)
        return None
    return target
