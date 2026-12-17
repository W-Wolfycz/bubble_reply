"""
本地 Typst 出图：不依赖 AstrBot 的 t2i 端点、不依赖浏览器、也不依赖任何 CDN。

选 Typst 而不是 HTML + 无头浏览器，图的是没有整套运维负担：不需要约 150MB 的 Chromium 下载、
不需要后台预热与「浏览器就绪前先退回内置渲染」的窗口、也没有浏览器崩溃恢复。
`typst` 只是一个普通 PyPI wheel（自带编译器），编译在进程内完成。

可读性的关键不是画得多好看，而是**每行字数**：聊天平台按宽度适配图片，所以每行字数越少，
字在手机上就越大。页面宽度因此由「每行字数 × 字号」算出，而不是写死像素宽度。

失败一律抛 `LocalRenderError`，由调用方回退到 AstrBot 内置渲染——这条路径没有浏览器可预热，
所以也没有「就绪」概念。
"""

from __future__ import annotations

import asyncio
import secrets
from pathlib import Path

from ..config import RenderFont
from .cjk_fonts import (
    FALLBACK_FAMILY,
    available_families,
    cached_fallback_path,
    ensure_fallback_font,
    has_cjk_family,
    is_readable_font_file,
)
from .markdown_typst import render_markdown_typst

DEFAULT_FONT_SIZE_PT = 17.0
DEFAULT_MAX_CHARS_PER_LINE = 28
DEFAULT_MARGIN_PT = 22.0
# 输出像素宽度：只影响清晰度，不影响每行字数（那由 page 宽度与字号决定）。
DEFAULT_TARGET_WIDTH_PX = 820
# 发送路径上等待单次编译的上限；正常在几百毫秒内完成。
LOCAL_RENDER_TIMEOUT_SECONDS = 20.0
_POINTS_PER_INCH = 72.0

# Typst 的西文族放在前面、中文族放在后面：按字符逐个回退，所以西文走 Times、
# 汉字落到中文族。微软楷体/新罗马是商业字体不能随插件分发，只能优先用系统里的，
# 系统没有时回退到随插件分发的 Tinos（与 Times New Roman 度量兼容）与霞鹜文楷。
_LATIN_FONTS = (
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Tinos",
    "Libertinus Serif",
)
_CJK_FONTS: dict[RenderFont, tuple[str, ...]] = {
    RenderFont.KAI: (
        "KaiTi",
        "楷体",
        "Kaiti SC",
        "STKaiti",
        FALLBACK_FAMILY,
    ),
    RenderFont.SONG: (
        "SimSun",
        "宋体",
        "Songti SC",
        "STSong",
        "Noto Serif CJK SC",
        "Source Han Serif SC",
        FALLBACK_FAMILY,
    ),
    RenderFont.HEI: (
        "Microsoft YaHei",
        "微软雅黑",
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        FALLBACK_FAMILY,
    ),
}


class LocalRenderError(RuntimeError):
    """本地渲染不可用或失败。"""


def font_stack(font: RenderFont) -> tuple[str, ...]:
    """
    西文族在前、中文族在后。

    最后一族是兜底的中文衬线体：系统装了中文字体时用不到它，
    系统一个都没有时才由 `ensure_fallback_font` 下载到 plugin_data 缓存后用上（见
    services/cjk_fonts.py）。
    """
    return _LATIN_FONTS + _CJK_FONTS.get(font, _CJK_FONTS[RenderFont.KAI])


def page_width_pt(font_size_pt: float, max_chars_per_line: int) -> float:
    """按「每行字数 × 字号」算页面宽度：中文字宽约等于 1em。"""
    return max(1, int(max_chars_per_line)) * float(font_size_pt)


def pixels_per_inch(page_width_pt_value: float, target_width_px: int) -> float:
    """让编译出来的 PNG 宽度接近 target_width_px。"""
    if page_width_pt_value <= 0:
        return _POINTS_PER_INCH
    return float(target_width_px) / page_width_pt_value * _POINTS_PER_INCH


def build_document(
    template: str,
    body_markup: str,
    *,
    page_width_pt_value: float,
    margin_pt: float,
    font_size_pt: float,
    fonts: tuple[str, ...] = (),
    plugin_name: str = "",
    plugin_version: str = "",
) -> str:
    """
    填充模板。

    正文必须最后注入：正文里出现 `{{ page_width_pt }}` 一类字样时，
    先注入正文会被后续替换动作改写（模板占位符替换是纯字符串替换，不是渲染引擎）。
    """
    document = template.replace("{{ page_width_pt }}", f"{page_width_pt_value:g}pt")
    document = document.replace("{{ margin_pt }}", f"{margin_pt:g}pt")
    document = document.replace("{{ font_size_pt }}", f"{font_size_pt:g}pt")
    document = document.replace("{{ font_stack }}", _format_font_stack(fonts))
    document = document.replace("{{ plugin_name }}", plugin_name)
    document = document.replace("{{ plugin_version }}", plugin_version)
    return document.replace("{{ body }}", body_markup)


def _format_font_stack(fonts: tuple[str, ...]) -> str:
    return ", ".join(f'"{name}"' for name in fonts)


class LocalImageRenderer:
    """跨事件复用一个 Typst 编译器，渲染时串行化。"""

    def __init__(
        self,
        *,
        template_path: Path,
        cache_dir: Path,
        output_dir: Path,
        font_size_pt: float = DEFAULT_FONT_SIZE_PT,
        max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
        margin_pt: float = DEFAULT_MARGIN_PT,
        target_width_px: int = DEFAULT_TARGET_WIDTH_PX,
        font: RenderFont = RenderFont.KAI,
        plugin_name: str = "",
        plugin_version: str = "",
    ) -> None:
        self._template_path = template_path
        self._cache_dir = cache_dir
        self._output_dir = output_dir
        self._fonts = font_stack(font)
        # 页眉用：插件显示名与版本，写进图里方便一眼看出是哪套配置出的图。
        self._plugin_name = plugin_name
        self._plugin_version = plugin_version
        self._font_size_pt = max(6.0, min(float(font_size_pt), 48.0))
        self._margin_pt = max(0.0, float(margin_pt))
        chars = max(8, int(max_chars_per_line))
        self._page_width_pt = page_width_pt(self._font_size_pt, chars)
        self._ppi = pixels_per_inch(self._page_width_pt, target_width_px)
        self._lock = asyncio.Lock()
        self._compiler = None
        self._template = ""
        self._font_paths: tuple[Path, ...] = ()
        self._fonts_ready = False
        self._download_task: asyncio.Task[None] | None = None

    def _load_template(self) -> str:
        if not self._template:
            self._template = self._template_path.read_text(encoding="utf-8")
        return self._template

    def _ensure_compiler(self):
        if self._compiler is None:
            import typst

            # root 指向输出目录：正文万一逃过转义也读不到该目录之外的文件。
            self._compiler = typst.Compiler(
                root=str(self._output_dir),
                font_paths=[str(path) for path in self._font_paths],
            )
        return self._compiler

    async def _prepare_fonts(self) -> bool:
        """
        确认这次渲染有中文字体可用；没有就在后台下载兜底字体。

        返回 False 表示现在还不能出图（调用方回退内置渲染），绝不用豆腐块糊过去。
        """
        if self._fonts_ready:
            return True
        cached = cached_fallback_path(self._cache_dir)
        families = await asyncio.to_thread(available_families, (self._cache_dir,))
        # 缓存目录只要有内容就挂上：里面可能是下载的兜底字体，也可能是用户自己放的字体，
        # 两种都得让编译器看得见，否则「找到了中文字体」和「编译器用得上」会对不上。
        font_paths = (self._cache_dir,) if self._cache_dir.is_dir() else ()
        # 只认「读得出来的字体文件」：半截或错误页缓存被当成可用字体的话，Typst 找不到
        # 那个族名，出图会静默变成豆腐块——正好击穿「绝不输出方块」这条承诺。
        if has_cjk_family(families) or is_readable_font_file(cached):
            self._font_paths = font_paths
            self._fonts_ready = True
            return True
        if self._download_task is None:
            # 下载可能要几十秒，放后台；这一次先用内置渲染，不卡住回复。
            # 持有任务引用，避免被垃圾回收提前取消。
            self._download_task = asyncio.create_task(self._download_fallback())
        return False

    async def _download_fallback(self) -> None:
        try:
            await ensure_fallback_font(self._cache_dir)
        except Exception:
            # 下载失败就继续用内置渲染；每次渲染都会再试一次（缓存未命中）。
            self._download_task = None

    def _compile_blocking(self, document: str) -> str:
        # 目录必须先建：typst.Compiler(root=...) 在 root 不存在时直接抛 FileNotFoundError，
        # 而首次出图时这个目录本来就不存在——顺序颠倒会让本地渲染第一次就永久失败。
        self._output_dir.mkdir(parents=True, exist_ok=True)
        compiler = self._ensure_compiler()
        output_path = self._output_dir / f"render-{secrets.token_hex(8)}.png"
        compiler.compile(
            input=document.encode("utf-8"),
            output=str(output_path),
            format="png",
            ppi=self._ppi,
        )
        return str(output_path)

    async def render(self, plain_text: str) -> str:
        """把纯文本渲染成 PNG 并返回文件路径；调用方负责登记/清理该文件。"""
        async with self._lock:
            if not await self._prepare_fonts():
                raise LocalRenderError("缺少中文字体，兜底字体仍在下载")
            document = build_document(
                self._load_template(),
                render_markdown_typst(plain_text),
                page_width_pt_value=self._page_width_pt,
                margin_pt=self._margin_pt,
                font_size_pt=self._font_size_pt,
                fonts=self._fonts,
                plugin_name=self._plugin_name,
                plugin_version=self._plugin_version,
            )
            # 编译是同步 CPU 工作，放到线程里，别占住事件循环。
            return await asyncio.to_thread(self._compile_blocking, document)
