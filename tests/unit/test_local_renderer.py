from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bubble_reply.services.local_renderer import LocalImageRenderer


class PrepareFontsTests(unittest.TestCase):
    """`_prepare_fonts` 决定「用系统字体 / 用缓存 / 去下载 / 这次不出图」，四条路都影响流量与体验。"""

    def _renderer(self, tmp: str) -> LocalImageRenderer:
        return LocalImageRenderer(
            template_path=Path(tmp) / "template.typ",
            cache_dir=Path(tmp) / "fonts",
            output_dir=Path(tmp) / "out",
        )

    def test_only_downloads_when_the_host_has_no_cjk_font(self) -> None:
        """有系统中文字体时绝不能下载 6MB（Windows 自带楷体/宋体/雅黑）；
        一个都没有时这一轮不出图（交给内置渲染）并在后台开始下载，绝不用方块糊过去。
        """
        with tempfile.TemporaryDirectory() as tmp:
            renderer = self._renderer(tmp)
            with mock.patch("bubble_reply.services.local_renderer.available_families",
                            return_value={"Times New Roman", "KaiTi"}), mock.patch(
                "bubble_reply.services.local_renderer.ensure_fallback_font"
            ) as download:
                self.assertTrue(asyncio.run(renderer._prepare_fonts()))
            download.assert_not_called()
            self.assertEqual(renderer._font_paths, ())

        with tempfile.TemporaryDirectory() as tmp:
            renderer = self._renderer(tmp)
            with mock.patch("bubble_reply.services.local_renderer.available_families",
                            return_value={"DejaVu Sans"}), mock.patch(
                "bubble_reply.services.local_renderer.ensure_fallback_font",
                new=mock.AsyncMock(return_value=None),
            ) as download:
                async def scenario() -> bool:
                    ready = await renderer._prepare_fonts()
                    if renderer._download_task is not None:
                        await renderer._download_task
                    return ready
                self.assertFalse(asyncio.run(scenario()))
            download.assert_awaited()


class BundledAssetTests(unittest.TestCase):
    def test_no_font_is_shipped_in_the_repo(self) -> None:
        # 字体是运行期资源：商业字体不能分发，开源字体也会把插件包撑大（曾随包 6MB）。
        # 一旦有人把字体塞回仓库，这条会失败。
        plugin = Path(__file__).resolve().parents[2]
        shipped = [p.name for p in plugin.rglob("*") if p.suffix.lower() in {".ttf", ".otf", ".ttc"}]
        self.assertEqual(shipped, [], f"字体不应随包分发：{shipped}")


if __name__ == "__main__":
    unittest.main()
