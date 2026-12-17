from __future__ import annotations

import re
import unittest

from bubble_reply.config import ComponentPolicy, MediaPolicyConfig, parse_segment_range
from bubble_reply.domain.models import ComponentToken
from bubble_reply.domain.planner import plan_delivery
from bubble_reply.domain.text_rules import clean_segment_text, prepare_text_for_planning


def media() -> MediaPolicyConfig:
    return MediaPolicyConfig(image=ComponentPolicy.EMBED)


class PlannerTests(unittest.TestCase):
    def test_plan_delivery_leaves_the_last_segment_to_respond(self) -> None:
        """plan_delivery 必须把最后一段留给 RespondStage：改错会让尾段双发或整段丢失。"""
        plan = plan_delivery([ComponentToken("Plain", "a\nb\nc")], media=media())
        self.assertEqual(plan.mode, "segmented")
        self.assertEqual(len(plan.active_segments), 2)
        self.assertEqual(len(plan.respond_segments), 1)

    def test_parse_segment_range_normalises_edge_forms(self) -> None:
        """parse_segment_range 把区间解析错只表现为「永远不达标」，用户以为配置生效。"""
        cases = [
            # (原始值, 下限, 上限, 是否要求告警)
            ("2:5", 2, 5, False),
            (" 2 : 5 ", 2, 5, False),
            ("2:", 2, None, False),  # 只写下限
            (":5", None, 5, False),  # 只写上限
            ("", None, None, False),
            ("3", 3, None, False),  # 单数字按「至少 N 段」
            ("0", None, None, False),  # 「至少 0 段」等于不限，不能留成 minimum=0
            ("5:2", None, None, True),  # 写反
            ("abc", None, None, True),
            ("-1:3", None, None, True),
            ("1:2:3", None, None, True),
        ]
        for raw, low, high, invalid in cases:
            with self.subTest(raw=raw):
                parsed, warned = parse_segment_range(raw)
                self.assertEqual((parsed.minimum, parsed.maximum), (low, high))
                self.assertEqual(warned, invalid)


class SegmentCleaningTests(unittest.TestCase):
    def test_clean_segment_text_collapses_blank_lines_and_can_strip_prefixes(self) -> None:
        """clean_segment_text 把连续空行各算一段会让段数虚增，表现为每次都多调一次模型。"""
        fence = "```"
        cases = [
            ("a\nb", "a\nb"),
            ("a\n\nb", "a\nb"),  # 连续两个换行只算一个分段点
            ("a\n\n\nb", "a\nb"),
            ("a\r\n\r\nb", "a\nb"),
            (f"{fence}\ncode\n{fence}\n\ntail", f"{fence}\ncode\n{fence}\ntail"),
            ("   ", ""),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                # 真实流水线顺序：先 prepare（顺带把 \r\n 归一成 \n），再逐段清理。
                self.assertEqual(
                    clean_segment_text(prepare_text_for_planning(text)),
                    expected,
                )

        stripped = clean_segment_text(
            "- one\n- two",
            [re.compile(r"^-\s*", re.MULTILINE)],
        )
        self.assertEqual(stripped, "one\ntwo")


if __name__ == "__main__":
    unittest.main()
