from __future__ import annotations

import unittest

from bubble_reply.config import ComponentPolicy, MediaPolicyConfig
from bubble_reply.domain.models import ComponentToken
from bubble_reply.domain.planner import plan_delivery


def media(
    image: ComponentPolicy = ComponentPolicy.EMBED,
) -> MediaPolicyConfig:
    return MediaPolicyConfig(image=image)


class PlannerTests(unittest.TestCase):
    def test_plain_lines_leave_last_segment_to_respond(self) -> None:
        """投递协议不变量：最后一段必须留给 RespondStage，否则尾段被主动发送两次或整段丢失。"""
        plan = plan_delivery(
            [ComponentToken("Plain", "a\nb\nc")],
            media=media(),
        )
        self.assertEqual(plan.mode, "segmented")
        self.assertEqual(len(plan.active_segments), 2)
        self.assertEqual(len(plan.respond_segments), 1)


if __name__ == "__main__":
    unittest.main()
