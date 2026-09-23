from __future__ import annotations

import asyncio
import logging
import unittest

from bubble_reply.config import DelayConfig
from bubble_reply.domain.models import ComponentToken, DeliveryPlan, PlannedSegment
from bubble_reply.services.delivery_orchestrator import (
    ConfiguredDelayPolicy,
    DeliveryOrchestrator,
    DeliveryOutcome,
)


def segment(text: str, *, reply: bool = False) -> PlannedSegment:
    components = [ComponentToken("Plain", text)]
    reply_token = None
    if reply:
        reply_token = ComponentToken("Reply", object())
        components.insert(0, reply_token)
    return PlannedSegment.from_components(
        components,
        auto_reply_component=reply_token,
    )


def delay_config(seconds: float = 0.0) -> DelayConfig:
    return DelayConfig(seconds=seconds)


class FakeGateway:
    def __init__(self, failure_at: int | None = None, cancel_at: int | None = None):
        self.failure_at = failure_at
        self.cancel_at = cancel_at
        self.send_count = 0
        self.replacements: list[list[tuple[str, ...]]] = []
        self.sent: list[str] = []
        self.partial_reason: str | None = None

    def replace_result_segments(self, segments: list[PlannedSegment]) -> None:
        self.replacements.append([segment.component_kinds for segment in segments])

    async def send_active(self, current: PlannedSegment) -> None:
        self.send_count += 1
        self.sent.append(str(current.components[-1].payload))
        if self.cancel_at == self.send_count:
            raise asyncio.CancelledError
        if self.failure_at == self.send_count:
            raise RuntimeError("simulated")

    def mark_partial_failure(self, reason: str) -> None:
        self.partial_reason = reason


class DeliveryOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def orchestrator(self, seconds: float = 0.0, sleep=asyncio.sleep):
        return DeliveryOrchestrator(
            ConfiguredDelayPolicy(delay_config(seconds)),
            logging.getLogger("bubble-reply-test"),
            sleep_func=sleep,
        )

    async def test_exception_never_restores_current_segment(self) -> None:
        plan = DeliveryPlan(
            [segment("a"), segment("b")],
            [segment("c")],
            "segmented",
            "test",
        )
        gateway = FakeGateway(failure_at=1)
        outcome = await self.orchestrator().execute(plan, gateway, trace_id="demo")
        self.assertEqual(outcome, DeliveryOutcome.AMBIGUOUS_FAILURE)
        self.assertEqual(gateway.sent, ["a"])
        # 断言落在**最后一次**写回上：第一次写回是发送前的常规回退，恒等于初始链，
        # 拿它断言抓不到失败路径的 bug（本轮审查发现的恒真断言）。
        self.assertEqual(gateway.replacements[-1], [("Plain",), ("Plain",)])
        # 只有一次写回 = 失败路径没有把可能已送达的那段塞回链上（避免重复消息）。
        self.assertEqual(len(gateway.replacements), 1)
        self.assertEqual(gateway.partial_reason, DeliveryOutcome.AMBIGUOUS_FAILURE.value)

    async def test_second_segment_failure_leaves_only_tail(self) -> None:
        plan = DeliveryPlan(
            [segment("a"), segment("b")],
            [segment("c")],
            "segmented",
            "test",
        )
        gateway = FakeGateway(failure_at=2)
        outcome = await self.orchestrator().execute(plan, gateway, trace_id="demo")
        self.assertEqual(gateway.sent, ["a", "b"])
        self.assertEqual(gateway.replacements[-1], [("Plain",)])
        # 先成功再失败也算 ambiguous：标记漏了会让上层以为「什么都没发出去」而重发。
        self.assertEqual(outcome, DeliveryOutcome.AMBIGUOUS_FAILURE)
        self.assertEqual(gateway.partial_reason, DeliveryOutcome.AMBIGUOUS_FAILURE.value)

if __name__ == "__main__":
    unittest.main()
