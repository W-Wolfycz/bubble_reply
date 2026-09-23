from __future__ import annotations

import unittest

from bubble_reply.services.smart_reply_tracker import SmartReplyTracker


class SmartReplyTrackerTests(unittest.TestCase):
    def test_session_capacity_evicts_the_oldest(self) -> None:
        # 会话表没有上限会随群/好友数量无限增长（内存泄漏）；只断言「还剩几条」不足以
        # 说明淘汰的是最旧那条，这里直接断言最旧的会话已经查不到。
        tracker = SmartReplyTracker(max_sessions=2)
        tracker.begin("umo-1", "m1")
        tracker.begin("umo-2", "m2")
        tracker.begin("umo-3", "m3")
        self.assertIsNone(tracker.latest_sequence_for("umo-1"))
        self.assertIsNotNone(tracker.latest_sequence_for("umo-2"))
        self.assertIsNotNone(tracker.latest_sequence_for("umo-3"))

    def test_noise_within_threshold_does_not_interrupt(self) -> None:
        # 阈值存在的意义：系统消息/戳一戳刷屏不该让 bot 误判"有人插队"而乱引用；
        # 只有被噪声彻底冲散（超过阈值）才当打断。5 与 6 是这条边界的回归点。
        tracker = SmartReplyTracker(noise_threshold=5)
        mark = tracker.begin("umo-demo", "message-1")
        for _ in range(5):
            tracker.note_noise("umo-demo")
        self.assertFalse(tracker.was_interrupted("umo-demo", mark))

    def test_noise_exceeding_threshold_interrupts(self) -> None:
        tracker = SmartReplyTracker(noise_threshold=5)
        mark = tracker.begin("umo-demo", "message-1")
        for _ in range(6):
            tracker.note_noise("umo-demo")
        self.assertTrue(tracker.was_interrupted("umo-demo", mark))

    def test_note_outgoing_baseline_excludes_own_reply(self) -> None:
        # 序号必须在本轮回复推进之前取：on_decorating_result 不经会话锁串行化，
        # 取晚了就会把自己这条算成「插队」，导致后半句气泡丢掉引用。
        tracker = SmartReplyTracker()
        mark = tracker.begin("umo-demo", "message-1")
        baseline = tracker.note_outgoing("umo-demo")
        self.assertFalse(tracker.was_interrupted("umo-demo", mark, baseline))

if __name__ == "__main__":
    unittest.main()
