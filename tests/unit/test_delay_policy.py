from __future__ import annotations

import unittest

from bubble_reply.config import DelayConfig, DelayMode
from bubble_reply.services.delivery_orchestrator import ConfiguredDelayPolicy


class DelayPolicyTests(unittest.TestCase):
    def test_log_interval_grows_with_decreasing_steps(self) -> None:
        # 守「对数写成了线性或常量」：曲线形状错了看代码看不出来，只会静默改变节奏。
        policy = ConfiguredDelayPolicy(
            DelayConfig(
                seconds=99.0,
                mode=DelayMode.LOG,
                seconds_per_character=99.0,
                minimum_seconds=0.1,
                maximum_seconds=100.0,
                log_base_seconds=0.8,
                log_factor_seconds=0.5,
            )
        )
        self.assertAlmostEqual(policy.seconds_for(0), 0.8)
        early_step = policy.seconds_for(10) - policy.seconds_for(0)
        late_step = policy.seconds_for(110) - policy.seconds_for(100)
        self.assertGreater(early_step, late_step)
        self.assertGreater(late_step, 0)

if __name__ == "__main__":
    unittest.main()
