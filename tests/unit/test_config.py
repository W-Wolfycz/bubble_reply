from __future__ import annotations

import unittest

from bubble_reply.config import load_runtime_config


class ConfigTests(unittest.TestCase):
    def test_logging_keys_are_flat_and_live_at_the_top_level(self) -> None:
        """日志开关按约定平铺在顶层；键读不到只会让日志静默失效（排查时才发现没有线索）。"""
        self.assertFalse(load_runtime_config({}).logging.log_with_bot_id)
        self.assertFalse(load_runtime_config({}).logging.log_original_text)
        warnings: list[str] = []
        config = load_runtime_config(
            {"log_with_bot_id": True, "log_original_text": True}, warnings.append
        )
        self.assertTrue(config.logging.log_with_bot_id)
        self.assertTrue(config.logging.log_original_text)
        self.assertEqual(warnings, [])

if __name__ == "__main__":
    unittest.main()
