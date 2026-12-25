# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from unittest.mock import patch

import agent_config as cfg


class ConfigTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for m in [
            patch.dict(os.environ, {"XDG_CONFIG_HOME": temp.name}, clear=True),
            patch.object(cfg, "_session", None),
        ]:
            m.start()
            self.addCleanup(m.stop)

    def setup_profile(self, choice):
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "https://example.invalid/v1/chat/completions",
                    "1",
                    "mock",
                    choice,
                ],
            ),
            patch.object(cfg, "secret", return_value="test-token"),
        ):
            cfg.setup()

    def test_session(self):
        self.setup_profile("1")
        self.assertFalse(cfg.path().exists())
        self.assertEqual(
            cfg.configuration(), ("https://example.invalid/v1", "mock", "test-token")
        )

    def test_save_without_key(self):
        self.setup_profile("2")
        self.assertNotIn("test-token", cfg.path().read_text())
        cfg._session = None
        self.assertEqual(cfg.profile()["key"], "")

    def test_saved_and_clear(self):
        self.setup_profile("3")
        cfg._session = None
        self.assertEqual(cfg.path().stat().st_mode & 0o777, 0o600)
        self.assertEqual(cfg.configuration()[2], "test-token")
        with patch.dict(os.environ, NPUSHIFT_BASE_URL="https://another.invalid"):
            self.assertFalse(cfg.profile()["key"])
        with patch("builtins.input", return_value="yes"):
            cfg.clear()
        self.assertFalse(cfg.path().exists())

    def test_reject_credentials_in_url(self):
        for bad in [
            "https://user:token@host",
            "http://localhost:88@host",
            "http://remote.invalid",
            "https://host?key=a",
        ]:
            with self.assertRaises(ValueError):
                cfg.endpoint(bad)
