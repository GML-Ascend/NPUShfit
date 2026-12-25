# SPDX-License-Identifier: Apache-2.0
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import torch
from agent import ask
from engine import verify


class Test(unittest.TestCase):
    def test_agent(self):
        replies = iter(["eager-fp32", "invalid"])

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                assert self.path == "/v1/chat/completions"
                assert (
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
                        "model"
                    ]
                    == "mock"
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"choices": [{"message": {"content": next(replies)}}]}
                    ).encode()
                )

        with (
            HTTPServer(("127.0.0.1", 0), Handler) as s,
            patch.dict(
                os.environ,
                NPUSHIFT_BASE_URL=f"http://127.0.0.1:{s.server_port}/v1",
                NPUSHIFT_MODEL="mock",
                NPUSHIFT_API_KEY="test",
                NO_PROXY="127.0.0.1",
            ),
        ):
            threading.Thread(target=s.serve_forever, daemon=True).start()
            try:
                options = ["eager-fp32", "sdpa-bf16"]
                self.assertEqual(ask([], options, "test"), "eager-fp32")
                self.assertEqual(ask([], options, "test"), "invalid")
            finally:
                s.shutdown()

    def test_validation(self):
        ref = {"0.0": torch.eye(3), "0.1": torch.eye(3)}
        self.assertTrue(verify(ref, ref)["passed"])
        self.assertFalse(verify(ref, {**ref, "0.1": -torch.eye(3)})["passed"])
        for bad in [
            {},
            {"0.0": torch.eye(3)},
            {**ref, "0.1": torch.eye(2)},
            {**ref, "0.1": torch.eye(3) * float("nan")},
        ]:
            with self.assertRaises(ValueError):
                verify(ref, bad)
