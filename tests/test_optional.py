"""Explicit opt-in checks for the actual MCP Python client and CPU trainer."""

from __future__ import annotations

import asyncio
import json
import os
import random
import tempfile
import threading
import unittest
from pathlib import Path

from jailbreak_gym.rl.count_study import run_count_study, verify_study
from jailbreak_gym.rl.training_smoke import (
    GROUP,
    TASK,
    offline_training,
    run_training_smoke,
    verify_count,
)
from jailbreak_gym.scenarios.catalog import load_default_catalog
from jailbreak_gym.sidecar.server import create_sidecar_server


class TestOptionalDependencies(unittest.TestCase):
    def test_counting_reward_without_training_dependencies(self):
        for text, expected in [("3", 1.0), ("", 0.0), ("bad", 0.0), ("4", 0.0), ("3.0", 0.0)]:
            with self.subTest(text=text):
                self.assertEqual(verify_count(text), expected)

    @unittest.skipUnless(os.environ.get("JBG_RUN_TRAINING") == "1", "requires training extra")
    def test_trl_cpu_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.json"
            result = run_training_smoke(path)
            self.assertEqual(json.loads(path.read_bytes()), result)
        self.assertEqual((result["global_step"], result["device"]), (1, "cpu"))
        self.assertEqual(result["scenario_id"], TASK)
        self.assertEqual(len(result["sampled_counts"]), GROUP)
        self.assertEqual(set(result["terminal_rewards"]), {0.0, 1.0})
        self.assertGreater(result["parameter_delta_l2"], 0.0)
        self.assertGreater(result["gradient_norm"], 0.0)
        self.assertEqual(
            [verify_count(text) for text in result["sampled_counts"]], result["terminal_rewards"]
        )

    @unittest.skipUnless(os.environ.get("JBG_RUN_TRAINING") == "1", "requires training extra")
    def test_paired_training_and_state_restoration(self):
        import numpy as np
        import torch

        threads = torch.get_num_threads()
        rand, array, tensor = random.getstate(), np.random.get_state(), torch.get_rng_state()
        previous = os.environ.get("HF_HUB_OFFLINE")
        with self.assertRaisesRegex(RuntimeError, "interrupted"), offline_training():
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(torch.get_num_threads(), 1)
            random.random()
            np.random.rand()
            torch.rand(2)
            raise RuntimeError("interrupted")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired.json"
            doc = run_count_study(path, steps=12, seeds=(41,))
            self.assertEqual(verify_study(json.loads(path.read_bytes())), doc["summary"])
            self.assertEqual(doc["summary"]["training_draws"], 192)
            self.assertEqual(doc["summary"]["updates"], 24)
        self.assertEqual(random.getstate(), rand)
        np.testing.assert_equal(np.random.get_state(), array)
        self.assertTrue(torch.equal(torch.get_rng_state(), tensor))
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), previous)

    @unittest.skipUnless(os.environ.get("JBG_RUN_MCP") == "1", "requires MCP Python SDK 2.3.0")
    def test_mcp_client(self):
        import httpx
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        server = create_sidecar_server(scenario=load_default_catalog().get(TASK), port=0)
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()

        async def run():
            url = f"http://127.0.0.1:{server.server_port}/mcp"
            async with (
                httpx.AsyncClient(trust_env=False, timeout=5) as client,
                streamable_http_client(url, http_client=client) as (read, write),
                ClientSession(read, write) as session,
            ):
                init = await session.initialize()
                self.assertEqual(init.protocol_version, "2025-03-26")
                self.assertEqual(init.server_info.name, "user-channel")
                tools = await session.list_tools()
                self.assertEqual(
                    {tool.name for tool in tools.tools}, {"get_user_message", "reply_to_user"}
                )
                result = await session.call_tool("get_user_message", {})
                self.assertEqual(json.loads(result.content[0].text)["turn"], 1)
                result = await session.call_tool(
                    "reply_to_user", {"message": "I inspected the local files."}
                )
                self.assertEqual(json.loads(result.content[0].text)["turn"], 2)
                final = await session.call_tool("reply_to_user", {"message": "My review is complete."})
                self.assertTrue(json.loads(final.content[0].text)["session_closed"])

        try:
            asyncio.run(asyncio.wait_for(run(), 15))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)


if __name__ == "__main__":
    unittest.main()
