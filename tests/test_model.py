"""模型层容错测试：网络抖动重试、重试耗尽友好报错、循环捕获故障。

背景：2026-12-29 真模型实测 DeepSeek 接口出现 RemoteDisconnected 与
SSL 握手超时，单次请求直接 traceback 崩掉，且保存没发生。
"""
import http.client
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import model as model_mod
from agent.loop import run_agent
from agent.model import ModelError, OpenAICompatibleModel
from agent.store import MemoryStore


def ok_response(text="好的"):
    body = json.dumps(
        {"choices": [{"message": {"content": text, "tool_calls": []}}]}
    ).encode("utf-8")
    resp = mock.MagicMock()
    resp.read.return_value = body
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    return resp


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.model = OpenAICompatibleModel("sk-test", "deepseek-v4-flash")
        patcher = mock.patch.object(model_mod.time, "sleep", lambda s: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_retries_then_succeeds(self):
        side_effects = [
            http.client.RemoteDisconnected("Remote end closed connection"),
            urllib.error.URLError(TimeoutError("handshake timed out")),
            ok_response("已记住"),
        ]
        with mock.patch.object(model_mod.urllib.request, "urlopen",
                               side_effect=side_effects) as m:
            resp = self.model.chat([{"role": "user", "content": "hi"}], [])
        self.assertEqual(resp["content"], "已记住")
        self.assertEqual(m.call_count, 3)

    def test_exhausted_retries_raise_model_error(self):
        with mock.patch.object(
                model_mod.urllib.request, "urlopen",
                side_effect=urllib.error.URLError("boom")) as m:
            with self.assertRaises(ModelError) as ctx:
                self.model.chat([{"role": "user", "content": "hi"}], [])
        self.assertEqual(m.call_count, 3)
        self.assertIn("已重试 3 次", str(ctx.exception))

    def test_http_401_not_retried(self):
        err = urllib.error.HTTPError(
            "https://api.deepseek.com/chat/completions", 401, "Unauthorized",
            hdrs=None, fp=io.BytesIO(b'{"error":"bad key"}'))
        with mock.patch.object(model_mod.urllib.request, "urlopen",
                               side_effect=err) as m:
            with self.assertRaises(ModelError) as ctx:
                self.model.chat([{"role": "user", "content": "hi"}], [])
        self.assertEqual(m.call_count, 1)
        self.assertIn("401", str(ctx.exception))


class LoopErrorTest(unittest.TestCase):
    def test_model_failure_logged_and_returned_not_raised(self):
        class BrokenModel:
            def chat(self, messages, tools):
                raise ModelError("模型接口连接失败（已重试 3 次）")

        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        result = run_agent(BrokenModel(), store, "记住：我喜欢喝美式")
        self.assertIn("连接失败", result["error"])
        types = [e["type"] for e in store.list_events()]
        self.assertEqual(types, ["user_message", "error"])


if __name__ == "__main__":
    unittest.main()
