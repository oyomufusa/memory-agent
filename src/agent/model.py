"""模型层：统一接口 chat(messages, tools) -> {content, tool_calls}。

- FakeModel：脚本化假模型，测试与离线演示用，不花钱、结果确定。
- OpenAICompatibleModel：用标准库 urllib 调 OpenAI 兼容接口（DeepSeek 等），
  不引入 SDK，换厂商只改 .env。网络抖动自动重试（远端断开、SSL 握手超时、
  429/5xx），重试耗尽抛 ModelError，调用方友好报错而不是甩 traceback。
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request


class ModelError(RuntimeError):
    """模型接口调用失败（网络/HTTP），消息可直接给用户看。"""


class FakeModel:
    """按脚本逐轮返回预设响应。脚本耗尽后返回一句兜底回答。"""

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        self.calls.append(messages)
        if self.script:
            return self.script.pop(0)
        return {"content": "（假模型脚本已用完）", "tool_calls": []}


def tool_call(call_id: str, name: str, arguments: dict) -> dict:
    """构造一个规范化工具调用，FakeModel 脚本用。"""
    return {"id": call_id, "name": name, "arguments": arguments}


# 可重试的瞬时故障：连接被远端关闭、SSL 握手超时、DNS/连接失败等。
# 真模型实测（2026-12-29）DeepSeek 接口出现过 RemoteDisconnected 与
# SSL handshake timeout，单次请求直接崩，必须重试。
_RETRYABLE = (
    urllib.error.URLError,
    http.client.RemoteDisconnected,
    ConnectionError,
    TimeoutError,
    OSError,
)


class OpenAICompatibleModel:
    def __init__(self, api_key: str, model: str,
                 base_url: str = "https://api.deepseek.com",
                 timeout: float = 60, max_attempts: int = 3):
        if not api_key:
            raise ValueError("缺少 API key：复制 .env.example 为 .env 并填入")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_attempts = max(1, max_attempts)

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body = json.dumps(
            {"model": self.model, "messages": messages, "tools": tools}
        ).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                # 429 限流 / 5xx 服务端故障可重试；4xx（key 错、参数错）重试没用。
                detail = e.read().decode("utf-8", "replace")[:300] if e.fp else ""
                if e.code != 429 and e.code < 500:
                    raise ModelError(
                        f"模型接口返回 HTTP {e.code}：{detail or e.reason}"
                    ) from e
                last_err = e
            except _RETRYABLE as e:
                last_err = e
            if attempt < self.max_attempts:
                time.sleep(2 ** (attempt - 1))  # 1s、2s 退避
        else:
            raise ModelError(
                f"模型接口连接失败（已重试 {self.max_attempts} 次）：{last_err}。"
                "多半是网络抖动，稍后再试一次即可；已存的记忆不受影响。"
            ) from last_err
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
            calls.append(
                {"id": tc["id"], "name": tc["function"]["name"], "arguments": args}
            )
        return {"content": msg.get("content"), "tool_calls": calls}
