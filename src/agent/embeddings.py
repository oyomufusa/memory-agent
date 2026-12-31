"""向量语义检索：OpenAI 兼容 /embeddings 接口（硅基流动 bge-m3 免费）。

配置（.env）：EMBED_API_KEY / EMBED_BASE_URL / EMBED_MODEL。
未配置时自动回退到 n-gram 混合检索，不影响其它功能。
向量以 float32 二进制存 SQLite，余弦相似度手写。
"""
from __future__ import annotations

import json
import math
import os
import struct
import urllib.request

from .model import _OPENER, ModelError

DEFAULT_BASE = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "BAAI/bge-m3"


def embed_config() -> tuple[str, str, str] | None:
    key = (os.environ.get("EMBED_API_KEY")
           or os.environ.get("PRESET_SILICONFLOW_KEY") or "")
    if not key:
        return None
    return (key, os.environ.get("EMBED_BASE_URL", DEFAULT_BASE).rstrip("/"),
            os.environ.get("EMBED_MODEL", DEFAULT_MODEL))


def embed_texts(texts: list[str]) -> list[list[float]] | None:
    cfg = embed_config()
    if not cfg or not texts:
        return None
    key, base, model = cfg
    body = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/embeddings", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method="POST")
    try:
        with _OPENER.open(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - 向量失败回退关键词检索
        raise ModelError(f"embedding 接口失败：{e}") from e
    rows = sorted(data["data"], key=lambda r: r["index"])
    return [r["embedding"] for r in rows]


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
