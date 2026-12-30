"""记忆提炼：对话结束后，让模型判断哪些信息值得长期记、记到哪层、事实键是什么。

提炼是工具保存的兜底：模型对话中没主动 save_knowledge 的事实，
提炼阶段再捞一遍。已通过工具保存的内容会明确告诉提炼模型不要重复，
避免同一事实两种措辞互相覆盖、版本号空转。
提炼结果逐条走 store.save_fact 做冲突裁决，决策记入事件存档，
是策略回放与评测复现的输入。
"""
from __future__ import annotations

import json

from .store import LAYERS, MemoryStore

EXTRACT_PROMPT = (
    "从下面对话中提炼值得长期记住的事实。只输出 JSON 数组，每项形如 "
    '{"key": "exam.cet6.date", "content": "用户明年3月考六级", "layer": "task"}。'
    f"layer 只能是 {list(LAYERS)} 之一；同一件事用稳定的 key；"
    "没有值得记的就输出 []。不要输出 JSON 以外的任何文字。"
)


def extract_memories(model, conversation: str,
                     already_saved: list[str] | None = None) -> list[dict]:
    prompt = EXTRACT_PROMPT
    if already_saved:
        prompt += ("以下事实本轮已经保存，不要重复提炼："
                   + "；".join(already_saved) + "。")
    resp = model.chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": conversation},
        ],
        tools=[],
    )
    text = (resp.get("content") or "").strip()
    # 容忍模型把 JSON 包在代码块里
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    return [i for i in items if isinstance(i, dict) and i.get("content")]


def apply_extraction(store: MemoryStore, items: list[dict],
                     session_id: str | None = None) -> list[dict]:
    """把提炼结果写入记忆库，返回每条的裁决决策并记入事件存档。"""
    decisions = []
    for item in items:
        try:
            d = store.save_fact(
                content=item["content"],
                layer=item.get("layer", "knowledge"),
                source="extraction",
                key=item.get("key"),
            )
            decision = {"key": item.get("key"), "content": item["content"],
                        "layer": item.get("layer", "knowledge"),
                        "action": d["action"],
                        "superseded_id": d["superseded_id"]}
            store.log_event("memory_decision", decision, session_id)
            decisions.append(decision)
        except ValueError as e:
            decisions.append(
                {"key": item.get("key"), "content": item.get("content"),
                 "action": "rejected", "error": str(e)}
            )
    return decisions
