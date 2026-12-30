"""策略回放：把存档的记忆决策在新库里重跑一遍，对比不同策略的最终状态。

这是求职叙事里的差异化演示：同一段历史，开冲突裁决 vs 关冲突裁决，
最终“当前有效事实”有什么不同，一屏看清；评测阶段在此基础上批量跑。
"""
from __future__ import annotations

from .store import MemoryStore


def collect_saves(events: list[dict]) -> list[dict]:
    """从事件流里抽出所有保存决策（工具调用 + 提炼写入），保持原顺序。"""
    saves = []
    for e in events:
        p = e["payload"]
        if e["type"] == "tool_call" and p.get("tool") == "save_knowledge":
            args = p.get("arguments") or {}
            if args.get("content"):
                saves.append({"content": args["content"],
                              "layer": args.get("layer", "knowledge"),
                              "key": args.get("key")})
        elif e["type"] == "memory_decision" and p.get("content"):
            saves.append({"content": p["content"],
                          "layer": p.get("layer", "knowledge"),
                          "key": p.get("key")})
    return saves


def replay(saves: list[dict], adjudication: bool = True) -> dict:
    """在内存库重跑保存决策，返回最终状态摘要。

    adjudication=False 模拟“没有冲突裁决”的策略：保存时丢掉 key，
    新旧说法会同时处于 active，查询时互相打架。
    """
    store = MemoryStore(":memory:")
    decisions = []
    for s in saves:
        d = store.save_fact(
            content=s["content"],
            layer=s.get("layer", "knowledge"),
            source="replay",
            key=s.get("key") if adjudication else None,
        )
        decisions.append(d["action"])
    active = store.active_facts()
    summary = {
        "adjudication": adjudication,
        "decisions": decisions,
        "active_count": len(active),
        "active": [{"key": i.key, "content": i.content, "version": i.version}
                   for i in active],
    }
    store.close()
    return summary


def compare_strategies(events: list[dict]) -> dict:
    saves = collect_saves(events)
    return {
        "saves": len(saves),
        "with_adjudication": replay(saves, adjudication=True),
        "without_adjudication": replay(saves, adjudication=False),
    }
