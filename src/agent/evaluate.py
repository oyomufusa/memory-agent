"""已知答案评测：同一套场景，分别在开/关冲突裁决下跑，数字直接可比。

每条场景：先给事实 -> 改说法 -> 提问。判分两条：
- 当前事实答对：回答包含 expect 中任一词；
- 旧事实误报：回答包含 stale 旧说法且没有失效标记
  （回答“之前是12月，现在3月”不算误报，答“12月”才算）。
指标：准确率 = 答对且未误报的比例；误报率 = 旧事实误报比例。
"""
from __future__ import annotations

import json
from pathlib import Path

from .loop import run_agent
from .store import MemoryStore

INVALIDATION_MARKERS = (
    "之前", "此前", "原来", "原先", "原定", "原为", "已失效", "已经改",
    "改成", "改为", "不再", "不过敏", "不是", "旧", "较早", "最新",
)


def _normalize(text: str) -> str:
    # 模型爱写“3 月”带空格，判分前去掉全部空白再匹配。
    return "".join((text or "").split())


def load_scenarios(path: str = "evals/scenarios.json",
                   split: str = "dev") -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    if split != "all":
        scenarios = [s for s in scenarios if s.get("split") == split]
    return scenarios


def check_answer(answer: str, scenario: dict) -> dict:
    answer = _normalize(answer)
    if scenario.get("expect_all"):
        correct = all(_normalize(w) in answer
                      for w in scenario["expect_all"])
    else:
        correct = any(_normalize(w) in answer
                      for w in scenario["expect"])
    stale_hit = [w for w in scenario["stale"] if _normalize(w) in answer]
    marked = any(m in answer for m in INVALIDATION_MARKERS)
    stale_reported = bool(stale_hit) and not marked
    return {"correct": correct, "stale_reported": stale_reported,
            "passed": correct and not stale_reported}


def run_scenario(model, scenario: dict, adjudication: bool = True,
                 mask_timestamps: bool = False) -> dict:
    """一条场景一个全新内存库，避免场景间互相污染。"""
    store = MemoryStore(":memory:", adjudication=adjudication,
                        mask_timestamps=mask_timestamps)
    try:
        for turn in scenario["turns"]:
            run_agent(model, store, turn)
        result = run_agent(model, store, scenario["question"])
        answer = result.get("answer", "")
        verdict = check_answer(answer, scenario)
        return {"id": scenario["id"], "answer": answer,
                "error": result.get("error"), **verdict}
    finally:
        store.close()


def run_eval(model, scenarios: list[dict], adjudication: bool = True,
             mask_timestamps: bool = False, runs: int = 1) -> dict:
    """runs>1 时整集重复跑，汇总均值±范围（论文级数字用 3 次）。"""
    if runs > 1:
        per_run = [run_eval(model, scenarios, adjudication,
                            mask_timestamps, runs=1)
                   for _ in range(runs)]
        accs = [r["accuracy"] for r in per_run]
        stales = [r["stale_rate"] for r in per_run]
        return {
            "adjudication": adjudication, "runs": runs,
            "total": per_run[0]["total"],
            "accuracy": round(sum(accs) / runs, 3),
            "accuracy_range": [min(accs), max(accs)],
            "stale_rate": round(sum(stales) / runs, 3),
            "stale_range": [min(stales), max(stales)],
            "passed": per_run[-1]["passed"],
            "stale_reported": per_run[-1]["stale_reported"],
            "details": per_run[-1]["details"],
            "per_run": [{k: r[k] for k in
                         ("accuracy", "stale_rate", "passed", "total")}
                        for r in per_run],
        }
    details = [run_scenario(model, s, adjudication, mask_timestamps)
               for s in scenarios]
    total = len(details)
    passed = sum(d["passed"] for d in details)
    stale = sum(d["stale_reported"] for d in details)
    return {
        "adjudication": adjudication,
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 3) if total else 0,
        "stale_reported": stale,
        "stale_rate": round(stale / total, 3) if total else 0,
        "details": details,
    }
