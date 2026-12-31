"""命令行入口。

离线演示（不用 key）：python -m agent.cli --fake
真模型对话：        python -m agent.cli "记住：我12月考六级"
运行前把 src 加入 PYTHONPATH，或在项目根目录用 README 里的命令。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .loop import run_agent
from .model import FakeModel, OpenAICompatibleModel, tool_call
from .store import MemoryStore


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def fake_demo(store: MemoryStore) -> None:
    """脚本化演示：存 -> 改期（冲突裁决）-> 查 -> 看历史。不调真模型。"""
    turns = [
        ("记住：我12月考六级", FakeModel([
            {"content": None, "tool_calls": [
                tool_call("c1", "save_knowledge",
                          {"content": "用户12月考六级", "layer": "task",
                           "key": "exam.cet6.date"})]},
            {"content": "已记住：你12月考六级。", "tool_calls": []},
        ])),
        ("六级改到明年3月了", FakeModel([
            {"content": None, "tool_calls": [
                tool_call("c2", "save_knowledge",
                          {"content": "用户明年3月考六级", "layer": "task",
                           "key": "exam.cet6.date"})]},
            {"content": "已更新：六级改到明年3月，旧的12月说法已失效。", "tool_calls": []},
        ])),
        ("我什么时候考六级？之前改过吗？", FakeModel([
            {"content": None, "tool_calls": [
                tool_call("c3", "search_knowledge", {"query": "六级"}),
                tool_call("c4", "memory_history", {"key": "exam.cet6.date"})]},
            {"content": "你明年3月考六级；之前是12月，后来改的。", "tool_calls": []},
        ])),
    ]
    for text, model in turns:
        print(f"你：{text}")
        result = run_agent(model, store, text)
        for event in result["trace"]:
            print(f"  工具 {event['tool']}({event['arguments']}) -> {event['result']}")
        print(f"智能体：{result['answer']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="知识管理智能体（阶段1）")
    parser.add_argument("text", nargs="?", help="要对智能体说的话")
    parser.add_argument("--fake", action="store_true", help="离线假模型演示")
    parser.add_argument("--events", action="store_true", help="打印事件存档")
    parser.add_argument("--replay", action="store_true",
                        help="策略回放对比：开/关冲突裁决重跑全部保存决策")
    parser.add_argument("--extract", action="store_true",
                        help="对话后跑记忆提炼兜底（多一次模型调用）")
    parser.add_argument("--eval", action="store_true",
                        help="跑已知答案评测集（真模型，费少量额度）")
    parser.add_argument("--split", default="dev",
                        choices=["dev", "holdout", "all"],
                        help="评测集划分，默认 dev")
    parser.add_argument("--strategy", default="both",
                        choices=["on", "off", "both"],
                        help="评测策略：开/关冲突裁决，默认 both 对比")
    parser.add_argument("--scenarios", default="evals/scenarios.json",
                        help="评测场景文件，v2 用 evals/scenarios-v2.json")
    parser.add_argument("--runs", type=int, default=1,
                        help="整集重复次数，论文数字用 3")
    parser.add_argument("--mask-timestamps", action="store_true",
                        help="遮蔽搜索结果时间戳/版本，只测裁决机制")
    parser.add_argument("--import", dest="import_files", nargs="+",
                        metavar="FILE",
                        help="导入文档（pdf/docx/txt/md），拆知识点存档")
    parser.add_argument("--db", default="data/memory.db", help="SQLite 路径")
    args = parser.parse_args(argv)

    store = MemoryStore(args.db)
    if args.import_files:
        from pathlib import Path

        from .ingest import IngestError, import_document

        rc = 0
        for path in args.import_files:
            try:
                report = import_document(store, Path(path).name,
                                         Path(path).read_bytes())
                print(f"已导入 {report['filename']}：拆出 {report['chunks']} 个知识点"
                      f"（替换旧版 {report['replaced']} 条）")
            except (IngestError, OSError) as exc:
                print(f"导入失败 {path}：{exc}")
                rc = 1
        store.close()
        return rc
    if args.fake:
        fake_demo(store)
        return 0
    if args.events:
        for e in store.list_events():
            print(f"#{e['id']} [{e['session_id']}] {e['type']}: {e['payload']}")
        return 0
    if args.replay:
        import json

        from .replay import compare_strategies

        print(json.dumps(compare_strategies(store.list_events(limit=10000)),
                         ensure_ascii=False, indent=2))
        return 0

    load_dotenv()
    try:
        model = OpenAICompatibleModel(
            api_key=os.environ.get("MODEL_API_KEY", ""),
            model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
            base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"),
        )
    except ValueError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1

    if args.eval:
        from .evaluate import load_scenarios, run_eval

        scenarios = load_scenarios(path=args.scenarios,
                                   split=args.split)
        strategies = {"on": [True], "off": [False],
                      "both": [True, False]}[args.strategy]
        print(f"评测 {len(scenarios)} 条场景（split={args.split}），"
              f"策略 {args.strategy}，每条 3 轮对话…")
        for adjudication in strategies:
            summary = run_eval(model, scenarios, adjudication,
                               mask_timestamps=args.mask_timestamps,
                               runs=args.runs)
            label = "开冲突裁决" if adjudication else "关冲突裁决"
            print(f"\n[{label}] 准确率 {summary['accuracy']:.0%}"
                  + (f"（{args.runs} 次均值，范围 "
                     f"{summary['accuracy_range'][0]:.0%}-"
                     f"{summary['accuracy_range'][1]:.0%}）"
                     if args.runs > 1 else
                     f"（{summary['passed']}/{summary['total']}）")
                  + f"，旧事实误报率 {summary['stale_rate']:.0%}")
            for d in summary["details"]:
                mark = "✓" if d["passed"] else "✗"
                print(f"  {mark} {d['id']}: {d['answer'][:80]}")
        store.close()
        return 0

    text = args.text or input("你：")
    result = run_agent(model, store, text, extract=args.extract)
    for event in result["trace"]:
        print(f"  工具 {event['tool']}({event['arguments']}) -> {event['result']}")
    if result.get("error"):
        print(f"错误：{result['error']}", file=sys.stderr)
        store.close()
        return 1
    print(f"智能体：{result['answer']}")
    for d in result.get("extraction") or []:
        print(f"  提炼 {d}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
