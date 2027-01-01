"""手写 Agent 循环：模型决定调工具 -> 执行 -> 结果回喂 -> 直到给出回答。

每一步记入 trace，这是后面“记忆决策存档与回放”的种子。
"""
from __future__ import annotations

import json

from .store import MemoryStore
from .tools import TOOL_SCHEMAS, execute_tool

SYSTEM_PROMPT = (
    "你是一个知识管理智能体。用户告诉你值得长期记住的事实时，用 save_knowledge 保存；"
    "层级这样选：日期/计划/待办用 task，喜好习惯用 preference，知识条目用 knowledge。"
    "同一件事（如考试日期、计划、偏好）保存时带稳定的 key（如 exam.cet6.date），"
    "用户改说法时用同一个 key 再次保存，系统会自动让旧记忆失效。"
    "保存前先检索，已有记录的 key 必须原样复用，不要自创相近的 key。"
    "回答涉及用户历史信息的问题前，先用 search_knowledge 检索，只依据检索结果作答，"
    "查不到就明说查不到，不要编造。用户问某事改过没有时，用 memory_history 查版本历史。"
    "用户给出 GitHub 链接时，用 fetch_github 抓取存档后再总结。"
    "用户要求画图（树状图/时间线/流程图/思维导图/甘特图等）时，"
    "输出 mermaid 代码块（```mermaid ... ```），前端会渲染成图；"
    "时间线用 timeline，层级结构用 graph TD 或 mindmap，"
    "流程用 flowchart，排期用 gantt。节点文字简短，不要用特殊符号。"
    "用户要求总结已导入的文档时，把所有要查的关键词放进 "
    "search_knowledge 的 queries 参数一次批量检索（最多 20 个），"
    "不要逐个关键词反复调用；基于检索结果总结，不要凭空编。"
    "用户要找文献/论文/相关研究时，用 search_literature：把需求拆成"
    "1-5 个检索词一次批量查（英文检索词召回更好），按相关性、年份、"
    "被引量挑出值得看的，说明每篇为什么相关，并附知网/谷歌学术链接；"
    "用户要保存某篇时用 import_literature 导入文档库。"
)


def run_agent(model, store: MemoryStore, user_text: str, max_steps: int = 12,
              session_id: str | None = None, extract: bool = False, on_token=None,
              archive_id: int | None = None,
              history: list[dict] | None = None) -> dict:
    import uuid

    session_id = session_id or uuid.uuid4().hex[:12]
    store.archive_id = archive_id
    store.log_event("user_message", {"text": user_text}, session_id)
    system = SYSTEM_PROMPT
    # 文档知识点 key（doc.*）不注入，避免几百条刷爆提示词。
    known_keys = [k for k in store.active_keys()
                  if not k.startswith("doc.")][:50]
    if known_keys:
        # 把已有事实键清单给模型，同一件事照单复用，防 key 漂移。
        system += "当前已有的事实键：" + "、".join(known_keys) + "。"
    # 预检索：系统先本地检索相关记忆注入上下文，模型能直答就直答，
    # 省掉一轮「决定调检索工具」的模型调用（聊天慢的主因）。
    prefetched = []
    try:
        prefetched = store.search(user_text, limit=6)
    except Exception:  # noqa: BLE001 - 预检索失败不挡对话
        prefetched = []
    if prefetched:
        lines = "\n".join(
            f"[记忆#{m.id}]（{m.source}）{m.content[:500]}"
            for m in prefetched)
        system += (
            "\n系统已预检索到以下相关记忆，能直接回答就直接回答并标注"
            "引用标记，不要再调 search_knowledge 重复检索；资料不足、"
            "或需要执行保存/任务/抓取等操作时再调工具。\n" + lines)
    messages: list[dict] = [{"role": "system", "content": system}]
    # 同一存档的历史消息带上（最近 10 条、每条截断，控制首字延迟与费用）。
    for m in (history or [])[-10:]:
        if m["role"] in ("user", "assistant"):
            messages.append({"role": m["role"],
                             "content": m["content"][:1000]})
    messages.append({"role": "user", "content": user_text})
    trace: list[dict] = []
    usage_total = 0
    seen_searches: dict[str, dict] = {}

    for step in range(1, max_steps + 1):
        try:
            resp = (model.chat_stream(messages, TOOL_SCHEMAS, on_token)
                    if on_token and hasattr(model, 'chat_stream')
                    else model.chat(messages, TOOL_SCHEMAS))
        except Exception as e:
            # 模型接口故障（网络断开等）记入事件存档并友好返回，
            # 不让 traceback 甩到用户脸上；已执行的工具结果保留在 trace。
            store.log_event("error", {"error": str(e)}, session_id)
            done = [t["tool"] for t in trace
                    if isinstance(t.get("result"), dict)
                    and "error" not in t["result"]]
            answer = ""
            if done:
                answer = (f"操作已完成（执行了 {len(done)} 步："
                          f"{'、'.join(done)}），但模型最后生成回复时"
                          f"接口失败：{e}")
            return {"answer": answer, "trace": trace, "steps": step,
                    "session_id": session_id, "error": str(e),
                    "usage": usage_total}
        if resp.get("usage"):
            usage_total += resp["usage"].get("total_tokens") or 0
        calls = resp.get("tool_calls") or []
        if not calls:
            answer = resp.get("content") or ""
            store.log_event("assistant_answer", {"text": answer}, session_id)
            sources, seen = [], set()
            for m in prefetched:
                if m.id not in seen and f"[记忆#{m.id}]" in answer:
                    seen.add(m.id)
                    sources.append({"id": m.id, "key": m.key,
                                    "source": m.source,
                                    "preview": m.content[:60]})
            for entry in trace:
                result = entry.get("result")
                items = result.get("results") if isinstance(result, dict) else result
                if entry["tool"] == "search_knowledge" and isinstance(items, list):
                    for item in items:
                        if item.get("id") not in seen:
                            seen.add(item.get("id"))
                            sources.append({
                                "id": item.get("id"),
                                "key": item.get("key"),
                                "source": item.get("source"),
                                "preview": (item.get("content") or "")[:60]})
            result = {"answer": answer, "trace": trace, "steps": step,
                      "session_id": session_id, "sources": sources,
                      "usage": usage_total}
            if extract:
                result["extraction"] = _extract_after_turn(
                    model, store, user_text, answer, trace, session_id)
            return result

        messages.append(
            {
                "role": "assistant",
                "content": resp.get("content"),
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for c in calls
                ],
            }
        )
        for c in calls:
            store.log_event("tool_call",
                            {"tool": c["name"], "arguments": c["arguments"]},
                            session_id)
            query = None
            if c["name"] == "search_knowledge":
                query = (c["arguments"].get("query") or "").strip() or \
                    "|".join(c["arguments"].get("queries") or []) or None
            if query is not None and query in seen_searches:
                result = {**seen_searches[query],
                          "note": "该查询已检索过，结果同上。"
                                  "不要再重复检索，请基于已有结果直接回答。"}
            else:
                result = execute_tool(store, c["name"], c["arguments"])
                if query is not None and isinstance(result, dict):
                    seen_searches[query] = result
            store.log_event("tool_result",
                            {"tool": c["name"], "result": result}, session_id)
            trace.append(
                {"step": step, "tool": c["name"], "arguments": c["arguments"],
                 "result": result}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    # 步数用完不直接报错：禁用工具再调一次，逼模型基于已检索结果作答。
    messages.append({"role": "user", "content":
                     "已达到工具调用步数上限，不要再调用任何工具。"
                     "请立刻基于上面已检索到的结果直接给出完整回答；"
                     "资料不足的部分明说不足，不要编造。"})
    try:
        resp = model.chat(messages, [])
        answer = (resp.get("content") or "").strip()
    except Exception:  # noqa: BLE001 - 兜底失败才报错
        answer = ""
    if answer:
        store.log_event("assistant_answer", {"text": answer}, session_id)
        return {"answer": answer, "trace": trace, "steps": max_steps,
                "session_id": session_id, "sources": [],
                "usage": usage_total}
    store.log_event("error", {"error": f"超过最大步数 {max_steps}"}, session_id)
    return {"answer": "", "trace": trace, "steps": max_steps,
            "session_id": session_id,
            "error": f"超过最大步数 {max_steps}，已停止"}


def _extract_after_turn(model, store, user_text, answer, trace, session_id):
    """对话后提炼兜底：捞模型没主动保存的事实。失败不拖垮本轮回答。"""
    from .extract import apply_extraction, extract_memories

    already_saved = [
        t["arguments"].get("content", "")
        for t in trace if t["tool"] == "save_knowledge"
    ]
    try:
        items = extract_memories(
            model, f"用户：{user_text}\n智能体：{answer}",
            already_saved=[c for c in already_saved if c],
        )
        return apply_extraction(store, items, session_id=session_id)
    except Exception as e:
        store.log_event("error", {"error": f"提炼失败：{e}"}, session_id)
        return [{"action": "error", "error": str(e)}]
