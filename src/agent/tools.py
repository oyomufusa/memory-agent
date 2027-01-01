"""工具定义与执行：模型只能通过工具碰记忆，执行结果（含错误）回喂给模型。"""
from __future__ import annotations

from .store import LAYERS, MemoryStore

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "save_knowledge",
            "description": "把一条值得长期记住的知识/事实保存到记忆库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "要保存的内容，一句话说清"},
                    "layer": {
                        "type": "string",
                        "enum": list(LAYERS),
                        "description": "记忆层级，默认 knowledge",
                    },
                    "key": {
                        "type": "string",
                        "description": "事实键，如 exam.cet6.date。同一件事改说法时必须带同一个 "
                                   "key，系统据此让旧记忆失效",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "按关键词检索已保存的记忆，回答涉及用户历史信息的问题前先查。"
                           "需要查多个主题/多篇文献时，把所有关键词放进 queries "
                           "一次批量检索，不要逐个调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "单个检索关键词"},
                    "queries": {"type": "array", "items": {"type": "string"},
                                "description": "批量检索关键词列表（最多 20 个），"
                                               "与 query 二选一"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_history",
            "description": "查看某事实键的全部版本历史（含已失效旧说法），"
                           "用户问之前是什么/改过吗时用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "事实键，如 exam.cet6.date"},
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "添加一条待办事务。用户说帮我记个事/提醒我时用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "待办内容"},
                    "due": {"type": "string",
                            "description": "截止时间 YYYY-MM-DD HH:MM，有具体时刻必须带上，"
                                           "到点会提醒用户，可选"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_tasks",
            "description": "一次批量添加多条待办。提取多个待办/时间节点时"
                           "必须用这个，不要一条条调 add_task。",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "due": {"type": "string",
                                    "description": "YYYY-MM-DD HH:MM，可选"},
                        },
                        "required": ["title"],
                    }},
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "列出待办事务。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_task",
            "description": "修改已有待办的标题或截止日期（先 list_tasks 拿 id）。"
                           "用户改时间/改计划时同步更新待办，不要只改记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "title": {"type": "string", "description": "新标题，可选"},
                    "due": {"type": "string",
                            "description": "新截止时间 YYYY-MM-DD HH:MM，可选"},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_task",
            "description": "删除一条待办（先 list_tasks 拿 id）。",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_literature",
            "description": "按用户需求联网找文献（Crossref + Semantic "
                           "Scholar 双源）。用户要找论文/文献/相关研究、"
                           "写综述、补参考文献时用：先把需求拆成 1-5 个"
                           "检索词（中英文都可，英文召回更好）放进 "
                           "queries 一次批量查。返回标题/作者/年份/被引/"
                           "摘要/DOI/链接，以及知网、谷歌学术的官方"
                           "搜索链接。只依据返回结果介绍文献，不要编造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {"type": "array",
                                "items": {"type": "string"},
                                "description": "1-5 个检索词"},
                    "limit": {"type": "integer",
                              "description": "每个检索词返回条数，默认 6"},
                },
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_literature",
            "description": "把 search_literature 找到的一篇文献导入"
                           "文档库（元数据+摘要拆知识点存档）。用户说"
                           "保存/导入某篇，或要求把找到的文献存下来时用，"
                           "字段照抄检索结果，不要改写。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "authors": {"type": "string"},
                    "year": {"type": "integer"},
                    "venue": {"type": "string"},
                    "doi": {"type": "string"},
                    "abstract": {"type": "string"},
                    "url": {"type": "string"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_github",
            "description": "抓取 GitHub 仓库或文件链接，拆成知识点存档，"
                           "并返回内容节选供总结。用户给出 github.com 链接时用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string",
                            "description": "GitHub 仓库或文件链接"},
                },
                "required": ["url"],
            },
        },
    },
]


def execute_tool(store: MemoryStore, name: str, args: dict) -> dict:
    """执行工具。出错不抛异常，返回 {"error": ...} 让模型自己修正。"""
    try:
        if name == "save_knowledge":
            decision = store.save_fact(
                content=args.get("content", ""),
                layer=args.get("layer", "knowledge"),
                source="agent",
                key=args.get("key"),
            )
            item = decision["item"]
            return {"saved_id": item.id, "layer": item.layer, "content": item.content,
                    "key": item.key, "version": item.version,
                    "action": decision["action"],
                    "superseded_id": decision["superseded_id"],
                    "canonicalized_from": decision.get("canonicalized_from")}
        if name == "search_knowledge":
            queries = [q for q in (args.get("queries") or [])
                       if isinstance(q, str) and q.strip()][:20]
            if queries:
                seen_ids, items = set(), []
                for q in queries:
                    for i in store.search(q, limit=6):
                        if i.id not in seen_ids:
                            seen_ids.add(i.id)
                            items.append(i)
            else:
                items = store.search(args.get("query", ""), limit=6)
            # 结果带 key/version：模型改说法时直接复用原 key，
            # 不用猜（实测猜错过 preference.coffee，白查一轮）。
            mask = getattr(store, "mask_timestamps", False)
            return {
                "results": [
                    {"id": i.id, "layer": i.layer,
                     "content": i.content[:600],
                     "key": i.key,
                     **({} if mask else
                        {"version": i.version,
                         "created_at": i.created_at})}
                    for i in items
                ]
            }
        if name == "memory_history":
            items = store.history(args.get("key", ""))
            return {
                "history": [
                    {"id": i.id, "version": i.version, "content": i.content,
                     "status": i.status, "valid_from": i.valid_from,
                     "valid_to": i.valid_to, "superseded_by": i.superseded_by}
                    for i in items
                ]
            }
        if name == "add_task":
            return store.add_task(args["title"], args.get("due"))
        if name == "add_tasks":
            return {"added": [store.add_task(t["title"], t.get("due"))
                              for t in args["tasks"]]}
        if name == "list_tasks":
            return {"tasks": store.list_tasks()}
        if name == "update_task":
            task = store.update_task(int(args["task_id"]),
                                     args.get("title"), args.get("due"))
            return task or {"error": "待办不存在"}
        if name == "delete_task":
            return {"deleted": store.delete_task(int(args["task_id"]))}
        if name == "search_literature":
            from .literature import search_literature

            queries = [q for q in (args.get("queries") or [])
                       if isinstance(q, str) and q.strip()][:5]
            if not queries and args.get("query"):
                queries = [args["query"]]
            limit = min(int(args.get("limit") or 6), 12)
            seen, results, links = set(), [], {}
            for q in queries:
                found = search_literature(q, limit)
                links[q] = found["links"]
                for r in found["results"]:
                    key = r["doi"].lower() or r["title"].lower()
                    if key not in seen:
                        seen.add(key)
                        results.append({**r,
                                        "abstract": r["abstract"][:500]})
            return {"results": results[:20], "official_links": links,
                    "note": "知网/谷歌学术无公开接口，official_links "
                            "是预填关键词的官方搜索链接，可给用户点开"
                            "用学校账号看全文。"}
        if name == "import_literature":
            import re as _re

            from .ingest import import_document

            title = (args.get("title") or "").strip()
            if not title:
                return {"error": "缺少 title"}
            text = (f"# {title}\n\n作者：{args.get('authors', '')}\n"
                    f"年份：{args.get('year') or ''}\n"
                    f"来源：{args.get('venue', '')}\n"
                    f"DOI：{args.get('doi', '')}\n"
                    f"链接：{args.get('url', '')}\n\n## 摘要\n"
                    f"{args.get('abstract') or '（无摘要，点链接看原文）'}")
            name_ = _re.sub(r'[\\/:*?"<>|]', "_", title)[:60] + ".md"
            report = import_document(store, name_,
                                     text.encode("utf-8"),
                                     archive_id=store.archive_id)
            return {"imported": name_, "chunks": report["chunks"]}
        if name == "fetch_github":
            from .github_import import import_github

            report = import_github(store, args.get("url", ""),
                                   archive_id=store.archive_id)
            return {"imported": report["filename"],
                    "chunks": report["chunks"],
                    "titles": report["titles"],
                    "excerpt": report["excerpt"]}
        return {"error": f"未知工具 {name!r}"}
    except Exception as e:  # 工具错误回喂模型，不拖垮整轮
        return {"error": str(e)}
