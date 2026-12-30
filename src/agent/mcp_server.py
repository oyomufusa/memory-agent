"""MCP Server（手写 JSON-RPC over stdio，零依赖）。

把记忆库暴露给 Claude Code / Codex 等 MCP 客户端：
search_memory / save_memory / list_tasks / add_task。

客户端配置示例（Claude Code .mcp.json）：
{"mcpServers": {"memory-agent": {
  "command": "python", "args": ["-m", "agent.mcp_server"],
  "env": {"PYTHONPATH": "src"}}}}
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

from .store import MemoryStore

TOOLS = [
    {"name": "search_memory", "description": "混合检索有效记忆",
     "inputSchema": {"type": "object",
                     "properties": {"query": {"type": "string"}},
                     "required": ["query"]}},
    {"name": "save_memory", "description": "保存一条事实（同 key 自动裁决新旧）",
     "inputSchema": {"type": "object", "properties": {
         "content": {"type": "string"},
         "key": {"type": "string"},
         "layer": {"type": "string",
                   "enum": ["knowledge", "task", "preference", "session"]}},
         "required": ["content"]}},
    {"name": "memory_history", "description": "查某事实键的版本历史",
     "inputSchema": {"type": "object",
                     "properties": {"key": {"type": "string"}},
                     "required": ["key"]}},
    {"name": "list_tasks", "description": "列出待办事务",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "add_task", "description": "添加待办事务",
     "inputSchema": {"type": "object", "properties": {
         "title": {"type": "string"}, "due": {"type": "string"}},
         "required": ["title"]}},
]


def call_tool(store: MemoryStore, name: str, args: dict):
    if name == "search_memory":
        return [asdict(m) for m in store.search(args["query"])]
    if name == "save_memory":
        d = store.save_fact(args["content"],
                            layer=args.get("layer", "knowledge"),
                            source="mcp", key=args.get("key"))
        return {"action": d["action"], "id": d["item"].id,
                "key": d["item"].key, "version": d["item"].version}
    if name == "memory_history":
        return [asdict(m) for m in store.history(args["key"])]
    if name == "list_tasks":
        return store.list_tasks()
    if name == "add_task":
        return store.add_task(args["title"], args.get("due"))
    raise ValueError(f"未知工具 {name}")


def handle(store: MemoryStore, req: dict) -> dict | None:
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "memory-agent", "version": "1.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = req.get("params") or {}
        try:
            out = call_tool(store, params.get("name", ""),
                            params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(
                out, ensure_ascii=False, default=str)}]}
        except Exception as e:
            result = {"content": [{"type": "text", "text": f"错误：{e}"}],
                      "isError": True}
    elif method and method.startswith("notifications/"):
        return None
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"未知方法 {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def main() -> None:
    db = os.environ.get("MEMORY_DB", "data/memory.db")
    os.makedirs(os.path.dirname(db) or ".", exist_ok=True)
    store = MemoryStore(db)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = handle(store, json.loads(line))
        if resp is not None:
            print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
