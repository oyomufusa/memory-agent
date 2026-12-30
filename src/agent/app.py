"""FastAPI 服务层：单页前端 + 对话/记忆/事件/回放接口。

启动（项目根目录）：uvicorn agent.app:app --app-dir src --port 8000
浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .cli import load_dotenv
from .ingest import IngestError, import_document
from .keywords import extract_keywords
from .loop import run_agent
from .model import OpenAICompatibleModel
from .replay import compare_strategies
from .store import MemoryStore

load_dotenv()
app = FastAPI(title="多粒度记忆增强的知识管理智能体")
STATIC = Path(__file__).parent / "static"


def mem_dict(item) -> dict:
    """卡片序列化：全文 + 短预览 + 关键词，界面只显示一小块。"""
    d = asdict(item)
    d["preview"] = item.content[:90]
    d["keywords"] = extract_keywords(item.content)
    return d


def get_store() -> MemoryStore:
    # 每请求新建连接，避免 sqlite 跨线程问题，也能看到最新数据。
    return MemoryStore(os.environ.get("MEMORY_DB", "data/memory.db"))


class ChatRequest(BaseModel):
    text: str
    extract: bool = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    api_key = os.environ.get("MODEL_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "未配置 MODEL_API_KEY（见 .env.example）")
    model = OpenAICompatibleModel(
        api_key=api_key,
        model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
        base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"),
    )
    store = get_store()
    try:
        return run_agent(model, store, req.text, extract=req.extract)
    finally:
        store.close()


@app.get("/api/memories")
def memories(q: str | None = None) -> dict:
    store = get_store()
    try:
        items = store.search(q) if q else store.list_recent(limit=200)
        return {"memories": [mem_dict(i) for i in items]}
    finally:
        store.close()


@app.get("/api/history")
def history(key: str) -> dict:
    store = get_store()
    try:
        return {"history": [asdict(i) for i in store.history(key)]}
    finally:
        store.close()


@app.get("/api/events")
def events(limit: int = 200) -> dict:
    store = get_store()
    try:
        return {"events": store.list_events(limit=limit)}
    finally:
        store.close()


@app.post("/api/import")
async def import_file(request: Request, filename: str = "未命名",
                      archive_id: int | None = None) -> dict:
    # 原始字节上传（不用 multipart，免 python-multipart 依赖）。
    data = await request.body()
    store = get_store()
    try:
        report = import_document(store, filename, data, archive_id=archive_id)
        if archive_id:
            store.add_message(
                archive_id, "assistant",
                f"已导入《{filename}》，拆出 {report['chunks']} 个知识点存档"
                + (f"，旧版 {report['replaced']} 条已失效"
                   if report["replaced"] else "") + "。")
            archive = store.get_archive(archive_id)
            if archive and archive["title"] == "未命名存档":
                store.update_archive(archive_id, title=filename)
        return report
    except IngestError as exc:
        raise HTTPException(400, str(exc))
    finally:
        store.close()


@app.get("/api/documents")
def documents() -> dict:
    store = get_store()
    try:
        docs = store.list_documents()
        for d in docs:
            chunks = [c for c in store.document_chunks(d["filename"])
                      if c.status == "active"]
            d["keywords"] = extract_keywords(
                " ".join(c.content for c in chunks)[:6000])
            d["summary"] = (d.get("summary") or "")[:90]
        return {"documents": docs}
    finally:
        store.close()


@app.get("/api/replay")
def replay() -> dict:
    store = get_store()
    try:
        return compare_strategies(store.list_events(limit=10000))
    finally:
        store.close()


# ---- 存档（一个对话 = 一个资料存档） ----
class ArchiveRequest(BaseModel):
    title: str = "未命名存档"


@app.get("/api/archives")
def archives() -> dict:
    store = get_store()
    try:
        return {"archives": store.list_archives()}
    finally:
        store.close()


@app.post("/api/archives")
def create_archive(req: ArchiveRequest) -> dict:
    store = get_store()
    try:
        return store.create_archive(req.title.strip() or "未命名存档")
    finally:
        store.close()


@app.get("/api/archives/{archive_id}")
def archive_detail(archive_id: int) -> dict:
    store = get_store()
    try:
        archive = store.get_archive(archive_id)
        if not archive:
            raise HTTPException(404, "存档不存在")
        return {"archive": archive, "messages": store.list_messages(archive_id)}
    finally:
        store.close()


@app.post("/api/archives/{archive_id}/messages")
def archive_message(archive_id: int, req: ChatRequest) -> dict:
    api_key = os.environ.get("MODEL_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "未配置 MODEL_API_KEY（见 .env.example）")
    model = OpenAICompatibleModel(
        api_key=api_key,
        model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
        base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"),
    )
    store = get_store()
    try:
        archive = store.get_archive(archive_id)
        if not archive:
            raise HTTPException(404, "存档不存在")
        history = store.list_messages(archive_id)
        store.add_message(archive_id, "user", req.text)
        result = run_agent(model, store, req.text, extract=req.extract,
                           archive_id=archive_id, history=history,
                           session_id=f"archive-{archive_id}")
        answer = (result.get("error") or result["answer"]
                  or "（模型没有给出文字回答，请再发一次）")
        store.add_message(archive_id, "assistant", answer)
        # 总结卡片自动更新：标题取首句，摘要取最近一问一答（规则版，零成本）。
        title = archive["title"]
        if title == "未命名存档":
            title = req.text.strip()[:24] or title
        summary = f"{req.text.strip()[:40]} → {answer.strip()[:60]}"
        store.update_archive(archive_id, title=title, summary=summary)
        result["archive"] = store.get_archive(archive_id)
        return result
    finally:
        store.close()


@app.get("/api/documents/{filename}")
def document_detail(filename: str) -> dict:
    store = get_store()
    try:
        chunks = store.document_chunks(filename)
        if not chunks:
            raise HTTPException(404, "文档不存在")
        return {"filename": filename,
                "chunks": [asdict(c) for c in chunks]}
    finally:
        store.close()


@app.get("/api/overview")
def overview() -> dict:
    store = get_store()
    try:
        docs = store.list_documents()
        active = store.active_facts()
        facts = [m for m in active
                 if not (m.key or "").startswith("doc.")]
        return {
            "documents": docs[:5],
            "document_count": len(docs),
            "memory_count": len(active),
            "archive_count": len(store.list_archives()),
            "flashcards": store.flashcard_stats(),
            "preferences": [mem_dict(m) for m in active
                            if m.layer == "preference"][:5],
            "tasks": store.list_tasks()[:10],
            "task_memories": [mem_dict(m) for m in facts
                              if m.layer == "task"][:10],
            "recent_memories": [mem_dict(m) for m in facts[-5:]][::-1],
        }
    finally:
        store.close()


class UrlRequest(BaseModel):
    url: str
    archive_id: int | None = None


@app.post("/api/import-url")
def import_url(req: UrlRequest) -> dict:
    from .github_import import import_github

    store = get_store()
    try:
        report = import_github(store, req.url, archive_id=req.archive_id)
        if req.archive_id:
            store.add_message(
                req.archive_id, "assistant",
                f"已导入 GitHub《{report['filename']}》，拆出 "
                f"{report['chunks']} 个知识点存档。")
        report.pop("excerpt", None)
        return report
    except IngestError as exc:
        raise HTTPException(400, str(exc))
    finally:
        store.close()


class ArchivePatch(BaseModel):
    title: str


@app.patch("/api/archives/{archive_id}")
def rename_archive(archive_id: int, req: ArchivePatch) -> dict:
    store = get_store()
    try:
        if not store.get_archive(archive_id):
            raise HTTPException(404, "存档不存在")
        store.update_archive(archive_id, title=req.title.strip() or "未命名存档")
        return store.get_archive(archive_id)
    finally:
        store.close()


@app.delete("/api/archives/{archive_id}")
def delete_archive(archive_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_archive(archive_id)}
    finally:
        store.close()


def _model_or_503() -> OpenAICompatibleModel:
    api_key = os.environ.get("MODEL_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "未配置 MODEL_API_KEY（见 .env.example）")
    return OpenAICompatibleModel(
        api_key=api_key,
        model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
        base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"))


class FlashcardGenRequest(BaseModel):
    filename: str | None = None
    archive_id: int | None = None
    deck_id: int | None = None


@app.post("/api/flashcards/generate")
def flashcards_generate(req: FlashcardGenRequest) -> dict:
    from .flashcards import generate_flashcards

    store = get_store()
    try:
        return generate_flashcards(_model_or_503(), store,
                                   filename=req.filename,
                                   archive_id=req.archive_id,
                                   deck_id=req.deck_id)
    except Exception as exc:
        raise HTTPException(502, f"生成失败：{exc}")
    finally:
        store.close()


@app.get("/api/flashcards/due")
def flashcards_due(archive_id: int | None = None,
                   deck_id: int | None = None) -> dict:
    from .flashcards import due_cards

    store = get_store()
    try:
        return {"cards": due_cards(store, archive_id=archive_id,
                                   deck_id=deck_id),
                "stats": store.flashcard_stats(archive_id)}
    finally:
        store.close()


class ReviewRequest(BaseModel):
    rating: int


@app.post("/api/flashcards/{card_id}/review")
def flashcards_review(card_id: int, req: ReviewRequest) -> dict:
    from .flashcards import review_card

    store = get_store()
    try:
        return review_card(store, card_id, req.rating)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        store.close()


# ---------- API 配置（设置页） ----------
_SETTINGS_KEYS = ("MODEL_API_KEY", "MODEL_NAME", "MODEL_BASE_URL",
                  "GITHUB_TOKEN")
_SECRET_KEYS = {"MODEL_API_KEY", "GITHUB_TOKEN"}


def _env_path() -> Path:
    return Path(os.environ.get("ENV_FILE", ".env"))


@app.get("/api/settings")
def get_settings() -> dict:
    out = {}
    for key in _SETTINGS_KEYS:
        value = os.environ.get(key, "")
        if key in _SECRET_KEYS:
            out[key] = {"configured": bool(value),
                        "hint": ("…" + value[-4:]) if len(value) >= 4 else ""}
        else:
            out[key] = {"configured": bool(value), "value": value}
    return out


class SettingsRequest(BaseModel):
    values: dict


@app.post("/api/settings")
def save_settings(req: SettingsRequest) -> dict:
    """把配置写回 .env 并立即生效。空字符串表示不修改该项。"""
    updates = {k: v.strip() for k, v in req.values.items()
               if k in _SETTINGS_KEYS and isinstance(v, str) and v.strip()}
    if not updates:
        return {"saved": []}
    path = _env_path()
    lines = path.read_text(encoding="utf-8").splitlines() \
        if path.exists() else []
    seen = set()
    new_lines = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in updates:
            new_lines.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            new_lines.append(line)
    for key, value in updates.items():
        if key not in seen:
            new_lines.append(f"{key}={value}")
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ.update(updates)
    return {"saved": sorted(updates)}


@app.get("/api/flashcards")
def flashcards_list(archive_id: str | None = None) -> dict:
    store = get_store()
    try:
        if archive_id is None:
            return {"cards": store.list_flashcards()}
        aid = None if archive_id == "none" else int(archive_id)
        return {"cards": store.list_flashcards_by_archive(aid)}
    finally:
        store.close()


@app.get("/api/flashcard-groups")
def flashcard_groups() -> dict:
    store = get_store()
    try:
        return {"groups": store.flashcard_groups()}
    finally:
        store.close()


class FlashcardRequest(BaseModel):
    question: str
    answer: str
    archive_id: int | None = None


@app.post("/api/flashcards")
def flashcard_create(req: FlashcardRequest) -> dict:
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(400, "问题和答案都不能为空")
    store = get_store()
    try:
        cid = store.add_flashcard(req.question.strip(), req.answer.strip(),
                                  source="手动添加",
                                  archive_id=req.archive_id)
        return {"id": cid}
    finally:
        store.close()


@app.patch("/api/flashcards/{card_id}")
def flashcard_update(card_id: int, req: FlashcardRequest) -> dict:
    store = get_store()
    try:
        return {"updated": store.update_flashcard_content(
            card_id, req.question, req.answer)}
    finally:
        store.close()


@app.delete("/api/flashcards/{card_id}")
def flashcards_delete(card_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_flashcard(card_id)}
    finally:
        store.close()


# ---------- 闪卡库管理 ----------
class DeckRequest(BaseModel):
    name: str


@app.get("/api/decks")
def decks_list() -> dict:
    store = get_store()
    try:
        return {"decks": store.list_decks()}
    finally:
        store.close()


@app.post("/api/decks")
def decks_create(req: DeckRequest) -> dict:
    store = get_store()
    try:
        return store.create_deck(req.name)
    finally:
        store.close()


@app.patch("/api/decks/{deck_id}")
def decks_rename(deck_id: int, req: DeckRequest) -> dict:
    store = get_store()
    try:
        return {"renamed": store.rename_deck(deck_id, req.name)}
    finally:
        store.close()


@app.delete("/api/decks/{deck_id}")
def decks_delete(deck_id: int, delete_cards: bool = True) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_deck(deck_id, delete_cards)}
    finally:
        store.close()


class MergeRequest(BaseModel):
    target_id: int


@app.post("/api/decks/{deck_id}/merge")
def decks_merge(deck_id: int, req: MergeRequest) -> dict:
    store = get_store()
    try:
        return {"moved": store.merge_decks(deck_id, req.target_id)}
    finally:
        store.close()


class MoveRequest(BaseModel):
    card_ids: list
    target_deck_id: int


@app.post("/api/flashcards/move")
def flashcards_move(req: MoveRequest) -> dict:
    store = get_store()
    try:
        return {"moved": store.move_cards(req.card_ids, req.target_deck_id)}
    finally:
        store.close()


class BatchDeleteRequest(BaseModel):
    card_ids: list


@app.post("/api/flashcards/delete-batch")
def flashcards_delete_batch(req: BatchDeleteRequest) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_flashcards(req.card_ids)}
    finally:
        store.close()


@app.delete("/api/documents/{filename}")
def document_delete(filename: str) -> dict:
    store = get_store()
    try:
        return store.delete_document(filename)
    finally:
        store.close()


class RenameRequest(BaseModel):
    name: str


@app.patch("/api/documents/{filename}")
def document_rename(filename: str, req: RenameRequest) -> dict:
    store = get_store()
    try:
        return {"renamed": store.rename_document(filename, req.name)}
    finally:
        store.close()


@app.get("/api/contradictions")
def contradictions() -> dict:
    store = get_store()
    try:
        return {"items": store.find_contradictions()}
    finally:
        store.close()


class TaskRequest(BaseModel):
    title: str
    due: str | None = None


@app.get("/api/tasks")
def tasks_list() -> dict:
    store = get_store()
    try:
        return {"tasks": store.list_tasks()}
    finally:
        store.close()


@app.post("/api/tasks")
def tasks_add(req: TaskRequest) -> dict:
    store = get_store()
    try:
        return store.add_task(req.title, req.due)
    finally:
        store.close()


@app.post("/api/tasks/{task_id}/toggle")
def tasks_toggle(task_id: int) -> dict:
    store = get_store()
    try:
        return {"toggled": store.toggle_task(task_id)}
    finally:
        store.close()


@app.delete("/api/tasks/{task_id}")
def tasks_delete(task_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_task(task_id)}
    finally:
        store.close()


@app.get("/api/graph")
def graph() -> dict:
    store = get_store()
    try:
        return store.graph_data()
    finally:
        store.close()


@app.patch("/api/memories/{memory_id}")
def memory_update(memory_id: int, req: RenameRequest) -> dict:
    store = get_store()
    try:
        return {"updated": store.update_memory(memory_id, req.name)}
    finally:
        store.close()


@app.delete("/api/memories/{memory_id}")
def memory_delete(memory_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_memory(memory_id)}
    finally:
        store.close()


@app.get("/api/export")
def export_data() -> dict:
    store = get_store()
    try:
        return store.export_all()
    finally:
        store.close()


@app.post("/api/import-data")
def import_data(data: dict) -> dict:
    store = get_store()
    try:
        return {"imported": store.import_all(data)}
    finally:
        store.close()


@app.post("/api/archives/{archive_id}/summarize")
def archive_summarize(archive_id: int) -> dict:
    """LLM 生成存档摘要卡片（标题+摘要+标签），无 key 时 503。"""
    model = _model_or_503()
    store = get_store()
    try:
        archive = store.get_archive(archive_id)
        if not archive:
            raise HTTPException(404, "存档不存在")
        msgs = store.list_messages(archive_id)[-20:]
        text = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in msgs)
        resp = model.chat([
            {"role": "system", "content": "把对话存档总结成卡片，只输出 JSON："
             '{"title": "10字内标题", "summary": "两句话摘要", '
             '"tags": ["标签1", "标签2"]}'},
            {"role": "user", "content": text or "（空存档）"}])
        import json as _json
        import re as _re
        match = _re.search(r"\{.*\}", resp.get("content") or "", _re.S)
        data = _json.loads(match.group(0)) if match else {}
        store.update_archive(
            archive_id,
            title=data.get("title") or archive["title"],
            summary=data.get("summary") or archive["summary"],
            tags=",".join(data.get("tags") or []))
        return store.get_archive(archive_id)
    finally:
        store.close()
