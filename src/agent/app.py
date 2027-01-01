"""FastAPI 服务层：单页前端 + 对话/记忆/事件/回放接口。

启动（项目根目录）：uvicorn agent.app:app --app-dir src --port 8000
浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import json
import os
import uuid
import queue
import threading
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .cli import load_dotenv
from .ingest import IngestError, import_document
from .keywords import extract_keywords
from .loop import run_agent
from .model import ModelError, OpenAICompatibleModel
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


_embed_lock = threading.Lock()
_embed_running = False


def _schedule_auto_embed() -> None:
    """新记忆自动生成向量索引：后台线程补齐缺失的，不阻塞请求。
    未配置 embedding 时直接跳过（检索自动回退关键词）。"""
    global _embed_running
    from .embeddings import embed_config
    if embed_config() is None:
        return
    with _embed_lock:
        if _embed_running:
            return
        _embed_running = True

    def work() -> None:
        global _embed_running
        try:
            store = get_store()
            try:
                store.backfill_embeddings()
            finally:
                store.close()
        except Exception:  # noqa: BLE001 - 后台补齐失败不影响主流程
            pass
        finally:
            with _embed_lock:
                _embed_running = False

    threading.Thread(target=work, daemon=True).start()


@app.middleware("http")
async def _auto_embed_middleware(request: Request, call_next):
    response = await call_next(request)
    if request.method == "POST" and any(
            k in request.url.path for k in
            ("/import", "/chat", "/messages", "/marks",
             "/memories", "/consolidate")):
        _schedule_auto_embed()
    return response


@app.on_event("startup")
def _startup_auto_embed() -> None:
    _schedule_auto_embed()


def get_store() -> MemoryStore:
    # 每请求新建连接，避免 sqlite 跨线程问题，也能看到最新数据。
    return MemoryStore(os.environ.get("MEMORY_DB", "data/memory.db"))


def _original_path(filename: str) -> Path:
    # 原文件存数据库旁边的 files/，只取文件名防路径穿越。
    db = Path(os.environ.get("MEMORY_DB", "data/memory.db"))
    return db.parent / "files" / Path(filename).name


class ChatRequest(BaseModel):
    text: str
    extract: bool = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html",
                        headers={"Cache-Control": "no-store"})


@app.get("/InterVariable.woff2")
def inter_font() -> FileResponse:
    return FileResponse(STATIC / "InterVariable.woff2", media_type="font/woff2",
                        headers={"Cache-Control": "public, max-age=31536000"})


@app.get("/manifest.json")
def manifest() -> FileResponse:
    return FileResponse(STATIC / "manifest.json", media_type="application/manifest+json")


@app.get("/mermaid.min.js")
def mermaid_js() -> FileResponse:
    path = STATIC / "mermaid.min.js"
    if not path.exists():
        path = STATIC / "mermaid.txt"
    return FileResponse(path, media_type="application/javascript")


@app.get("/pdf.min.js")
def pdf_js() -> FileResponse:
    path = STATIC / "pdf.min.js"
    if not path.exists():
        path = STATIC / "pdf.txt"
    return FileResponse(path, media_type="application/javascript")


@app.get("/pdf.worker.min.js")
def pdf_worker_js() -> FileResponse:
    path = STATIC / "pdf.worker.min.js"
    if not path.exists():
        path = STATIC / "pdf.worker.txt"
    return FileResponse(path, media_type="application/javascript")


@app.get("/pdf_viewer.min.js")
def pdf_viewer_js() -> FileResponse:
    path = STATIC / "pdf-viewer.min.js"
    if not path.exists():
        path = STATIC / "pdf-viewer.txt"
    return FileResponse(path, media_type="application/javascript")


@app.get("/pdf_viewer.css")
def pdf_viewer_css() -> FileResponse:
    path = STATIC / "pdf_viewer.css"
    if not path.exists():
        path = STATIC / "pdf-viewer-css.txt"
    return FileResponse(path, media_type="text/css")


@app.get("/images/{name}")
def pdf_image(name: str) -> FileResponse:
    return FileResponse(STATIC / "pdf-images" / name,
                        media_type="image/svg+xml")


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")


@app.get("/icon.svg")
def icon() -> FileResponse:
    return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")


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
        try:
            target = _original_path(filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            report["has_original"] = True
        except OSError:
            report["has_original"] = False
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


@app.delete("/api/archives/{archive_id}/messages/from/{message_id}")
def truncate_messages(archive_id: int, message_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.truncate_messages(archive_id, message_id)}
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


@app.get("/api/archives/{archive_id}/overview")
def project_overview(archive_id: int) -> dict:
    store = get_store()
    try:
        data = store.project_overview(archive_id)
        if not data:
            raise HTTPException(404, "项目不存在")
        return data
    finally:
        store.close()


@app.get("/api/archives/{archive_id}/mindmap")
def project_mindmap(archive_id: int) -> dict:
    store = get_store()
    try:
        cached = store.load_mindmap(archive_id)
        if cached:
            return {"tree": cached["tree"], "ai": True,
                    "generated_at": cached["generated_at"]}
        tree = store.build_mindmap(archive_id)
        if not tree:
            raise HTTPException(404, "项目不存在")
        return {"tree": tree, "ai": False, "generated_at": None}
    finally:
        store.close()


@app.post("/api/archives/{archive_id}/mindmap/ai")
def project_mindmap_ai(archive_id: int) -> dict:
    """AI 把项目文档按主题聚类生成脑图，缓存复用；一次模型调用。"""
    model = _model_or_503()
    store = get_store()
    try:
        overview = store.project_overview(archive_id)
        if not overview:
            raise HTTPException(404, "项目不存在")
        docs = overview["documents"]
        if not docs:
            raise HTTPException(400, "项目里还没有文档，先导入资料")
        listing = "\n".join(
            f"- {d['filename']}（{d['active_chunks']} 个知识点）"
            f"：{d['summary'][:80]}" for d in docs)
        prompt = (
            "把下面这个项目的文档按主题聚类成脑图。只输出 JSON 数组，"
            '格式 [{"theme": "主题名", "docs": ["文件名"]}]，'
            "主题 3-6 个、名字简短，每篇文档恰好出现一次，不要解释。\n"
            f"项目：{overview['archive']['title']}\n文档：\n{listing}")
        try:
            result = model.chat([{"role": "user", "content": prompt}])
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"模型接口失败：{exc}") from exc
        content = (result.get("content") or "").strip()
        start, end = content.find("["), content.rfind("]")
        themes = None
        if start >= 0 and end > start:
            try:
                themes = json.loads(content[start:end + 1])
            except json.JSONDecodeError:
                themes = None
        if not isinstance(themes, list) or not themes:
            raise HTTPException(502, "模型没返回可解析的主题结构，再试一次")
        tree = store.build_mindmap(archive_id, themes=themes)
        store.save_mindmap(archive_id, tree)
        return {"tree": tree, "ai": True}
    finally:
        store.close()


def _lan_ip() -> str | None:
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return None


@app.get("/api/lan")
def lan_status() -> dict:
    enabled = os.environ.get("MEMORY_HOST", "127.0.0.1") == "0.0.0.0"
    ip = _lan_ip()
    return {"enabled": enabled,
            "url": f"http://{ip}:8000" if ip else None}


class LanRequest(BaseModel):
    enabled: bool


@app.post("/api/lan")
def lan_set(req: LanRequest) -> dict:
    _write_env({"MEMORY_HOST": "0.0.0.0" if req.enabled else "127.0.0.1"})
    return {"enabled": req.enabled, "need_restart": True,
            "url": f"http://{_lan_ip()}:8000" if _lan_ip() else None}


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
        answer = (result["answer"] or result.get("error")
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


@app.post("/api/archives/{archive_id}/messages/stream")
def archive_message_stream(archive_id: int, req: ChatRequest):
    api_key = os.environ.get("MODEL_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "未配置 MODEL_API_KEY（见 .env.example）")
    model = OpenAICompatibleModel(
        api_key=api_key,
        model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
        base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"))
    q: queue.Queue = queue.Queue()

    def work():
        store = get_store()
        try:
            archive = store.get_archive(archive_id)
            if not archive:
                q.put({"type": "error", "error": "存档不存在"})
                return
            history = store.list_messages(archive_id)
            store.add_message(archive_id, "user", req.text)
            result = run_agent(
                model, store, req.text, extract=req.extract,
                archive_id=archive_id, history=history,
                session_id=f"archive-{archive_id}",
                on_token=lambda t: q.put({"type": "token", "text": t}))
            answer = (result["answer"] or result.get("error")
                      or "（模型没有给出文字回答，请再发一次）")
            store.add_message(archive_id, "assistant", answer)
            title = archive["title"]
            if title == "未命名存档":
                title = req.text.strip()[:24] or title
            summary = f"{req.text.strip()[:40]} → {answer.strip()[:60]}"
            store.update_archive(archive_id, title=title, summary=summary)
            result["archive"] = store.get_archive(archive_id)
            q.put({"type": "done", "result": result})
        except Exception as e:  # noqa: BLE001
            q.put({"type": "error", "error": str(e)})
        finally:
            store.close()
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/archives/{archive_id}/export")
def export_archive(archive_id: int):
    store = get_store()
    try:
        archive = store.get_archive(archive_id)
        if not archive:
            raise HTTPException(404, "存档不存在")
        lines = [f"# {archive['title']}", ""]
        for m in store.list_messages(archive_id):
            who = "我" if m["role"] == "user" else "智能体"
            lines += [f"**{who}**（{m['created_at'][:16]}）", "", m["content"], ""]
        return PlainTextResponse(
            "\n".join(lines), media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition":
                     f'attachment; filename="archive-{archive_id}.md"'})
    finally:
        store.close()


PRESETS = {
    "zhipu": ("智谱 GLM 免费", "https://open.bigmodel.cn/api/paas/v4",
              "glm-4.7-flash"),
    "siliconflow": ("硅基流动", "https://api.siliconflow.cn/v1",
                    "deepseek-ai/DeepSeek-V4.1-Flash"),
    "deepseek": ("DeepSeek 官方", "https://api.deepseek.com",
                 "deepseek-v4-flash"),
}


@app.get("/api/presets")
def list_presets() -> dict:
    # 自动认领：当前 .env 的 Key 按接口地址归到对应厂商，免重填
    base = os.environ.get("MODEL_BASE_URL", "").rstrip("/")
    key = os.environ.get("MODEL_API_KEY", "")
    if key:
        for pid, (_, pbase, _) in PRESETS.items():
            env_name = f"PRESET_{pid.upper()}_KEY"
            if base == pbase and not os.environ.get(env_name):
                _write_env({env_name: key})
    return {"presets": [
        {"id": k, "label": v[0], "base_url": v[1], "model": v[2],
         "has_key": bool(os.environ.get(f"PRESET_{k.upper()}_KEY")),
         "active": os.environ.get("MODEL_BASE_URL", "").rstrip("/") == v[1]}
        for k, v in PRESETS.items()]}


class PresetRequest(BaseModel):
    preset: str
    api_key: str | None = None


@app.post("/api/presets/apply")
def apply_preset(req: PresetRequest) -> dict:
    if req.preset not in PRESETS:
        raise HTTPException(400, "未知预设")
    label, base_url, model_name = PRESETS[req.preset]
    key_env = f"PRESET_{req.preset.upper()}_KEY"
    values = {"MODEL_BASE_URL": base_url, "MODEL_NAME": model_name}
    if req.api_key:
        values[key_env] = req.api_key
        values["MODEL_API_KEY"] = req.api_key
    elif os.environ.get(key_env):
        values["MODEL_API_KEY"] = os.environ[key_env]
    else:
        raise HTTPException(400, f"{label} 还没填过 API Key")
    _write_env(values)
    return {"applied": req.preset, "label": label, "model": model_name}


@app.get("/api/documents/{filename}")
def document_detail(filename: str) -> dict:
    store = get_store()
    try:
        chunks = store.document_chunks(filename)
        if not chunks:
            raise HTTPException(404, "文档不存在")
        return {"filename": filename,
                "has_original": _original_path(filename).is_file(),
                "ext": Path(filename).suffix.lower(),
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
    title: str | None = None
    pinned: int | None = None


@app.patch("/api/archives/{archive_id}")
def rename_archive(archive_id: int, req: ArchivePatch) -> dict:
    store = get_store()
    try:
        if not store.get_archive(archive_id):
            raise HTTPException(404, "存档不存在")
        store.update_archive(
            archive_id,
            title=(req.title.strip() or "未命名存档") if req.title else None,
            pinned=req.pinned)
        return store.get_archive(archive_id)
    finally:
        store.close()


@app.delete("/api/archives/{archive_id}")
def delete_archive(archive_id: int, cascade: str = "none") -> dict:
    store = get_store()
    try:
        result = store.delete_archive(archive_id, cascade)
        for name in result.get("document_files", []):
            _original_path(name).unlink(missing_ok=True)
        return result
    finally:
        store.close()


def _model_or_503(max_attempts: int = 5,
                  timeout: float = 60) -> OpenAICompatibleModel:
    api_key = os.environ.get("MODEL_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "未配置 MODEL_API_KEY（见 .env.example）")
    return OpenAICompatibleModel(
        api_key=api_key,
        model=os.environ.get("MODEL_NAME", "deepseek-v4-flash"),
        base_url=os.environ.get("MODEL_BASE_URL", "https://api.deepseek.com"),
        timeout=timeout, max_attempts=max_attempts)


class TranslateRequest(BaseModel):
    text: str
    target: str = "中文"


@app.post("/api/translate")
def translate(req: TranslateRequest) -> dict:
    text = req.text.strip()[:6000]
    if not text:
        raise HTTPException(400, "没有要翻译的文字")
    store = get_store()
    try:
        cached = store.get_translation(text, req.target)
    finally:
        store.close()
    if cached:
        return {"translation": cached, "cached": True}
    model = _model_or_503(max_attempts=1, timeout=20)
    try:
        result = model.chat([
            {"role": "system", "content":
             f"你是翻译引擎。把用户文字翻译成{req.target}，只输出译文，"
             "保留原有格式和术语，不解释、不加前缀。"},
            {"role": "user", "content": text}])
    except ModelError as exc:
        raise HTTPException(502, f"模型接口失败：{exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"翻译出错：{type(exc).__name__}: {exc}") from exc
    translation = (result.get("content") or "").strip()
    if not translation:
        result = model.chat([
            {"role": "user", "content":
             f"把下面文字翻译成{req.target}，只输出译文：\n{text[:3000]}"}])
        translation = (result.get("content") or "").strip()
    if not translation:
        raise HTTPException(502, "模型没返回译文，换个模型预设再试")
    store = get_store()
    try:
        store.save_translation(text, req.target, translation)
    finally:
        store.close()
    return {"translation": translation}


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
    _write_env(updates)
    return {"saved": sorted(updates)}


def _write_env(updates: dict) -> None:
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


@app.delete("/api/flashcard-groups/{archive_id}")
def flashcard_group_delete(archive_id: str) -> dict:
    aid = None if archive_id == "none" else int(archive_id)
    store = get_store()
    try:
        return {"deleted": store.delete_flashcard_group(aid)}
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


@app.get("/api/documents/{filename}/file")
def document_file(filename: str) -> FileResponse:
    path = _original_path(filename)
    if not path.is_file():
        raise HTTPException(404, "原文件未保存，重新导入一次即可预览")
    media = {".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8",
             ".md": "text/plain; charset=utf-8"}.get(
                 path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media,
                        content_disposition_type="inline")


@app.delete("/api/documents/{filename}")
def document_delete(filename: str) -> dict:
    store = get_store()
    try:
        result = store.delete_document(filename)
        _original_path(filename).unlink(missing_ok=True)
        return result
    finally:
        store.close()


class RenameRequest(BaseModel):
    name: str


@app.patch("/api/documents/{filename}")
def document_rename(filename: str, req: RenameRequest) -> dict:
    store = get_store()
    try:
        renamed = store.rename_document(filename, req.name)
        if renamed:
            old_path = _original_path(filename)
            if old_path.is_file():
                old_path.replace(_original_path(req.name.strip()))
        return {"renamed": renamed}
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


class AlarmRequest(BaseModel):
    alarm_at: str | None = None
    alarm_text: str | None = None


@app.post("/api/tasks/{task_id}/alarm")
def tasks_alarm(task_id: int, req: AlarmRequest) -> dict:
    store = get_store()
    try:
        return {"ok": store.set_task_alarm(task_id, req.alarm_at, req.alarm_text)}
    finally:
        store.close()


@app.post("/api/tasks/{task_id}/complete")
def tasks_complete(task_id: int) -> dict:
    store = get_store()
    try:
        return {"ok": store.complete_task(task_id)}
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


class MarkRequest(BaseModel):
    filename: str
    text: str
    archive_id: int | None = None
    color: str = "yellow"
    page: int | None = None
    rects: str | None = None
    kind: str = "text"
    image: str | None = None  # data URL，kind=image 时必填


def _mark_image_dir() -> Path:
    db = Path(os.environ.get("MEMORY_DB", "data/memory.db"))
    return db.parent / "mark-images"


@app.post("/api/marks")
def add_mark(req: MarkRequest) -> dict:
    image_name = None
    if req.kind == "image":
        if not req.image or "," not in req.image:
            raise HTTPException(400, "图片标记缺少截图数据")
        try:
            raw = base64.b64decode(req.image.split(",", 1)[1], validate=True)
        except Exception:
            raise HTTPException(400, "截图数据不是有效 base64")
        if len(raw) > 5 * 1024 * 1024:
            raise HTTPException(400, "截图超过 5MB")
        if not raw.startswith(b"\x89PNG"):
            raise HTTPException(400, "截图必须是 PNG")
        d = _mark_image_dir(); d.mkdir(parents=True, exist_ok=True)
        image_name = uuid.uuid4().hex + ".png"
        (d / image_name).write_bytes(raw)
    store = get_store()
    try:
        return store.add_mark(req.filename, req.text, req.archive_id,
                              req.color, page=req.page, rects=req.rects,
                              kind=req.kind, image=image_name)
    finally:
        store.close()


@app.get("/api/marks/{mark_id}/image")
def mark_image(mark_id: int) -> FileResponse:
    store = get_store()
    try:
        mark = store.get_mark(mark_id)
    finally:
        store.close()
    if not mark or not mark.get("image"):
        raise HTTPException(404, "该标注没有图片")
    path = _mark_image_dir() / Path(mark["image"]).name
    if not path.exists():
        raise HTTPException(404, "图片文件已丢失")
    return FileResponse(path, media_type="image/png")


@app.get("/api/marks")
def marks(archive_id: int | None = None) -> dict:
    store = get_store()
    try:
        return {"marks": store.list_marks(archive_id)}
    finally:
        store.close()


@app.delete("/api/marks/{mark_id}")
def delete_mark(mark_id: int) -> dict:
    store = get_store()
    try:
        mark = store.get_mark(mark_id)
        deleted = store.delete_mark(mark_id)
    finally:
        store.close()
    if deleted and mark and mark.get("image"):
        (_mark_image_dir() / Path(mark["image"]).name).unlink(
            missing_ok=True)
    return {"deleted": deleted}


@app.get("/api/graphs")
def graphs() -> dict:
    store = get_store()
    try:
        return {"graphs": store.list_graphs()}
    finally:
        store.close()


@app.delete("/api/graphs/{archive_id}")
def delete_graph(archive_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_graph(archive_id)}
    finally:
        store.close()


@app.get("/api/graph")
def graph(archive_id: int | None = None, regenerate: bool = False,
          filename: str | None = None) -> dict:
    store = get_store()
    try:
        if filename:
            return store.graph_data(archive_id=archive_id, filename=filename)
        if archive_id is not None and not regenerate:
            saved = store.load_graph(archive_id)
            if saved:
                return saved
        data = store.graph_data(archive_id=archive_id)
        if archive_id is not None:
            store.save_graph(archive_id, data)
            data = store.load_graph(archive_id) or data
        return data
    finally:
        store.close()


@app.get("/api/literature/search")
def literature_search(q: str) -> dict:
    from .literature import search_literature
    return search_literature(q)


class LiteratureImport(BaseModel):
    title: str
    authors: str = ""
    year: int | None = None
    venue: str = ""
    doi: str = ""
    abstract: str = ""
    url: str = ""
    archive_id: int | None = None


@app.post("/api/literature/import")
def literature_import(req: LiteratureImport) -> dict:
    """把检索到的文献（元数据+摘要）导入文档库，拆知识点存档。"""
    import re as _re
    text = (f"# {req.title}\n\n"
            f"作者：{req.authors}\n年份：{req.year or ''}\n"
            f"来源：{req.venue}\nDOI：{req.doi}\n链接：{req.url}\n\n"
            f"## 摘要\n{req.abstract or '（无摘要，点链接看原文）'}")
    name = _re.sub(r'[\\/:*?"<>|]', "_", req.title)[:60] + ".md"
    store = get_store()
    try:
        report = import_document(store, name, text.encode("utf-8"),
                                 archive_id=req.archive_id)
        return {"ok": True, "filename": name, **report}
    finally:
        store.close()


@app.get("/api/graph/path")
def graph_path(from_q: str, to_q: str,
               archive_id: int | None = None) -> dict:
    store = get_store()
    try:
        return store.graph_path(from_q, to_q, archive_id=archive_id)
    finally:
        store.close()


@app.get("/api/doc-graph")
def doc_graph(archive_id: int) -> dict:
    store = get_store()
    try:
        return store.doc_graph(archive_id)
    finally:
        store.close()


class DocEdgeRequest(BaseModel):
    archive_id: int
    source: str
    target: str
    label: str = ""


@app.post("/api/doc-edges")
def add_doc_edge(req: DocEdgeRequest) -> dict:
    store = get_store()
    try:
        return store.add_doc_edge(req.archive_id, req.source,
                                  req.target, req.label)
    finally:
        store.close()


@app.delete("/api/doc-edges/{edge_id}")
def delete_doc_edge(edge_id: int) -> dict:
    store = get_store()
    try:
        return {"deleted": store.delete_doc_edge(edge_id)}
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


# ---------- 向量检索与记忆整理 ----------
@app.get("/api/embeddings/status")
def embeddings_status() -> dict:
    from .embeddings import embed_config
    store = get_store()
    try:
        return {**store.embedding_status(),
                "configured": embed_config() is not None}
    finally:
        store.close()


@app.post("/api/embeddings/backfill")
def embeddings_backfill() -> dict:
    store = get_store()
    try:
        return store.backfill_embeddings()
    finally:
        store.close()


@app.post("/api/memories/clean")
def clean_memories() -> dict:
    store = get_store()
    try:
        return store.clean_repeated_prefixes()
    finally:
        store.close()


@app.get("/api/consolidate/preview")
def consolidate_preview() -> dict:
    store = get_store()
    try:
        groups = store.consolidation_groups()
        return {"groups": [[{"id": m.id, "content": m.content[:120],
                             "key": m.key} for m in g] for g in groups]}
    finally:
        store.close()


@app.post("/api/consolidate/apply")
def consolidate_apply() -> dict:
    """让模型把每组近似重复记忆合并成一条，旧版失效保留历史。"""
    model = _model_or_503()
    store = get_store()
    try:
        groups = store.consolidation_groups()
        merged = []
        for group in groups:
            listing = "\n".join(f"- {m.content}" for m in group)
            resp = model.chat([
                {"role": "system", "content":
                 "把下面几条近似重复的记忆合并成一条精炼、信息不丢失的记忆，"
                 "只输出合并后的那句话，不要解释。"},
                {"role": "user", "content": listing}], [])
            text = (resp.get("content") or "").strip()
            if text:
                merged.append(([m.id for m in group], text))
        return store.apply_consolidation(merged)
    finally:
        store.close()
