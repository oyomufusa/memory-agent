"""闪卡生成：把知识点卡片变成问答闪卡，FSRS 排期复习。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .fsrs import CardState, preview_intervals, review
from .store import MemoryStore

_PROMPT = """把下面这段资料拆成复习闪卡。要求：
- 每张卡一个问题一个答案，问题要能独立作答（不要出现"文中""上述"）
- 答案简洁准确，来自资料本身，不要编造
- 挑最值得记的 1~3 个点，资料太水就输出空数组
只输出 JSON 数组，格式：[{"question": "...", "answer": "..."}]

资料：
{content}"""


def _parse_cards(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict)
            and i.get("question") and i.get("answer")]


def generate_flashcards(model, store: MemoryStore,
                        filename: str | None = None,
                        archive_id: int | None = None,
                        deck_id: int | None = None,
                        limit_chunks: int = 20) -> dict:
    """从文档/某存档/全部知识层记忆生成闪卡，重复问题跳过。"""
    if filename:
        chunks = [c for c in store.document_chunks(filename)
                  if c.status == "active"]
    elif archive_id is not None:
        chunks = [m for m in store.active_facts()
                  if m.layer == "knowledge"
                  and m.archive_id == archive_id][:limit_chunks]
    else:
        chunks = [m for m in store.active_facts()
                  if m.layer == "knowledge"][:limit_chunks]
    if deck_id is None:
        # 默认库：按存档名/文档名自动建库
        if filename:
            deck_name = filename
        elif archive_id is not None:
            archive = store.get_archive(archive_id)
            deck_name = archive["title"] if archive else "未分存档"
        else:
            deck_name = "默认闪卡库"
        deck_id = store.get_or_create_deck(deck_name)["id"]
    created = skipped = 0
    for chunk in chunks[:limit_chunks]:
        if store.flashcard_count_for_memory(chunk.id) >= 3:
            skipped += 1
            continue
        resp = model.chat(
            [{"role": "user",
              "content": _PROMPT.replace("{content}",
                                         chunk.content[:1500])}], [])
        for card in _parse_cards(resp.get("content") or ""):
            if store.flashcard_exists(chunk.id, card["question"]):
                skipped += 1
                continue
            store.add_flashcard(
                card["question"], card["answer"], memory_id=chunk.id,
                source=chunk.source,
                archive_id=archive_id if archive_id is not None
                else chunk.archive_id,
                deck_id=deck_id)
            created += 1
    return {"created": created, "skipped": skipped, "chunks": len(chunks)}


def _state(card: dict) -> CardState:
    last = None
    if card.get("last_review"):
        last = datetime.fromisoformat(card["last_review"])
    return CardState(stability=card["stability"],
                     difficulty=card["difficulty"], reps=card["reps"],
                     lapses=card["lapses"], last_review=last)


def due_cards(store: MemoryStore, limit: int = 50,
              archive_id: int | None = None,
              deck_id: int | None = None) -> list[dict]:
    now = datetime.now(timezone.utc)
    out = []
    for card in store.due_flashcards(limit, archive_id=archive_id,
                                     deck_id=deck_id):
        card["intervals"] = preview_intervals(_state(card), now)
        out.append(card)
    return out


def review_card(store: MemoryStore, card_id: int, rating: int) -> dict:
    card = store.get_flashcard(card_id)
    if not card:
        raise ValueError("闪卡不存在")
    now = datetime.now(timezone.utc)
    state, due = review(_state(card), rating, now)
    store.update_flashcard(card_id, state.stability, state.difficulty,
                           state.reps, state.lapses,
                           due.isoformat(timespec="seconds"),
                           now.isoformat(timespec="seconds"))
    return {"id": card_id, "due": due.isoformat(timespec="seconds"),
            "stability": round(state.stability, 2),
            "difficulty": round(state.difficulty, 2),
            "reps": state.reps, "lapses": state.lapses}
