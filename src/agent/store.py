"""记忆存储层：SQLite 落盘 + 冲突裁决。

每条记忆带层级、来源、状态、版本、被谁覆盖、有效期。
第二步加事实键 key（如 exam.cet6.date）：同一 key 出现新说法时，
旧条目标记 superseded（失效但保留可查），新条目 version+1 生效；
内容完全相同则判重复，不重复存。借 Graphiti 的时效模型，落 SQLite。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LAYERS = ("session", "knowledge", "task", "preference")


def normalize_key(key: str | None) -> str | None:
    """事实键格式归一：小写、分隔符统一为点、去掉空段。

    模型自由生成 key，同一件事会出现 preference.coffee 与
    preference.coffee.drink 两种写法（2026-12-29 实测），
    归一 + 前缀复用（见 save_fact）是防 key 漂移的第一层。
    """
    if not key:
        return None
    import re

    parts = [p for p in re.split(r"[.\-_/\\\s]+", key.strip().lower()) if p]
    return ".".join(parts) or None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MemoryItem:
    id: int
    layer: str
    content: str
    source: str
    status: str  # active / superseded / expired
    version: int
    superseded_by: int | None
    created_at: str
    valid_from: str | None
    valid_to: str | None
    key: str | None = None  # 事实键，同一 key 的新旧说法构成版本链
    archive_id: int | None = None  # 所属存档（对话）


class MemoryStore:
    def __init__(self, db_path: str | Path = "data/memory.db",
                 adjudication: bool = True):
        # adjudication=False 是消融对照组：保存时丢掉 key，
        # 新旧说法同时 active，模拟没有冲突裁决的普通记忆库。
        self.adjudication = adjudication
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                layer TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'user',
                status TEXT NOT NULL DEFAULT 'active',
                version INTEGER NOT NULL DEFAULT 1,
                superseded_by INTEGER,
                created_at TEXT NOT NULL,
                valid_from TEXT,
                valid_to TEXT,
                key TEXT
            )
            """
        )
        # 旧库迁移：第一步建的表没有 key 列，补上即可，不丢数据。
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(memories)")}
        if "key" not in cols:
            self.conn.execute("ALTER TABLE memories ADD COLUMN key TEXT")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(key, status)"
        )
        # 事件存档：用户消息、工具调用/结果、回答、记忆决策按序落盘，
        # 是策略回放与评测复现的输入。只追加，不修改。
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                type TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        # 文档存档：导入过的文件登记在这里，知识点在 memories 知识层，
        # key 形如 doc.<文件名>.<序号>，重新导入同名文件时整批换代。
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size INTEGER NOT NULL,
                chunks INTEGER NOT NULL,
                imported_at TEXT NOT NULL
            )
            """)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS flashcards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                stability REAL NOT NULL DEFAULT 0,
                difficulty REAL NOT NULL DEFAULT 0,
                reps INTEGER NOT NULL DEFAULT 0,
                lapses INTEGER NOT NULL DEFAULT 0,
                due TEXT NOT NULL,
                last_review TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        # 存档：一个对话 = 一个资料存档，消息与记忆挂在存档下，
        # 总结卡片（title/summary/tags）是存档的展示形态。
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS archives (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '未命名存档',
                summary TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                archive_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(memories)")}
        if "archive_id" not in cols:
            self.conn.execute(
                "ALTER TABLE memories ADD COLUMN archive_id INTEGER")
        fc_cols = {r[1] for r in
                   self.conn.execute("PRAGMA table_info(flashcards)")}
        if "archive_id" not in fc_cols:
            self.conn.execute(
                "ALTER TABLE flashcards ADD COLUMN archive_id INTEGER")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """)
        if "deck_id" not in fc_cols:
            self.conn.execute(
                "ALTER TABLE flashcards ADD COLUMN deck_id INTEGER")
            self._migrate_cards_to_decks()
        self.archive_id: int | None = None
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                due TEXT,
                done INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                done_at TEXT
            )
            """)
        self.conn.commit()
        self._regroup_unfiled_cards()

    def _regroup_unfiled_cards(self) -> None:
        """没挂存档的闪卡按来源文档（doc:文件名）自动归库。"""
        rows = self.conn.execute(
            "SELECT f.id, f.source FROM flashcards f"
            " LEFT JOIN decks d ON d.id = f.deck_id"
            " WHERE f.deck_id IS NULL OR d.name IN ('未分存档', '默认闪卡库')"
        ).fetchall()
        for card_id, source in rows:
            name = source[4:] if source.startswith("doc:") else "未分存档"
            deck_id = self.get_or_create_deck(name)["id"]
            self.conn.execute(
                "UPDATE flashcards SET deck_id = ? WHERE id = ?",
                (deck_id, card_id))
        # 清掉空的占位库
        self.conn.execute(
            "DELETE FROM decks WHERE name IN ('未分存档', '默认闪卡库')"
            " AND id NOT IN (SELECT DISTINCT deck_id FROM flashcards"
            " WHERE deck_id IS NOT NULL)")
        self.conn.commit()

    # ---- 存档 ----
    def create_archive(self, title: str = "未命名存档") -> dict:
        cur = self.conn.execute(
            "INSERT INTO archives (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title, _now(), _now()),
        )
        self.conn.commit()
        return self.get_archive(int(cur.lastrowid))

    def get_archive(self, archive_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM archives WHERE id = ?", (archive_id,)).fetchone()
        return dict(row) if row else None

    def list_archives(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM archives ORDER BY updated_at DESC, id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_archive(self, archive_id: int) -> bool:
        """删存档和它的对话；记忆保留，只解除挂靠（卡片不丢）。"""
        self.conn.execute(
            "UPDATE memories SET archive_id = NULL WHERE archive_id = ?",
            (archive_id,))
        self.conn.execute(
            "DELETE FROM messages WHERE archive_id = ?", (archive_id,))
        cur = self.conn.execute(
            "DELETE FROM archives WHERE id = ?", (archive_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def update_archive(self, archive_id: int, title: str | None = None,
                       summary: str | None = None,
                       tags: str | None = None) -> None:
        fields, values = [], []
        for name, val in (("title", title), ("summary", summary),
                          ("tags", tags)):
            if val is not None:
                fields.append(f"{name} = ?")
                values.append(val)
        fields.append("updated_at = ?")
        values += [_now(), archive_id]
        self.conn.execute(
            f"UPDATE archives SET {', '.join(fields)} WHERE id = ?", values)
        self.conn.commit()

    def add_message(self, archive_id: int, role: str, content: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO messages (archive_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (archive_id, role, content, _now()),
        )
        self.conn.execute(
            "UPDATE archives SET updated_at = ? WHERE id = ?",
            (_now(), archive_id))
        self.conn.commit()
        return int(cur.lastrowid)

    def list_messages(self, archive_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE archive_id = ? ORDER BY id",
            (archive_id,)).fetchall()
        return [dict(r) for r in rows]

    def supersede_prefix(self, prefix: str) -> int:
        """把 key 以 prefix 开头的 active 记忆整批置为失效，返回条数。"""
        cur = self.conn.execute(
            "UPDATE memories SET status='superseded', valid_to=? "
            "WHERE status='active' AND key LIKE ?",
            (_now(), prefix + "%"),
        )
        self.conn.commit()
        return cur.rowcount

    def add_document(self, filename: str, sha256: str, size: int,
                     chunks: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO documents (filename, sha256, size, chunks, imported_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (filename, sha256, size, chunks, _now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def find_contradictions(self) -> list[dict]:
        """潜在矛盾报告：同前缀兄弟键同时有效（key 漂移嫌疑），
        或内容高度重叠却挂在不同键下。"""
        actives = [m for m in self.active_facts()
                   if m.key and not m.key.startswith("doc.")]
        report = []
        by_prefix: dict[str, list] = {}
        for m in actives:
            prefix = ".".join(m.key.split(".")[:2])
            by_prefix.setdefault(prefix, []).append(m)
        for prefix, items in by_prefix.items():
            keys = {m.key for m in items}
            if len(keys) > 1 and len(items) > 1:
                # 兄弟键本身不算矛盾，只报内容互相提及同一主题的
                contents = [m.content for m in items]
                if any(c[:6] in other for c in contents
                       for other in contents if other is not c):
                    report.append({
                        "type": "sibling_keys", "prefix": prefix,
                        "items": [{"id": m.id, "key": m.key,
                                   "content": m.content[:80]}
                                  for m in items]})
        for i, a in enumerate(actives):
            for b in actives[i + 1:]:
                if a.key == b.key:
                    continue
                sa, sb = set(a.content), set(b.content)
                overlap = len(sa & sb) / max(1, min(len(sa), len(sb)))
                if overlap > 0.75 and a.content != b.content:
                    report.append({
                        "type": "near_duplicate",
                        "items": [{"id": a.id, "key": a.key,
                                   "content": a.content[:80]},
                                  {"id": b.id, "key": b.key,
                                   "content": b.content[:80]}]})
        return report

    def update_memory(self, memory_id: int, content: str) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET content = ? WHERE id = ?",
            (content.strip(), memory_id))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_memory(self, memory_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def export_all(self) -> dict:
        def rows(table):
            return [dict(r) for r in
                    self.conn.execute(f"SELECT * FROM {table}")]
        return {t: rows(t) for t in
                ("archives", "messages", "memories", "documents",
                 "decks", "flashcards", "tasks", "events")}

    def import_all(self, data: dict) -> dict:
        counts = {}
        for table in ("archives", "messages", "memories", "documents",
                      "decks", "flashcards", "tasks"):
            rows = data.get(table) or []
            for row in rows:
                cols = [c for c in row
                        if c in {r[1] for r in self.conn.execute(
                            f"PRAGMA table_info({table})")}]
                if not cols:
                    continue
                marks = ",".join("?" * len(cols))
                self.conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({','.join(cols)})"
                    f" VALUES ({marks})", [row[c] for c in cols])
            counts[table] = len(rows)
        self.conn.commit()
        return counts

    def graph_data(self, limit: int = 60) -> dict:
        """知识图谱：节点=有效记忆/文档，边=同存档/同键前缀/共享关键词。"""
        from .keywords import extract_keywords

        facts = [m for m in self.active_facts()
                 if not (m.key or "").startswith("doc.")]
        docs = [m for m in self.active_facts()
                if (m.key or "").startswith("doc.")]
        # 文档知识点太多时按文档采样，避免图谱被单篇淹没
        sampled, per_doc = [], {}
        for m in docs:
            per_doc.setdefault(m.source, []).append(m)
        for group in per_doc.values():
            sampled.extend(group[:8])
        items = (facts + sampled)[:limit]
        nodes = [{"id": m.id, "label": m.content[:24],
                  "content": m.content, "key": m.key,
                  "layer": m.layer, "archive_id": m.archive_id}
                 for m in items]
        kw = {m.id: set(extract_keywords(m.content, 5)) for m in items}
        edges = []
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                reasons = []
                if a.archive_id and a.archive_id == b.archive_id:
                    reasons.append("同存档")
                if a.key and b.key and a.key.split(".")[0] == b.key.split(".")[0]:
                    reasons.append("同主题")
                shared = kw[a.id] & kw[b.id]
                if shared:
                    reasons.append("关键词:" + "/".join(sorted(shared)[:2]))
                if reasons:
                    edges.append({"source": a.id, "target": b.id,
                                  "label": "、".join(reasons)})
        return {"nodes": nodes, "edges": edges[:200]}

    # ---------- 事务（待办） ----------
    def add_task(self, title: str, due: str | None = None) -> dict:
        cur = self.conn.execute(
            "INSERT INTO tasks (title, due, created_at) VALUES (?, ?, ?)",
            (title.strip(), due, _now()))
        self.conn.commit()
        return {"id": cur.lastrowid, "title": title.strip(), "due": due,
                "done": 0}

    def list_tasks(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM tasks ORDER BY done, due IS NULL, due, id"
        ).fetchall()
        return [dict(r) for r in rows]

    def update_task(self, task_id: int, title: str | None = None,
                    due: str | None = None) -> dict | None:
        fields, values = [], []
        if title is not None:
            fields.append("title = ?")
            values.append(title.strip())
        if due is not None:
            fields.append("due = ?")
            values.append(due)
        if not fields:
            return None
        cur = self.conn.execute(
            f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?",
            values + [task_id])
        self.conn.commit()
        if not cur.rowcount:
            return None
        row = self.conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(row)

    def toggle_task(self, task_id: int) -> bool:
        row = self.conn.execute(
            "SELECT done FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return False
        done = 0 if row[0] else 1
        self.conn.execute(
            "UPDATE tasks SET done = ?, done_at = ? WHERE id = ?",
            (done, _now() if done else None, task_id))
        self.conn.commit()
        return True

    def delete_task(self, task_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM tasks WHERE id = ?", (task_id,))
        self.conn.commit()
        return cur.rowcount > 0

    # ---------- 闪卡库（像文件夹一样管理） ----------
    def _migrate_cards_to_decks(self) -> None:
        """存量闪卡按所属存档自动建库归位。"""
        rows = self.conn.execute(
            "SELECT DISTINCT archive_id FROM flashcards").fetchall()
        for (archive_id,) in rows:
            title = "未分存档"
            if archive_id:
                row = self.conn.execute(
                    "SELECT title FROM archives WHERE id = ?",
                    (archive_id,)).fetchone()
                if row:
                    title = row[0]
            deck_id = self.create_deck(title)["id"]
            if archive_id:
                self.conn.execute(
                    "UPDATE flashcards SET deck_id = ?"
                    " WHERE archive_id = ?", (deck_id, archive_id))
            else:
                self.conn.execute(
                    "UPDATE flashcards SET deck_id = ?"
                    " WHERE archive_id IS NULL", (deck_id,))

    def create_deck(self, name: str) -> dict:
        cur = self.conn.execute(
            "INSERT INTO decks (name, created_at) VALUES (?, ?)",
            (name.strip() or "未命名闪卡库", _now()))
        self.conn.commit()
        return {"id": cur.lastrowid, "name": name.strip()}

    def get_or_create_deck(self, name: str) -> dict:
        row = self.conn.execute(
            "SELECT * FROM decks WHERE name = ?", (name,)).fetchone()
        return dict(row) if row else self.create_deck(name)

    def list_decks(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT d.*, COUNT(f.id) AS total,"
            " SUM(CASE WHEN f.due <= ? THEN 1 ELSE 0 END) AS due"
            " FROM decks d LEFT JOIN flashcards f ON f.deck_id = d.id"
            " GROUP BY d.id ORDER BY d.id", (_now(),)).fetchall()
        return [{**dict(r), "due": r["due"] or 0} for r in rows]

    def rename_deck(self, deck_id: int, name: str) -> bool:
        cur = self.conn.execute(
            "UPDATE decks SET name = ? WHERE id = ?",
            (name.strip() or "未命名闪卡库", deck_id))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_deck(self, deck_id: int, delete_cards: bool = True) -> bool:
        if delete_cards:
            self.conn.execute(
                "DELETE FROM flashcards WHERE deck_id = ?", (deck_id,))
        else:
            self.conn.execute(
                "UPDATE flashcards SET deck_id = NULL WHERE deck_id = ?",
                (deck_id,))
        cur = self.conn.execute(
            "DELETE FROM decks WHERE id = ?", (deck_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def merge_decks(self, source_id: int, target_id: int) -> int:
        """把源库全部卡迁移进目标库，源库删除。返回迁移张数。"""
        cur = self.conn.execute(
            "UPDATE flashcards SET deck_id = ? WHERE deck_id = ?",
            (target_id, source_id))
        moved = cur.rowcount
        self.conn.execute("DELETE FROM decks WHERE id = ?", (source_id,))
        self.conn.commit()
        return moved

    def move_cards(self, card_ids: list[int], target_deck_id: int) -> int:
        if not card_ids:
            return 0
        marks = ",".join("?" * len(card_ids))
        cur = self.conn.execute(
            f"UPDATE flashcards SET deck_id = ? WHERE id IN ({marks})",
            [target_deck_id, *card_ids])
        self.conn.commit()
        return cur.rowcount

    # ---------- 闪卡 ----------
    def add_flashcard(self, question: str, answer: str,
                      memory_id: int | None = None, source: str = "",
                      archive_id: int | None = None,
                      deck_id: int | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO flashcards (memory_id, question, answer, source,"
            " archive_id, deck_id, due, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (memory_id, question, answer, source, archive_id, deck_id,
             _now(), _now()))
        self.conn.commit()
        return cur.lastrowid

    def flashcard_count_for_memory(self, memory_id: int) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM flashcards WHERE memory_id = ?",
            (memory_id,)).fetchone()[0]

    def flashcard_exists(self, memory_id: int, question: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM flashcards WHERE memory_id = ? AND question = ?",
            (memory_id, question)).fetchone()
        return row is not None

    def due_flashcards(self, limit: int = 50,
                       archive_id: int | None = None,
                       deck_id: int | None = None) -> list[dict]:
        where, args = ["due <= ?"], [_now()]
        if archive_id is not None:
            where.append("archive_id = ?")
            args.append(archive_id)
        if deck_id is not None:
            where.append("deck_id = ?")
            args.append(deck_id)
        rows = self.conn.execute(
            f"SELECT * FROM flashcards WHERE {' AND '.join(where)}"
            " ORDER BY due LIMIT ?", [*args, limit]).fetchall()
        return [dict(r) for r in rows]

    def get_flashcard(self, card_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM flashcards WHERE id = ?", (card_id,)).fetchone()
        return dict(row) if row else None

    def update_flashcard(self, card_id: int, stability: float,
                         difficulty: float, reps: int, lapses: int,
                         due: str, last_review: str) -> None:
        self.conn.execute(
            "UPDATE flashcards SET stability = ?, difficulty = ?, reps = ?,"
            " lapses = ?, due = ?, last_review = ? WHERE id = ?",
            (stability, difficulty, reps, lapses, due, last_review, card_id))
        self.conn.commit()

    def delete_flashcards(self, card_ids: list[int]) -> int:
        if not card_ids:
            return 0
        marks = ",".join("?" * len(card_ids))
        cur = self.conn.execute(
            f"DELETE FROM flashcards WHERE id IN ({marks})", card_ids)
        self.conn.commit()
        return cur.rowcount

    def delete_document(self, filename: str) -> dict:
        """删文档：知识点、登记、由它生成的闪卡一起删。"""
        source = f"doc:{filename}"
        cards = self.conn.execute(
            "DELETE FROM flashcards WHERE source = ?", (source,)).rowcount
        chunks = self.conn.execute(
            "DELETE FROM memories WHERE source = ?", (source,)).rowcount
        self.conn.execute(
            "DELETE FROM documents WHERE filename = ?", (filename,))
        self.conn.commit()
        return {"chunks": chunks, "flashcards": cards}

    def rename_document(self, filename: str, new_name: str) -> bool:
        new_name = new_name.strip()
        if not new_name:
            return False
        self.conn.execute(
            "UPDATE documents SET filename = ? WHERE filename = ?",
            (new_name, filename))
        self.conn.execute(
            "UPDATE memories SET source = ? WHERE source = ?",
            (f"doc:{new_name}", f"doc:{filename}"))
        self.conn.execute(
            "UPDATE flashcards SET source = ? WHERE source = ?",
            (f"doc:{new_name}", f"doc:{filename}"))
        self.conn.execute(
            "UPDATE decks SET name = ? WHERE name = ?",
            (new_name, filename))
        self.conn.commit()
        return True

    def delete_flashcard(self, card_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM flashcards WHERE id = ?", (card_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def list_flashcards(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT f.*, a.title AS archive_title, d.name AS deck_name"
            " FROM flashcards f"
            " LEFT JOIN archives a ON a.id = f.archive_id"
            " LEFT JOIN decks d ON d.id = f.deck_id"
            " ORDER BY f.deck_id, f.id").fetchall()
        return [dict(r) for r in rows]

    def flashcard_stats(self, archive_id: int | None = None) -> dict:
        where, args = "", []
        if archive_id is not None:
            where, args = " WHERE archive_id = ?", [archive_id]
        total = self.conn.execute(
            f"SELECT COUNT(*) FROM flashcards{where}", args).fetchone()[0]
        due = self.conn.execute(
            f"SELECT COUNT(*) FROM flashcards{where}"
            + (" AND" if where else " WHERE") + " due <= ?",
            args + [_now()]).fetchone()[0]
        return {"total": total, "due": due}

    def flashcard_groups(self) -> list[dict]:
        """按对话（存档）分组的闪卡库：每组总数/待复习数。"""
        now = _now()
        groups = []
        for a in self.list_archives():
            stats = self.flashcard_stats(a["id"])
            groups.append({"archive_id": a["id"], "title": a["title"],
                           **stats})
        unfiled_total = self.conn.execute(
            "SELECT COUNT(*) FROM flashcards WHERE archive_id IS NULL"
        ).fetchone()[0]
        if unfiled_total:
            unfiled_due = self.conn.execute(
                "SELECT COUNT(*) FROM flashcards"
                " WHERE archive_id IS NULL AND due <= ?", (now,)
            ).fetchone()[0]
            groups.append({"archive_id": None, "title": "未归入对话",
                           "total": unfiled_total, "due": unfiled_due})
        return groups

    def list_flashcards_by_archive(self, archive_id) -> list[dict]:
        if archive_id is None:
            rows = self.conn.execute(
                "SELECT * FROM flashcards WHERE archive_id IS NULL"
                " ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM flashcards WHERE archive_id = ?"
                " ORDER BY id", (archive_id,)).fetchall()
        return [dict(r) for r in rows]

    def update_flashcard_content(self, card_id: int, question: str,
                                 answer: str) -> bool:
        cur = self.conn.execute(
            "UPDATE flashcards SET question = ?, answer = ? WHERE id = ?",
            (question.strip(), answer.strip(), card_id))
        self.conn.commit()
        return cur.rowcount > 0

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM documents ORDER BY id DESC"
        ).fetchall()
        docs = []
        seen = set()
        for r in rows:
            d = dict(r)
            if d["filename"] in seen:
                continue  # 同名文件只展示最新一版
            seen.add(d["filename"])
            chunks = self.document_chunks(d["filename"])
            d["summary"] = (chunks[0].content[:120] if chunks else "")
            d["active_chunks"] = sum(1 for c in chunks if c.status == "active")
            docs.append(d)
        return docs

    def document_chunks(self, filename: str) -> list[MemoryItem]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE source = ? ORDER BY key, version",
            (f"doc:{filename}",)).fetchall()
        return [MemoryItem(**dict(r)) for r in rows]

    def save(self, content: str, layer: str = "knowledge", source: str = "user",
             key: str | None = None) -> MemoryItem:
        return self.save_fact(content, layer=layer, source=source, key=key)["item"]

    def save_fact(self, content: str, layer: str = "knowledge", source: str = "user",
                  key: str | None = None) -> dict:
        """保存一条事实并做冲突裁决，返回决策记录。

        返回 {"action": created|superseded|duplicate, "item": MemoryItem,
              "superseded_id": int|None}
        无 key 时不裁决，直接新建（普通知识条目）。
        """
        content = (content or "").strip()
        if not content:
            raise ValueError("content 不能为空")
        if layer not in LAYERS:
            raise ValueError(f"layer 必须是 {LAYERS} 之一，收到 {layer!r}")
        raw_key = key
        key = normalize_key(key)
        if not self.adjudication:
            key = None
        canonicalized_from = None
        if key:
            # 前缀复用：新 key 与已有 active key 互为前缀时，
            # 视为同一件事，强制复用已有 key，让裁决能触发。
            existing = self.active_keys()
            if key not in existing:
                segs = key.split(".")
                candidates = [
                    k for k in existing
                    if k.split(".")[:len(segs)] == segs
                    or segs[:len(k.split("."))] == k.split(".")
                ]
                if candidates:
                    canonicalized_from = raw_key
                    key = min(candidates,
                              key=lambda k: abs(len(k.split(".")) - len(segs)))

        old = self.active_by_key(key) if key else None
        if old is not None and old.content == content:
            return {"action": "duplicate", "item": old, "superseded_id": None,
                    "canonicalized_from": canonicalized_from}

        if old:
            version = old.version + 1
        elif key:
            # 整批换代（如重新导入文档）后版本号接着历史走，不从 1 重来。
            row = self.conn.execute(
                "SELECT MAX(version) FROM memories WHERE key = ?", (key,)
            ).fetchone()
            version = (row[0] or 0) + 1
        else:
            version = 1
        cur = self.conn.execute(
            "INSERT INTO memories (layer, content, source, version, created_at,"
            " valid_from, key, archive_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (layer, content, source, version, _now(), _now(), key,
             self.archive_id),
        )
        new_id = cur.lastrowid
        if old is not None:
            self.conn.execute(
                "UPDATE memories SET status = 'superseded', superseded_by = ?,"
                " valid_to = ? WHERE id = ?",
                (new_id, _now(), old.id),
            )
        self.conn.commit()
        return {
            "action": "superseded" if old else "created",
            "item": self.get(new_id),
            "superseded_id": old.id if old else None,
            "canonicalized_from": canonicalized_from,
        }

    def active_keys(self) -> list[str]:
        """当前全部有效事实键（规范化复用与提示注入用）。"""
        rows = self.conn.execute(
            "SELECT DISTINCT key FROM memories"
            " WHERE status = 'active' AND key IS NOT NULL ORDER BY key"
        )
        return [r[0] for r in rows]

    def active_by_key(self, key: str | None) -> MemoryItem | None:
        if not key:
            return None
        row = self.conn.execute(
            "SELECT * FROM memories WHERE key = ? AND status = 'active'"
            " ORDER BY version DESC LIMIT 1",
            (key,),
        ).fetchone()
        return MemoryItem(**dict(row)) if row else None

    def history(self, key: str) -> list[MemoryItem]:
        """某事实键的全部版本（旧到新），含已失效条目。"""
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE key = ? ORDER BY version ASC", (key,)
        )
        return [MemoryItem(**dict(r)) for r in rows]

    def get(self, item_id: int) -> MemoryItem:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"记忆 {item_id} 不存在")
        return MemoryItem(**dict(row))

    def search(self, query: str, layer: str | None = None,
               limit: int = 10) -> list[MemoryItem]:
        """混合检索：关键词 + n-gram TF-IDF 语义，只查 active。"""
        if not (query or "").strip():
            raise ValueError("query 不能为空")
        from .retrieval import hybrid_rank

        items = self.active_facts()
        if layer:
            items = [m for m in items if m.layer == layer]
        return hybrid_rank(query, items, limit=limit)

    def log_event(self, type: str, payload: dict, session_id: str | None = None) -> int:
        import json

        cur = self.conn.execute(
            "INSERT INTO events (session_id, type, payload, created_at)"
            " VALUES (?, ?, ?, ?)",
            (session_id, type, json.dumps(payload, ensure_ascii=False), _now()),
        )
        self.conn.commit()
        return cur.lastrowid

    def list_events(self, session_id: str | None = None,
                    limit: int = 200) -> list[dict]:
        import json

        sql = "SELECT * FROM events"
        params: list = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY id ASC LIMIT ?"
        params.append(limit)
        return [
            {"id": r["id"], "session_id": r["session_id"], "type": r["type"],
             "payload": json.loads(r["payload"]), "created_at": r["created_at"]}
            for r in self.conn.execute(sql, params)
        ]

    def active_facts(self) -> list[MemoryItem]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE status = 'active' ORDER BY id ASC"
        )
        return [MemoryItem(**dict(r)) for r in rows]

    def list_recent(self, limit: int = 20) -> list[MemoryItem]:
        rows = self.conn.execute(
            "SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [MemoryItem(**dict(r)) for r in rows]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
