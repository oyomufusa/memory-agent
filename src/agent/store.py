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


def _now_dt():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def _parse_dt(text: str):
    from datetime import datetime, timezone
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return datetime.now(timezone.utc)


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
    importance: float = 0.5  # 重要性 0-1，检索排序权重
    access_count: int = 0  # 被检索命中次数，强化信号
    last_accessed: str | None = None


class MemoryStore:
    def __init__(self, db_path: str | Path = "data/memory.db",
                 adjudication: bool = True,
                 mask_timestamps: bool = False):
        # mask_timestamps 仅评测消融用：搜索结果不给模型时间戳/版本，
        # 保证开/关裁决两组唯一差别是旧事实是否失效。
        self.mask_timestamps = mask_timestamps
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
        for idx, cols in (("idx_memories_status", "status, layer"),
                          ("idx_memories_archive", "archive_id, status"),
                          ("idx_memories_source", "source, status")):
            try:
                self.conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {idx} "
                    f"ON memories({cols})")
            except Exception:  # noqa: BLE001 - 旧库缺列时跳过
                pass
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
                imported_at TEXT NOT NULL,
                archive_id INTEGER
            )
            """)
        dcols = {r[1] for r in self.conn.execute(
            "PRAGMA table_info(documents)")}
        if "archive_id" not in dcols:
            self.conn.execute(
                "ALTER TABLE documents ADD COLUMN archive_id INTEGER")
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
        acols = {r[1] for r in self.conn.execute("PRAGMA table_info(archives)")}
        tcols = {r[1] for r in self.conn.execute("PRAGMA table_info(tasks)")}
        if tcols and "alarm" not in tcols:
            self.conn.execute(
                "ALTER TABLE tasks ADD COLUMN alarm INTEGER DEFAULT 1")
        if tcols and "alarm_at" not in tcols:
            self.conn.execute(
                "ALTER TABLE tasks ADD COLUMN alarm_at TEXT")
            self.conn.execute(
                "ALTER TABLE tasks ADD COLUMN alarm_text TEXT")
        if "pinned" not in acols:
            self.conn.execute(
                "ALTER TABLE archives ADD COLUMN pinned INTEGER DEFAULT 0")
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(memories)")}
        if "archive_id" not in cols:
            self.conn.execute(
                "ALTER TABLE memories ADD COLUMN archive_id INTEGER")
        for col, ddl in (
                ("importance", "REAL DEFAULT 0.5"),
                ("access_count", "INTEGER DEFAULT 0"),
                ("last_accessed", "TEXT")):
            if col not in cols:
                self.conn.execute(
                    f"ALTER TABLE memories ADD COLUMN {col} {ddl}")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            " memory_id INTEGER PRIMARY KEY, vector BLOB NOT NULL,"
            " model TEXT, created_at TEXT)")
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
                done_at TEXT,
                alarm INTEGER DEFAULT 1,
                alarm_at TEXT,
                alarm_text TEXT
            )
            """)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS marks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                archive_id INTEGER,
                filename TEXT NOT NULL,
                text TEXT NOT NULL,
                color TEXT DEFAULT 'yellow',
                created_at TEXT NOT NULL
            )
            """)
        mcols = {r[1] for r in self.conn.execute("PRAGMA table_info(marks)")}
        if "color" not in mcols:
            self.conn.execute(
                "ALTER TABLE marks ADD COLUMN color TEXT DEFAULT 'yellow'")
        if "page" not in mcols:
            self.conn.execute("ALTER TABLE marks ADD COLUMN page INTEGER")
        if "rects" not in mcols:
            self.conn.execute("ALTER TABLE marks ADD COLUMN rects TEXT")
        if "kind" not in mcols:
            self.conn.execute(
                "ALTER TABLE marks ADD COLUMN kind TEXT DEFAULT 'text'")
        if "image" not in mcols:
            self.conn.execute(
                "ALTER TABLE marks ADD COLUMN image TEXT")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mindmaps (
                archive_id INTEGER PRIMARY KEY,
                data TEXT NOT NULL,
                generated_at TEXT NOT NULL
            )
            """)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS doc_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                archive_id INTEGER,
                source_file TEXT NOT NULL,
                target_file TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE(archive_id, source_file, target_file)
            )
            """)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS graphs (
                archive_id INTEGER PRIMARY KEY,
                data TEXT NOT NULL,
                generated_at TEXT NOT NULL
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
            "SELECT * FROM archives ORDER BY pinned DESC, updated_at DESC, id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_archive(self, archive_id: int,
                       cascade: str = "none") -> dict:
        """删存档。cascade: none 只删对话记忆保留；memories 连记忆/图谱；
        all 再连文档与闪卡一起清空。"""
        removed = {"memories": 0, "documents": 0, "flashcards": 0}
        doc_sources = [r[0] for r in self.conn.execute(
            "SELECT DISTINCT source FROM memories "
            "WHERE archive_id = ? AND source LIKE 'doc:%'",
            (archive_id,)).fetchall()]
        if cascade in ("memories", "all"):
            cur = self.conn.execute(
                "DELETE FROM memories WHERE archive_id = ?", (archive_id,))
            removed["memories"] = cur.rowcount
            # 图谱/脑图/文档关系/标注跟随对话一起删，不留孤儿条目
            for table in ("graphs", "mindmaps", "doc_edges", "marks"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE archive_id = ?",
                    (archive_id,))
        else:
            self.conn.execute(
                "UPDATE memories SET archive_id = NULL WHERE archive_id = ?",
                (archive_id,))
            self.conn.execute(
                "UPDATE documents SET archive_id = NULL WHERE archive_id = ?",
                (archive_id,))
        if cascade == "all":
            cur = self.conn.execute(
                "DELETE FROM flashcards WHERE archive_id = ?", (archive_id,))
            removed["flashcards"] = cur.rowcount
            # 文档块已随 memories 删除，清理注册表里无块的文档
            removed["document_files"] = [r[0] for r in self.conn.execute(
                "SELECT DISTINCT filename FROM documents"
                " WHERE archive_id = ?", (archive_id,)).fetchall()]
            self.conn.execute(
                "DELETE FROM documents WHERE archive_id = ?", (archive_id,))
            for src in doc_sources:
                name = src[4:]
                left = self.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE source = ?",
                    (src,)).fetchone()[0]
                if left == 0:
                    self.conn.execute(
                        "DELETE FROM documents WHERE filename = ?", (name,))
                    removed["documents"] += 1
        self.conn.execute(
            "DELETE FROM messages WHERE archive_id = ?", (archive_id,))
        cur = self.conn.execute(
            "DELETE FROM archives WHERE id = ?", (archive_id,))
        self.conn.commit()
        return {"deleted": cur.rowcount > 0, **removed}

    def update_archive(self, archive_id: int, title: str | None = None,
                       summary: str | None = None,
                       tags: str | None = None,
                       pinned: int | None = None) -> None:
        fields, values = [], []
        for name, val in (("title", title), ("summary", summary),
                          ("tags", tags), ("pinned", pinned)):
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

    def truncate_messages(self, archive_id: int, from_id: int) -> int:
        cur = self.conn.execute(
            "DELETE FROM messages WHERE archive_id = ? AND id >= ?",
            (archive_id, from_id))
        self.conn.commit()
        return cur.rowcount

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
                     chunks: int, archive_id: int | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO documents (filename, sha256, size, chunks,"
            " imported_at, archive_id) VALUES (?, ?, ?, ?, ?, ?)",
            (filename, sha256, size, chunks, _now(), archive_id),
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

    def save_graph(self, archive_id: int, data: dict) -> None:
        import json as _json
        self.conn.execute(
            "INSERT INTO graphs (archive_id, data, generated_at)"
            " VALUES (?, ?, ?)"
            " ON CONFLICT(archive_id) DO UPDATE SET data = excluded.data,"
            " generated_at = excluded.generated_at",
            (archive_id, _json.dumps(data, ensure_ascii=False), _now()))
        self.conn.commit()

    def load_graph(self, archive_id: int) -> dict | None:
        import json as _json
        row = self.conn.execute(
            "SELECT data, generated_at FROM graphs WHERE archive_id = ?",
            (archive_id,)).fetchone()
        if not row:
            return None
        data = _json.loads(row[0])
        data["generated_at"] = row[1]
        return data

    def add_mark(self, filename: str, text: str,
                 archive_id: int | None = None,
                 color: str = "yellow", page: int | None = None,
                 rects: str | None = None, kind: str = "text",
                 image: str | None = None) -> dict:
        cur = self.conn.execute(
            "INSERT INTO marks (archive_id, filename, text, color, page,"
            " rects, kind, image, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (archive_id, filename, text.strip(), color or "yellow",
             page, rects, kind or "text", image, _now()))
        self.conn.commit()
        return {"id": cur.lastrowid, "filename": filename,
                "text": text.strip(), "archive_id": archive_id,
                "color": color or "yellow", "page": page, "rects": rects,
                "kind": kind or "text", "image": image}

    def get_mark(self, mark_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM marks WHERE id = ?", (mark_id,)).fetchone()
        return dict(row) if row else None

    def list_marks(self, archive_id: int | None = None) -> list[dict]:
        if archive_id is None:
            rows = self.conn.execute(
                "SELECT * FROM marks ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM marks WHERE archive_id = ? OR archive_id"
                " IS NULL ORDER BY id", (archive_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_mark(self, mark_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM marks WHERE id = ?", (mark_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def _archive_documents(self, archive_id: int) -> list[dict]:
        """属于某对话（项目）的文档：登记表优先，旧数据从知识点反推。"""
        docs = [d for d in self.list_documents()
                if d.get("archive_id") == archive_id]
        return docs

    def project_overview(self, archive_id: int) -> dict | None:
        archive = self.get_archive(archive_id)
        if not archive:
            return None
        docs = self._archive_documents(archive_id)
        marks = self.list_marks(archive_id)
        marks = [m for m in marks if m.get("archive_id") == archive_id]
        mems = [m for m in self.active_facts()
                if m.archive_id == archive_id
                and not (m.key or "").startswith("doc.")]
        fc = self.flashcard_stats(archive_id)
        messages = self.conn.execute(
            "SELECT COUNT(*) FROM messages WHERE archive_id = ?",
            (archive_id,)).fetchone()[0]
        return {
            "archive": archive,
            "documents": [{
                "filename": d["filename"],
                "active_chunks": d["active_chunks"],
                "imported_at": d.get("imported_at"),
                "summary": d.get("summary", ""),
            } for d in docs],
            "counts": {
                "documents": len(docs),
                "chunks": sum(d["active_chunks"] for d in docs),
                "marks": len(marks),
                "memories": len(mems),
                "flashcards": fc["total"],
                "flashcards_due": fc["due"],
                "messages": messages,
            },
            "marks": marks,
            "recent_memories": [
                {"id": m.id, "content": m.content[:160], "layer": m.layer}
                for m in mems[-5:]][::-1],
        }

    def _doc_sections(self, filename: str) -> list[dict]:
        """文档的章节结构：按知识点标题分组计数。"""
        import re as _re
        counts: dict[str, int] = {}
        order: list[str] = []
        for c in self.document_chunks(filename):
            if c.status != "active":
                continue
            m = _re.match(r"【([^】]{1,60})】", c.content)
            title = m.group(1) if m else "正文"
            if title not in counts:
                counts[title] = 0
                order.append(title)
            counts[title] += 1
        return [{"name": t, "kind": "section", "ref": filename,
                 "count": counts[t], "children": []} for t in order]

    def build_mindmap(self, archive_id: int,
                      themes: list[dict] | None = None) -> dict | None:
        """项目脑图树：项目→（主题→）文档→章节，另挂标注分支。"""
        archive = self.get_archive(archive_id)
        if not archive:
            return None
        docs = self._archive_documents(archive_id)

        def doc_node(d):
            return {"name": d["filename"], "kind": "doc",
                    "ref": d["filename"], "count": d["active_chunks"],
                    "children": self._doc_sections(d["filename"])}

        if themes:
            by_name = {d["filename"]: d for d in docs}
            used = set()
            branches = []
            for t in themes:
                children = []
                for name in t.get("docs", []):
                    if name in by_name and name not in used:
                        used.add(name)
                        children.append(doc_node(by_name[name]))
                if children:
                    branches.append({"name": t.get("theme", "主题"),
                                     "kind": "theme", "children": children})
            rest = [doc_node(d) for d in docs if d["filename"] not in used]
            if rest:
                branches.append({"name": "其他资料", "kind": "theme",
                                 "children": rest})
        else:
            branches = [{"name": "项目文档", "kind": "branch",
                         "children": [doc_node(d) for d in docs]}] if docs                 else []
        marks = [m for m in self.list_marks(archive_id)
                 if m.get("archive_id") == archive_id]
        if marks:
            branches.append({
                "name": "我的标注", "kind": "branch",
                "children": [{"name": m["text"][:40], "kind": "mark",
                              "ref": m["filename"],
                              "color": m.get("color") or "yellow",
                              "children": []} for m in marks]})
        fc = self.flashcard_stats(archive_id)
        if fc["total"]:
            branches.append({
                "name": f"闪卡 {fc['total']} 张（待复习 {fc['due']}）",
                "kind": "branch", "children": []})
        return {"name": archive["title"], "kind": "root",
                "children": branches}

    def save_mindmap(self, archive_id: int, tree: dict) -> None:
        import json as _json
        self.conn.execute(
            "INSERT OR REPLACE INTO mindmaps (archive_id, data, generated_at)"
            " VALUES (?, ?, ?)",
            (archive_id, _json.dumps(tree, ensure_ascii=False), _now()))
        self.conn.commit()

    def load_mindmap(self, archive_id: int) -> dict | None:
        import json as _json
        row = self.conn.execute(
            "SELECT data, generated_at FROM mindmaps WHERE archive_id = ?",
            (archive_id,)).fetchone()
        if not row:
            return None
        return {"tree": _json.loads(row[0]), "generated_at": row[1]}

    def doc_graph(self, archive_id: int) -> dict:
        """文档关系图：节点=项目内文档，边=自动共享关键词 + 用户手动联系。"""
        from .keywords import extract_keywords

        docs = self._archive_documents(archive_id)
        nodes = []
        kw_by_file = {}
        for d in docs:
            chunks = [c for c in self.document_chunks(d["filename"])
                      if c.status == "active"]
            text = " ".join(c.content for c in chunks)[:20000]
            kw_by_file[d["filename"]] = set(extract_keywords(text, 14))
            nodes.append({"id": d["filename"], "label": d["filename"],
                          "chunks": d["active_chunks"],
                          "keywords": sorted(kw_by_file[d["filename"]])[:8]})
        auto = []
        for i, a in enumerate(docs):
            for b in docs[i + 1:]:
                shared = kw_by_file[a["filename"]] & kw_by_file[b["filename"]]
                if len(shared) >= 2:
                    auto.append({
                        "source": a["filename"], "target": b["filename"],
                        "kind": "auto", "weight": len(shared),
                        "label": "共享：" + "/".join(sorted(shared)[:3])})
        auto.sort(key=lambda e: -e["weight"])
        user = [dict(r) for r in self.conn.execute(
            "SELECT * FROM doc_edges WHERE archive_id = ? ORDER BY id",
            (archive_id,)).fetchall()]
        edges = auto[:60] + [{
            "id": e["id"], "source": e["source_file"],
            "target": e["target_file"], "kind": "user",
            "label": e["label"] or "手动联系"} for e in user]
        return {"nodes": nodes, "edges": edges}

    def add_doc_edge(self, archive_id: int, source: str, target: str,
                     label: str = "") -> dict:
        if source == target:
            return {"error": "不能和自己建联系"}
        cur = self.conn.execute(
            "INSERT OR REPLACE INTO doc_edges"
            " (archive_id, source_file, target_file, label, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (archive_id, source, target, label.strip(), _now()))
        self.conn.commit()
        return {"id": cur.lastrowid}

    def delete_doc_edge(self, edge_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM doc_edges WHERE id = ?", (edge_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def list_graphs(self) -> list[dict]:
        import json as _json
        # 清理旧版本删对话时遗留的孤儿图谱
        self.conn.execute(
            "DELETE FROM graphs WHERE archive_id NOT IN"
            " (SELECT id FROM archives)")
        self.conn.commit()
        rows = self.conn.execute(
            "SELECT g.archive_id, g.data, g.generated_at, a.title"
            " FROM graphs g LEFT JOIN archives a ON a.id = g.archive_id"
            " ORDER BY g.generated_at DESC").fetchall()
        out = []
        for archive_id, data, generated_at, title in rows:
            nodes = _json.loads(data).get("nodes", [])
            out.append({"archive_id": archive_id,
                        "title": title or "已删除的对话",
                        "generated_at": generated_at,
                        "nodes": len(nodes)})
        return out

    def delete_graph(self, archive_id: int) -> bool:
        cur = self.conn.execute(
            "DELETE FROM graphs WHERE archive_id = ?", (archive_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def graph_data(self, limit: int = 60,
                   archive_id: int | None = None,
                   filename: str | None = None) -> dict:
        """知识图谱：节点=有效记忆/文档，边=同存档/同键前缀/共享关键词。
        filename 给定时只画这一篇文档内部的知识点图谱。"""
        from .keywords import extract_keywords

        # 事务/待办不进知识图谱，只放知识与偏好
        pool = [m for m in self.active_facts() if m.layer != "task"]
        if archive_id is not None:
            pool = [m for m in pool if m.archive_id == archive_id]
        if filename:
            pool = [m for m in pool if m.source == f"doc:{filename}"]
            limit = max(limit, 48)
        facts = [m for m in pool if not (m.key or "").startswith("doc.")]
        docs = [m for m in pool if (m.key or "").startswith("doc.")]
        # 文档知识点太多时按文档采样，避免图谱被单篇淹没
        sampled, per_doc = [], {}
        for m in docs:
            per_doc.setdefault(m.source, []).append(m)
        for group in per_doc.values():
            if filename:
                step = max(1, len(group) // 40)
                sampled.extend(group[::step][:40])
            else:
                sampled.extend(group[:8])
        items = (facts + sampled)[:limit]
        nodes = [{"id": m.id, "label": m.content[:24],
                  "content": m.content, "key": m.key, "source": m.source,
                  "layer": m.layer, "archive_id": m.archive_id}
                 for m in items]
        marks = self.list_marks(archive_id)
        if filename:
            marks = [m for m in marks if m["filename"] == filename]
        for mark in marks:
            nodes.append({"id": f"mark-{mark['id']}",
                          "label": "📌 " + mark["text"][:20],
                          "content": mark["text"], "key": None,
                          "source": "doc:" + mark["filename"],
                          "layer": "标记", "archive_id": archive_id})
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

    def graph_path(self, from_query: str, to_query: str,
                   archive_id: int | None = None,
                   max_hops: int = 4) -> dict:
        """多跳推理：两个概念在知识图谱中的最短关联路径（BFS）。

        节点按查询词子串匹配（取第一个命中），边沿用 graph_data 的
        同存档/同主题/共享关键词关系。返回路径节点与每跳的关联理由，
        答辩可讲“多跳关联推理”而非只画图。
        """
        from collections import deque

        data = self.graph_data(limit=300, archive_id=archive_id)
        nodes = {n["id"]: n for n in data["nodes"]}

        def find(q: str):
            q = (q or "").strip().lower()
            if not q:
                return None
            for n in data["nodes"]:
                if q in (n["content"] or "").lower() or \
                        q in (n.get("key") or "").lower():
                    return n["id"]
            return None

        start, goal = find(from_query), find(to_query)
        if start is None or goal is None:
            return {"found": False,
                    "error": "没找到对应节点，换个更具体的词试试"}
        adj: dict = {}
        for e in data["edges"]:
            adj.setdefault(e["source"], []).append(
                (e["target"], e["label"]))
            adj.setdefault(e["target"], []).append(
                (e["source"], e["label"]))
        prev = {start: None}
        queue = deque([(start, 0)])
        while queue:
            cur, hops = queue.popleft()
            if cur == goal:
                break
            if hops >= max_hops:
                continue
            for nxt, label in adj.get(cur, []):
                if nxt not in prev:
                    prev[nxt] = (cur, label)
                    queue.append((nxt, hops + 1))
        if goal not in prev:
            return {"found": False,
                    "error": f"{max_hops} 跳内没有关联路径"}
        path, cur = [], goal
        while cur is not None:
            entry = prev[cur]
            path.append({"node": nodes[cur],
                         "via": entry[1] if entry else None})
            cur = entry[0] if entry else None
        path.reverse()
        return {"found": True, "hops": len(path) - 1, "path": path}

    # ---------- 事务（待办） ----------
    def add_task(self, title: str, due: str | None = None) -> dict:
        row = self.conn.execute(
            "SELECT id FROM tasks WHERE title = ? AND due IS ? AND done = 0",
            (title.strip(), due)).fetchone()
        if row:
            return {"id": row[0], "title": title.strip(), "due": due,
                    "done": 0, "duplicate": True}
        alarm_at = due if due and ":" in due else None
        cur = self.conn.execute(
            "INSERT INTO tasks (title, due, created_at, alarm_at)"
            " VALUES (?, ?, ?, ?)",
            (title.strip(), due, _now(), alarm_at))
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

    def set_task_alarm(self, task_id: int, alarm_at: str | None,
                       alarm_text: str | None = None) -> bool:
        cur = self.conn.execute(
            "UPDATE tasks SET alarm_at = ?, alarm_text = ?,"
            " alarm = ? WHERE id = ?",
            (alarm_at, alarm_text, 1 if alarm_at else 0, task_id))
        self.conn.commit()
        return cur.rowcount > 0

    def complete_task(self, task_id: int) -> bool:
        cur = self.conn.execute(
            "UPDATE tasks SET done = 1, done_at = ? WHERE id = ?",
            (_now(), task_id))
        self.conn.commit()
        return cur.rowcount > 0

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

    def get_translation(self, text: str, target: str) -> str | None:
        import hashlib
        key = hashlib.sha256(f"{target}\n{text}".encode()).hexdigest()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS translations"
            " (key TEXT PRIMARY KEY, result TEXT, created_at TEXT)")
        row = self.conn.execute(
            "SELECT result FROM translations WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def save_translation(self, text: str, target: str, result: str) -> None:
        import hashlib
        key = hashlib.sha256(f"{target}\n{text}".encode()).hexdigest()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS translations"
            " (key TEXT PRIMARY KEY, result TEXT, created_at TEXT)")
        self.conn.execute(
            "INSERT OR REPLACE INTO translations VALUES (?,?,?)",
            (key, result, _now()))
        self.conn.commit()

    def delete_flashcard_group(self, archive_id) -> int:
        """删整个对话闪卡库（archive_id 为 None 时删未归入对话的）。"""
        if archive_id is None:
            cur = self.conn.execute(
                "DELETE FROM flashcards WHERE archive_id IS NULL")
        else:
            cur = self.conn.execute(
                "DELETE FROM flashcards WHERE archive_id = ?", (archive_id,))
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
        self.conn.execute(
            "UPDATE marks SET filename = ? WHERE filename = ?",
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
            if stats["total"] == 0:
                continue  # 没生成过闪卡的对话不显示闪卡库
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
            if not d.get("archive_id"):
                # 旧数据没登记所属对话，从知识点反推。
                d["archive_id"] = next(
                    (c.archive_id for c in chunks if c.archive_id), None)
            d["archive_title"] = None
            if d.get("archive_id"):
                row = self.conn.execute(
                    "SELECT title FROM archives WHERE id = ?",
                    (d["archive_id"],)).fetchone()
                d["archive_title"] = row[0] if row else None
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
        importance = {"preference": 0.8, "task": 0.7,
                      "knowledge": 0.5, "session": 0.3}.get(layer, 0.5)
        if (key or "").startswith("doc."):
            importance = 0.4
        cur = self.conn.execute(
            "INSERT INTO memories (layer, content, source, version, created_at,"
            " valid_from, key, archive_id, importance)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (layer, content, source, version, _now(), _now(), key,
             self.archive_id, importance),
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
        """三路融合检索：向量语义 + n-gram/关键词 + 重要性×新鲜度。

        向量路需配置 embedding（见 embeddings.py），未配置自动跳过。
        命中会强化记忆（access_count+1），长期未用自然沉底。
        """
        if not (query or "").strip():
            raise ValueError("query 不能为空")
        from .retrieval import hybrid_rank

        items = self.active_facts()
        if layer:
            items = [m for m in items if m.layer == layer]
        ranked = hybrid_rank(query, items, limit=max(limit * 3, 30))
        scores = {m.id: 1.0 - i / max(len(ranked), 1)
                  for i, m in enumerate(ranked)}
        # 向量路
        try:
            from .embeddings import cosine, embed_texts, unpack
            qvec = embed_texts([query])
            if qvec:
                rows = self.conn.execute(
                    "SELECT memory_id, vector FROM embeddings").fetchall()
                by_id = {m.id: m for m in items}
                for mid, blob in rows:
                    if mid in by_id:
                        sim = cosine(qvec[0], unpack(blob))
                        if sim > 0.35:
                            scores[mid] = scores.get(mid, 0) + sim * 1.5
        except Exception:  # noqa: BLE001 - 向量失败不拖垮检索
            pass
        by_id = {m.id: m for m in items}
        now = _now_dt()
        final = []
        for mid, base in scores.items():
            m = by_id[mid]
            age_days = max((now - _parse_dt(m.created_at)).days, 0)
            freshness = 0.5 ** (age_days / 180)  # 半衰期 180 天
            boost = (0.75 + 0.5 * (m.importance or 0.5)
                     + min(m.access_count or 0, 10) * 0.02)
            final.append((base * boost * (0.7 + 0.3 * freshness), m))
        final.sort(key=lambda x: -x[0])
        hits = [m for _, m in final[:limit]]
        if hits:
            self.conn.executemany(
                "UPDATE memories SET access_count = access_count + 1,"
                " last_accessed = ? WHERE id = ?",
                [(_now(), m.id) for m in hits])
            self.conn.commit()
        return hits

    # ---------- 向量与整理 ----------
    def embedding_status(self) -> dict:
        total = self.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE status='active'"
        ).fetchone()[0]
        done = self.conn.execute(
            "SELECT COUNT(*) FROM embeddings e JOIN memories m"
            " ON e.memory_id = m.id WHERE m.status='active'").fetchone()[0]
        return {"active": total, "embedded": done}

    def backfill_embeddings(self, batch: int = 32) -> dict:
        from .embeddings import embed_config, embed_texts, pack
        cfg = embed_config()
        if not cfg:
            return {"error": "未配置 embedding：先切换到硅基流动预设并填 Key，"
                             "或在 .env 设 EMBED_API_KEY"}
        rows = self.conn.execute(
            "SELECT m.id, m.content FROM memories m"
            " LEFT JOIN embeddings e ON e.memory_id = m.id"
            " WHERE m.status='active' AND e.memory_id IS NULL").fetchall()
        done = 0
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            vecs = embed_texts([r[1][:2000] for r in chunk])
            if not vecs:
                break
            self.conn.executemany(
                "INSERT OR REPLACE INTO embeddings"
                " (memory_id, vector, model, created_at) VALUES (?, ?, ?, ?)",
                [(r[0], pack(v), cfg[2], _now())
                 for r, v in zip(chunk, vecs)])
            self.conn.commit()
            done += len(chunk)
        return {"embedded": done, **self.embedding_status()}

    def clean_repeated_prefixes(self) -> dict:
        """同文档块共享的页眉前缀（如【65 1.89…】）自动剥掉；
        内容完全相同的条目自动合并（保留最早一条）。"""
        from collections import defaultdict
        by_source: dict = defaultdict(list)
        for m in self.active_facts():
            if (m.key or "").startswith("doc."):
                by_source[m.source].append(m)
        cleaned = 0
        for items in by_source.values():
            if len(items) < 3:
                continue
            prefix = items[0].content
            for m in items[1:]:
                i = 0
                while (i < min(len(prefix), len(m.content))
                       and prefix[i] == m.content[i]):
                    i += 1
                prefix = prefix[:i]
                if len(prefix) < 8:
                    break
            if len(prefix) >= 8:
                for m in items:
                    new = m.content[len(prefix):].lstrip()
                    if new and new != m.content:
                        self.conn.execute(
                            "UPDATE memories SET content = ? WHERE id = ?",
                            (new, m.id))
                        cleaned += 1
        seen: dict = {}
        merged = 0
        for m in self.active_facts():
            norm = "".join(m.content.split())
            if norm in seen:
                self.conn.execute(
                    "UPDATE memories SET status = 'superseded',"
                    " superseded_by = ?, valid_to = ? WHERE id = ?",
                    (seen[norm], _now(), m.id))
                merged += 1
            else:
                seen[norm] = m.id
        self.conn.commit()
        return {"cleaned": cleaned, "merged": merged}

    def consolidation_groups(self, threshold: float = 0.72) -> list[list]:
        """找可合并的近似重复记忆组（同层、字符集重叠高、非文档块）。"""
        items = [m for m in self.active_facts()
                 if not (m.key or "").startswith("doc.")]
        used, groups = set(), []
        for i, a in enumerate(items):
            if a.id in used:
                continue
            group = [a]
            sa = set(a.content)
            for b in items[i + 1:]:
                if b.id in used or b.layer != a.layer:
                    continue
                sb = set(b.content)
                overlap = len(sa & sb) / max(len(sa | sb), 1)
                if overlap >= threshold and a.content != b.content:
                    group.append(b)
            if len(group) > 1:
                groups.append(group)
                used.update(m.id for m in group)
        return groups

    def apply_consolidation(self, merged_texts: list[tuple]) -> dict:
        """merged_texts: [(group_ids, merged_content)]，合并版替代整组。"""
        merged = 0
        for ids, text in merged_texts:
            first = self.get(ids[0])
            if not first or not text.strip():
                continue
            self.archive_id = first.archive_id
            decision = self.save_fact(text.strip(), layer=first.layer,
                                      source="consolidation",
                                      key=first.key)
            new_id = decision["item"].id
            for mid in ids:
                if mid != new_id:
                    self.conn.execute(
                        "UPDATE memories SET status='superseded',"
                        " superseded_by=?, valid_to=? WHERE id=? AND"
                        " status='active'", (new_id, _now(), mid))
            self.conn.commit()
            merged += 1
        return {"merged_groups": merged}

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
