"""文档导入：PDF / Word / txt / md 解析 -> 拆知识点 -> 存档知识层。

拆分策略（规则版，不调模型）：按标题分节，节内按段落累积成
约 800 字的知识点；超长段落按句子硬切。每个知识点带来源文件
与所属标题，key 为 doc.<文件名>.<序号>，重新导入同名文件时
旧知识点整批失效、新版生效，历史可查。
Word 用标准库解析（docx 本质是 zip+XML），零依赖；
PDF 解析依赖 pypdf，缺失时给出明确报错，不影响其余功能。
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from .store import MemoryStore

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx", ".csv", ".log"}
MAX_CHUNK = 800
MIN_CHUNK = 120

_HEADING = re.compile(
    r"^(#{1,6}\s+.*|第[一二三四五六七八九十\d]+[章节部分].{0,40}|"
    r"\d+(\.\d+){0,3}[\s、.．]\S.{0,50})$"
)


class IngestError(Exception):
    pass


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise IngestError(
            f"不支持的文件类型 {ext or '(无扩展名)'}，支持：{sorted(SUPPORTED)}"
        )
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise IngestError("解析 PDF 需要 pypdf：pip install -r requirements.txt")
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        text = "\n\n".join(pages)
        if not text.strip():
            raise IngestError("PDF 里没提取到文字（可能是扫描版，需要 OCR，暂不支持）")
        return text
    if ext == ".docx":
        return _docx_text(data)
    # txt/md/csv/log：按 utf-8 读，失败退 gb18030（中文 Windows 常见编码）
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise IngestError("文本解码失败，不是 utf-8/gb18030 编码")


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(data: bytes) -> str:
    """标准库解析 docx：解 zip 读 word/document.xml，取段落/标题/表格。"""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError):
        raise IngestError("不是有效的 .docx 文件（旧版 .doc 请先另存为 .docx）")
    root = ElementTree.fromstring(xml)
    lines: list[str] = []

    def para_text(p) -> str:
        return "".join(t.text or "" for t in p.iter(f"{_W}t")).strip()

    body = root.find(f"{_W}body")
    for child in body if body is not None else []:
        if child.tag == f"{_W}p":
            text = para_text(child)
            if not text:
                continue
            style = child.find(f"{_W}pPr/{_W}pStyle")
            style_id = style.get(f"{_W}val", "") if style is not None else ""
            if style_id.lower().startswith(("heading", "title")):
                lines.append("# " + text)
            else:
                lines.append(text)
        elif child.tag == f"{_W}tbl":
            for row in child.findall(f"{_W}tr"):
                cells = [para_text(c) for c in row.findall(f"{_W}tc")]
                lines.append(" | ".join(cells))
    return "\n\n".join(lines)


def split_knowledge_points(text: str) -> list[dict]:
    """把全文拆成知识点：[{title, content}]。"""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _HEADING.match(line) and len(line) <= 60:
            sections.append((line.lstrip("# ").strip(), []))
        else:
            sections[-1][1].append(line)

    points: list[dict] = []
    for title, paras in sections:
        buf = ""
        for para in paras:
            for piece in _hard_split(para):
                if buf and len(buf) + len(piece) > MAX_CHUNK:
                    points.append({"title": title, "content": buf})
                    buf = piece
                else:
                    buf = f"{buf}\n{piece}" if buf else piece
        if buf:
            if points and len(buf) < MIN_CHUNK and points[-1]["title"] == title:
                points[-1]["content"] += "\n" + buf
            else:
                points.append({"title": title, "content": buf})
    return [p for p in points if p["content"].strip()]


def _hard_split(para: str) -> list[str]:
    if len(para) <= MAX_CHUNK:
        return [para]
    pieces, buf = [], ""
    for sent in re.split(r"(?<=[。！？.!?；;])", para):
        if buf and len(buf) + len(sent) > MAX_CHUNK:
            pieces.append(buf)
            buf = sent
        else:
            buf += sent
    if buf:
        pieces.append(buf)
    return pieces


def _slug(filename: str) -> str:
    stem = Path(filename).stem.lower()
    # key 规范化会把 -/_ 等分隔符变成点，slug 里不能留分隔符。
    slug = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", stem)
    return slug or "doc"


def import_document(store: MemoryStore, filename: str, data: bytes,
                    archive_id: int | None = None) -> dict:
    """导入一个文件：解析、拆知识点、整批换代存档，返回导入报告。"""
    store.archive_id = archive_id
    text = extract_text(filename, data)
    points = split_knowledge_points(text)
    if not points:
        raise IngestError("文件里没有可拆分的内容")
    slug = _slug(filename)
    replaced = store.supersede_prefix(f"doc.{slug}.")
    for i, p in enumerate(points, 1):
        content = f"【{p['title']}】{p['content']}" if p["title"] else p["content"]
        store.save_fact(content, layer="knowledge", source=f"doc:{filename}",
                        key=f"doc.{slug}.{i:03d}")
    sha = hashlib.sha256(data).hexdigest()
    doc_id = store.add_document(filename, sha, len(data), len(points), archive_id=archive_id)
    store.log_event("document_imported", {
        "filename": filename, "chunks": len(points), "replaced": replaced,
    })
    return {"document_id": doc_id, "filename": filename,
            "chunks": len(points), "replaced": replaced,
            "titles": [p["title"] for p in points if p["title"]][:20]}
