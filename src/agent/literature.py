"""文献检索：知网/谷歌学术一键跳转 + Crossref/Semantic Scholar 真检索。

知网和谷歌学术没有公开 API 且反爬严格，不做抓取：给预填关键词的
官方搜索链接，用户在浏览器里用学校账号看全文。站内检索走 Crossref
（免费无 key）和 Semantic Scholar（限速时自动跳过），结果可一键
导入文档库（标题/作者/年份/摘要/DOI 拆知识点存档）。
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from .model import _OPENER

UA = {"User-Agent": "memory-agent/1.0 (graduation project)"}


def external_links(query: str) -> dict:
    q = urllib.parse.quote(query)
    return {
        "cnki": ("https://kns.cnki.net/kns8s/defaultresult/index"
                 f"?crossids=YSTT4HG0%2CLSTPFY1C%2CJUP3MUPD%2CMPMFIG1A"
                 f"%2CWQ0UVIAA%2CBLZOG7CK%2CPWFIRAGL%2CEMRPGLPA"
                 f"&korder=SU&kw={q}"),
        "scholar": f"https://scholar.google.com/scholar?q={q}",
        "scholar_cn": f"https://scholar.google.com/scholar?hl=zh-CN&q={q}",
    }


def _get_json(url: str, timeout: int = 20) -> dict | None:
    req = urllib.request.Request(url, headers=UA)
    # 先直连，失败再走模型用的代理 opener（用户电脑网络不稳时兜底）
    for opener in (urllib.request.build_opener(), _OPENER):
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "ignore"))
        except Exception:  # noqa: BLE001 - 单源失败不拖垮检索
            continue
    return None


def _clean_abstract(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def search_crossref(query: str, limit: int = 10) -> list[dict]:
    params = urllib.parse.urlencode({
        "query.bibliographic": query, "rows": limit,
        "select": "title,abstract,DOI,published,author,URL,"
                  "container-title,is-referenced-by-count",
    })
    data = _get_json(f"https://api.crossref.org/works?{params}")
    if not data:
        return []
    out = []
    for item in data.get("message", {}).get("items", []):
        title = (item.get("title") or [""])[0].strip()
        if not title:
            continue
        year = None
        parts = (item.get("published", {}).get("date-parts") or [[None]])
        if parts and parts[0]:
            year = parts[0][0]
        authors = ", ".join(
            " ".join(x for x in (a.get("given"), a.get("family")) if x)
            for a in item.get("author", [])[:6])
        out.append({
            "title": title, "authors": authors, "year": year,
            "venue": (item.get("container-title") or [""])[0],
            "doi": item.get("DOI", ""),
            "abstract": _clean_abstract(item.get("abstract", "")),
            "url": item.get("URL", ""),
            "citations": item.get("is-referenced-by-count"),
            "pdf_url": "", "source": "Crossref",
        })
    return out


def search_semantic_scholar(query: str, limit: int = 10) -> list[dict]:
    params = urllib.parse.urlencode({
        "query": query, "limit": limit,
        "fields": "title,abstract,year,authors,externalIds,"
                  "openAccessPdf,url,citationCount,venue",
    })
    data = _get_json(
        "https://api.semanticscholar.org/graph/v1/paper/search?"
        + params)
    if not data or "data" not in data:
        return []
    out = []
    for item in data["data"]:
        if not item.get("title"):
            continue
        pdf = (item.get("openAccessPdf") or {}).get("url", "")
        out.append({
            "title": item["title"],
            "authors": ", ".join(a.get("name", "")
                                 for a in item.get("authors", [])[:6]),
            "year": item.get("year"), "venue": item.get("venue", ""),
            "doi": (item.get("externalIds") or {}).get("DOI", ""),
            "abstract": _clean_abstract(item.get("abstract") or ""),
            "url": item.get("url", ""), "citations":
            item.get("citationCount"), "pdf_url": pdf,
            "source": "Semantic Scholar",
        })
    return out


def search_literature(query: str, limit: int = 12) -> dict:
    """双源合并去重（DOI 优先，其次标题归一），有摘要/PDF 的排前面。"""
    query = (query or "").strip()
    if not query:
        return {"results": [], "links": external_links(query)}
    merged: dict[str, dict] = {}
    for item in (search_semantic_scholar(query, limit)
                 + search_crossref(query, limit)):
        key = (item["doi"].lower() if item["doi"]
               else re.sub(r"\W+", "", item["title"].lower()))
        old = merged.get(key)
        if old is None:
            merged[key] = item
        else:  # 补齐缺失字段
            for field in ("abstract", "pdf_url", "venue", "authors"):
                if not old.get(field) and item.get(field):
                    old[field] = item[field]
    results = sorted(
        merged.values(),
        key=lambda r: (bool(r["pdf_url"]), bool(r["abstract"]),
                       r["citations"] or 0),
        reverse=True)[:limit]
    return {"results": results, "links": external_links(query)}
