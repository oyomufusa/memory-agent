"""混合检索：关键词命中 + 字符 n-gram TF-IDF 余弦（手写，零依赖）。

语义相近但词不完全重合时也能召回；与关键词分融合排序。
"""
from __future__ import annotations

import math
import re
from collections import Counter


def _ngrams(text: str) -> Counter:
    text = re.sub(r"\s+", "", text.lower())
    grams = Counter()
    for n in (2, 3):
        for i in range(len(text) - n + 1):
            grams[text[i:i + n]] += 1
    for word in re.findall(r"[a-z0-9]+", text):
        grams[word] += 2
    return grams


_ngram_cache: dict = {}


def _cached_ngrams(item) -> Counter:
    key = (item.id, len(item.content), hash(item.content))
    hit = _ngram_cache.get(key)
    if hit is None:
        if len(_ngram_cache) > 30000:
            _ngram_cache.clear()
        hit = _ngrams(item.content)
        _ngram_cache[key] = hit
    return hit


def hybrid_rank(query: str, items: list, limit: int = 8) -> list:
    """items 需有 .content。返回按融合分排序的 items。"""
    if not items:
        return []
    docs = [_cached_ngrams(m) for m in items]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)

    def vec(counter: Counter) -> dict:
        return {g: c * (math.log((n + 1) / (df.get(g, 0) + 1)) + 1)
                for g, c in counter.items()}

    qv = vec(_ngrams(query))
    qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    tokens = [t for t in re.split(r"[\s，。？！、]+", query) if t]
    scored = []
    for item, doc in zip(items, docs):
        kw = sum(1 for t in tokens if t in item.content)
        # 与查询无共同 n-gram 且无关键词命中时余弦必为 0，
        # 跳过向量构造（文档多时这是主要开销）
        if not kw and qv.keys().isdisjoint(doc):
            continue
        dv = vec(doc)
        dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        cosine = sum(qv[g] * dv.get(g, 0) for g in qv) / (qnorm * dnorm)
        score = cosine + 0.3 * kw
        if score > 0.12:
            scored.append((score, item.id, item))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [item for _, _, item in scored[:limit]]
