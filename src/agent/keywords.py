"""轻量关键词提取：无分词库，靠词频。

中文取二字词频（出现多次的才是主题词），英文取单词，
过滤虚词。够卡片展示用；正式版可换 LLM 提炼标签。
"""
from __future__ import annotations

import re
from collections import Counter

_STOP_CHARS = set("的了是在和与及或对把被让从到为以于也都还就而但之其此"
                  "时中上下里外前后个种些么呢吗吧啊")


_STOP_WORDS = {"https", "http", "www", "com", "org", "dev", "the", "and",
               "for", "with", "you", "your", "this", "that", "from",
               "are", "can", "will", "all", "use", "using", "see"}


def extract_keywords(text: str, top: int = 6) -> list[str]:
    text = re.sub(r"https?://\S+", " ", text or "")
    counts: Counter = Counter()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text):
        if w.lower() not in _STOP_WORDS:
            counts[w] += 3
    for run in re.findall(r"[一-鿿]{2,}", text):
        for i in range(len(run) - 1):
            gram = run[i:i + 2]
            if any(c in _STOP_CHARS for c in gram):
                continue
            counts[gram] += 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    # 中文词出现至少 2 次才算主题词；不够时放宽补齐
    picked = [w for w, n in ranked if n >= 2 or w.isascii()][:top]
    if len(picked) < 3:
        for w, _ in ranked:
            if w not in picked:
                picked.append(w)
            if len(picked) >= 3:
                break
    return picked[:top]
