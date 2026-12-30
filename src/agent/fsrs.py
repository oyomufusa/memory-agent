"""FSRS 间隔复习算法（手写实现，FSRS-5 默认权重）。

三变量记忆模型：稳定性 S（记忆能保持多少天）、难度 D（1~10）、
可提取性 R（现在想起来的概率）。评分 1=忘了 2=困难 3=良好 4=简单。
目标保持率 0.9 时，复习间隔 ≈ 稳定性。
参考：open-spaced-repetition/fsrs4anki 的 FSRS-5 公式与默认权重。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# FSRS-5 默认权重
W = [0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046,
     1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315,
     2.9898, 0.51655, 0.6621]
FACTOR = 19 / 81
DECAY = -0.5
RETENTION = 0.9


@dataclass
class CardState:
    stability: float = 0.0
    difficulty: float = 0.0
    reps: int = 0
    lapses: int = 0
    last_review: datetime | None = None


def retrievability(elapsed_days: float, stability: float) -> float:
    if stability <= 0:
        return 0.0
    return (1 + FACTOR * elapsed_days / stability) ** DECAY


def _initial_stability(rating: int) -> float:
    return max(W[rating - 1], 0.1)


def _initial_difficulty(rating: int) -> float:
    return min(10.0, max(1.0, W[4] - math.exp(W[5] * (rating - 1)) + 1))


def _next_difficulty(d: float, rating: int) -> float:
    delta = -W[6] * (rating - 3)
    damped = d + delta * (10 - d) / 9
    # 均值回归，防止难度漂移到极端
    reverted = W[7] * _initial_difficulty(4) + (1 - W[7]) * damped
    return min(10.0, max(1.0, reverted))


def _stability_after_success(s: float, d: float, r: float,
                             rating: int) -> float:
    hard_penalty = W[15] if rating == 2 else 1.0
    easy_bonus = W[16] if rating == 4 else 1.0
    return s * (1 + math.exp(W[8]) * (11 - d) * s ** (-W[9])
                * (math.exp(W[10] * (1 - r)) - 1)
                * hard_penalty * easy_bonus)


def _stability_after_lapse(s: float, d: float, r: float) -> float:
    return (W[11] * d ** (-W[12]) * ((s + 1) ** W[13] - 1)
            * math.exp(W[14] * (1 - r)))


def interval_days(stability: float) -> int:
    days = stability / FACTOR * (RETENTION ** (1 / DECAY) - 1)
    return max(1, min(36500, round(days)))


def review(state: CardState, rating: int,
           now: datetime | None = None) -> tuple[CardState, datetime]:
    """评分一次，返回新状态和下次到期时间。"""
    if rating not in (1, 2, 3, 4):
        raise ValueError("rating 必须是 1~4")
    now = now or datetime.now(timezone.utc)
    if state.reps == 0 or state.last_review is None:
        s = _initial_stability(rating)
        d = _initial_difficulty(rating)
        lapses = state.lapses + (1 if rating == 1 else 0)
    else:
        elapsed = max(0.0, (now - state.last_review).total_seconds() / 86400)
        r = retrievability(elapsed, state.stability)
        d = _next_difficulty(state.difficulty, rating)
        if elapsed < 1:  # 当天重复复习
            s = state.stability * math.exp(W[17] * (rating - 3 + W[18]))
        elif rating == 1:
            s = _stability_after_lapse(state.stability, d, r)
        else:
            s = _stability_after_success(state.stability, d, r, rating)
        s = max(s, 0.1)
        lapses = state.lapses + (1 if rating == 1 else 0)
    new = CardState(stability=s, difficulty=d, reps=state.reps + 1,
                    lapses=lapses, last_review=now)
    # 忘了的卡 10 分钟后再来，其余按间隔天数
    due = now + (timedelta(minutes=10) if rating == 1
                 else timedelta(days=interval_days(s)))
    return new, due


def preview_intervals(state: CardState,
                      now: datetime | None = None) -> dict[int, str]:
    """四个评分分别对应多久后复习（按钮上显示）。"""
    out = {}
    for rating in (1, 2, 3, 4):
        _, due = review(state, rating, now)
        delta = due - (now or datetime.now(timezone.utc))
        if delta.total_seconds() < 3600:
            out[rating] = f"{int(delta.total_seconds() // 60)}分钟"
        elif delta.days < 30:
            out[rating] = f"{delta.days}天"
        elif delta.days < 365:
            out[rating] = f"{delta.days / 30:.1f}个月"
        else:
            out[rating] = f"{delta.days / 365:.1f}年"
    return out
