"""Shared feedback, exploration and reranking for either catalog."""
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from ..games import BY_ID, GAMES
from .game_bandit import log_mean_exp
from . import runtime


@dataclass(frozen=True)
class Tuning:
    prior: float = .20
    tags: float = .65
    variety: float = .10
    period: int = 5
    follow: float = .4
    after_skips: int = 2
    on_likes: bool = True
    reach: float = .65
    discovery_gap: Optional[float] = None


def tag_similarity(games):
    """Cosine on ordered catalog tags. Common tags carry less weight."""
    vocab = {t: j for j, t in enumerate(sorted({t for g in games for t in g["tags"]}))}
    matrix = np.zeros((len(games), len(vocab)))
    for i, game in enumerate(games):
        for j, tag in enumerate(game["tags"]):
            matrix[i, vocab[tag]] = 1 / np.sqrt(1 + .25 * j)
    matrix *= .5 + np.log((1 + len(games)) / (1 + (matrix > 0).sum(axis=0)))
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return matrix @ matrix.T


def alternate_genre(ranked, genres, reactions, recent, window):
    """Offer a different selected primary genre after consecutive feed skips."""
    if len(genres) < 2 or not window or len(recent) < window:
        return None
    skipped = recent[:window]
    if any(reactions.get(k) != "skip" for k in skipped):
        return None
    offered = {BY_ID[k]["genre"] for k in skipped if k in BY_ID}
    missing = set(genres) - offered
    if not missing:
        return None

    # A hybrid game can match both filters without changing the feel of the
    # feed. Prefer a distinct title, preserving model order within each group.
    fallback = None
    for key in ranked:
        game = BY_ID.get(key)
        if not game or game["genre"] not in missing or reactions.get(key) == "like":
            continue
        if offered.isdisjoint(game["genres"]):
            return key
        if fallback is None:
            fallback = key
    return fallback


class BanditPlus:
    def __init__(self, engine, tuning=Tuning(), *, fusion=None):
        self.engine, self.tuning, self.fusion = engine, tuning, fusion
        self.tags = tag_similarity(GAMES)
        self.sim = .55 * engine.S + .45 * self.tags
        if fusion:
            # Use the same content channels for recency, clicks and exploration.
            self.sim = fusion.blend(self.sim, fusion.similarity())
        # No proxy from synthetic trends when real review counts are unavailable.
        volume = np.log1p([g.get("review_count", 0) for g in GAMES])
        self.popular = (volume - volume.min()) / max(np.ptp(volume), 1e-12)

    def info(self):
        return {**self.engine.info(), "method": "bandit_plus", "tuning": asdict(self.tuning),
                **(self.fusion.metadata() if self.fusion else {})}

    def rank(self, genres, reactions, allowed, *, current=None, priority=None, recent=None, answered=0, click_weights=None):
        e, cfg = self.engine, self.tuning
        rec = e.profile(genres, reactions)
        _, pos, neg, _ = rec.scores()
        likes, skips = rec.liked, rec.disliked
        history = [e.index[k] for k, v in reactions.items() if k in e.index and v in ("like", "skip")]
        # In storage both the reaction dict and the feed history are newest first.
        # An explicit empty list means no feed answers, even with reactions in Trends.
        if recent is None:
            recent = [e.ids[i] for i in history[:max(2, cfg.after_skips)]]
        tail = [e.index[k] for k in recent if k in e.index][:2] or history[:2]
        score = pos - rec.gamma * neg
        if likes:
            score += cfg.prior * rec.base / (1 + .2 * len(likes))
            if cfg.tags:
                score += cfg.tags * (log_mean_exp(self.tags[:, likes], rec.tau) - pos)
            # Give a newly liked theme a chance even after a long run of other likes.
            if history[0] == likes[0] and cfg.follow:
                score = (1 - cfg.follow) * score + cfg.follow * (self.sim[:, likes[0]] - rec.gamma * neg)
        elif skips:
            score -= (1 - 1 / (1 + .12 * len(skips))) * rec.base
        if skips and cfg.tags:
            score -= cfg.tags * .45 * log_mean_exp(self.tags[:, skips], rec.tau)
        if self.fusion and (likes or skips):
            score = self.fusion.blend(score, self.fusion.scores(genres, reactions))
        if tail and cfg.variety:
            score -= cfg.variety * self.sim[:, tail].max(axis=1)

        score += runtime.click_bonus(self.sim, e.index, reactions, click_weights)
        ranked = [e.ids[i] for i in np.argsort(-score, kind="stable") if e.ids[i] in allowed]
        explore = cfg.period and (answered + 1) % cfg.period == 0
        if cfg.after_skips and history:
            streak = 0
            for i in history:
                if reactions[e.ids[i]] != "skip":
                    break
                streak += 1
            explore = explore or (streak > 0 and streak % cfg.after_skips == 0)
        fresh_like = likes and history[0] == likes[0]
        explore_after_like = cfg.on_likes and (not genres or (history and rec.base[history[0]] > 0))
        alternate = alternate_genre(ranked, genres, reactions, recent, cfg.after_skips)
        if alternate is not None:
            ranked.remove(alternate)
            ranked.insert(0, alternate)
        elif ranked and explore and history and (not fresh_like or explore_after_like):
            # Only replace one suggestion. Keep the rest of the personal ranking intact.
            # Avoid displacing a strong match with an unrelated game solely by schedule.
            floor = -np.inf if cfg.discovery_gap is None else score[e.index[ranked[0]]] - cfg.discovery_gap
            candidates = [e.index[k] for k in ranked if k not in reactions
                          and rec.base[e.index[k]] == 0 and score[e.index[k]] >= floor]
            if candidates:
                distance = self.sim[:, history[:12]].max(axis=1)
                novelty = .35 * score + .25 * self.popular - cfg.reach * distance
                choice = e.ids[max(candidates, key=novelty.__getitem__)]
                ranked.remove(choice)
                ranked.insert(0, choice)
        if priority:
            ranked.sort(key=priority)
        if current in ranked:
            ranked.remove(current)
            ranked.insert(0, current)
        info = self.info()
        if self.fusion and ranked:
            top = e.index[ranked[0]]
            others = [j for j in likes if j != top]
            if ranked[0] == alternate:
                info["reason"] = f"После пропусков показываем другой выбранный жанр — {BY_ID[alternate]['genre']}."
            elif others:
                nearest = max(others, key=self.sim[top].__getitem__)
                info["reason"] = (f"Из понравившихся игр ближе всего {e.titles[e.ids[nearest]]} "
                                  "по описанию, жанрам, тегам и изображениям.")
            elif click_weights and not skips and not genres:
                info["reason"] = "Учтены переходы к играм."
            else:
                info["reason"] = e.reason(ranked[0], genres, reactions)
        return ranked, info
