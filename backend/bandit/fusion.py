"""Serving adapter for the supplied late-fusion model. Uses only NumPy."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

from . import game_bandit_late_fusion as lf
from .build_fusion import stamp, TEXT_REV, IMAGE_REV
from .inputs import HERE, STEAM, model_games
from .plus import BanditPlus, Tuning
from .runtime import PARAMETERS
from ..games import GAMES, SOURCES


@dataclass(frozen=True)
class Weights:
    text: float = .525
    genre: float = .225
    visual: float = .25

    def __post_init__(self):
        raw = np.array([self.text, self.genre, self.visual])
        if not np.all(np.isfinite(raw)) or np.any(raw < 0) or not raw.max():
            raise ValueError("Set finite nonnegative weights with at least one positive channel")


# Settings for the historical --ranker fusion comparison only.
BLEND = Weights(.35, .15, .50)
SHARE = .40
VISUAL_SHARE = .20


def features(path=None, first=False):
    catalog = "steam" if STEAM else "yandex"
    games = model_games()
    with np.load(path or HERE / f"fusion_{catalog}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [g["id"] for g in games] or data["stamp"].item() != stamp(games):
            raise ValueError("Stale fusion cache. Run python -m backend.bandit.build_fusion")
        text = data["text"].astype(float)
        visual = data["first" if first else "visual"].astype(float)
        counts = data["counts"]
        if counts.shape != (len(games),) or (counts <= 0).any():
            raise ValueError("Missing fusion images")
        frames = int(counts.sum())
    for matrix, dim in ((text, 384), (visual, 768)):
        if (matrix.shape != (len(games), dim) or not np.isfinite(matrix).all()
                or not np.all(np.linalg.norm(matrix, axis=1) > 0)):
            raise ValueError("Invalid fusion features")
    return text, visual, frames


class LateFusion:
    """Shared BGE, genre and SigLIP 2 channels from the supplied model."""

    def __init__(self, engine, weights=Weights(), share=1., *, first=False, cached=None):
        if not 0 <= share <= 1:
            raise ValueError("Fusion share must be between 0 and 1")
        self.engine, self.weights, self.share = engine, weights, share
        text, visual, frames = features(first=first) if cached is None else cached
        self.frames = len(visual) if first else frames
        self.first = first
        self.modalities = [
            lf.Modality(name, matrix, weight, engine.G, "linear", .5)
            for name, matrix, weight in (("text", text, weights.text),
                                         ("genre", engine.G, weights.genre),
                                         ("visual", visual, weights.visual)) if weight > 0
        ]

    def metadata(self):
        return {"catalog": "steam" if STEAM else "yandex",
                "fusion_encoder": lf.MODEL, "fusion_revision": TEXT_REV,
                "visual_encoder": lf.VISUAL_MODEL, "visual_revision": IMAGE_REV,
                "images": self.frames, "weights": {m.name: m.weight for m in self.modalities},
                "fusion_share": self.share}

    def similarity(self):
        return sum(m.weight * m.S for m in self.modalities) / sum(m.weight for m in self.modalities)

    def blend(self, base, extra):
        return (1 - self.share) * base + self.share * extra

    def profile(self, genres, reactions):
        e = self.engine
        selected = {SOURCES.get(g, g.strip().lower()) for g in genres}
        prior = np.array([name in selected for name in e.genres], dtype=float)
        base = e.G @ prior / max(np.linalg.norm(prior), 1e-12)
        rec = lf.Recommender(self.modalities, e.G, e.primary, base=base, prior=prior, **PARAMETERS)
        for key, action in reactions.items():
            if key in e.index and action in ("like", "skip"):
                rec.feedback(e.index[key], action == "like")
        return rec

    def scores(self, genres, reactions):
        rec = self.profile(genres, reactions)
        _, pos, neg, _ = rec.scores()
        # The app can start another round. Only the serving layer masks seen games.
        return pos - rec.gamma * neg


class VisualFusion(LateFusion):
    """Only the image signal is blended after the text/genre/tag ranker."""

    def metadata(self):
        return {"catalog": "steam" if STEAM else "yandex",
                "visual_encoder": lf.VISUAL_MODEL, "visual_revision": IMAGE_REV,
                "images": self.frames, "weights": {"visual": 1.0}, "fusion_share": self.share}

    def scores(self, genres, reactions):
        # The genre prior belongs to Bandit+. Keep genre anchors for skip protection.
        rec = self.profile(genres, reactions)
        rec.base = np.zeros_like(rec.base)
        _, pos, neg, _ = rec.scores()
        return pos - rec.gamma * neg


def production_model(engine, *, visual_share=VISUAL_SHARE, text_share=.70, tuning=None):
    """One BGE representation for Bandit+ and one independent SigLIP 2 signal."""
    cached = features()
    base = engine.with_text(cached[0], lf.MODEL, TEXT_REV, text_share)
    vision = VisualFusion(base, Weights(0, 0, 1), visual_share, cached=cached) if visual_share else None
    return BanditPlus(base, tuning or Tuning(discovery_gap=.15), fusion=vision)


class FusionDeck(LateFusion):
    """Original reciprocal-rank experiment, retained for reproducible comparisons."""

    def __init__(self, engine, weights=Weights(), share=1., *, first=False):
        super().__init__(engine, weights, share, first=first)
        self.plus = BanditPlus(engine) if STEAM else None
        self.genres = {g["id"]: g["genre"] for g in GAMES}
        self.tags = {g["id"]: set(g["tags"]) for g in GAMES}

    def info(self):
        return {**self.engine.info(), **self.metadata(), "method": "fusion",
                "encoder": lf.MODEL, "revision": TEXT_REV,
                "base_method": "bandit_plus" if self.plus else "game_bandit"}

    def late(self, genres, reactions, allowed):
        order = np.argsort(-self.scores(genres, reactions), kind="stable")
        return [self.engine.ids[i] for i in order if self.engine.ids[i] in allowed]

    def original(self, genres, reactions, allowed, recent, answered, click_weights=None):
        if self.plus:
            return self.plus.rank(genres, reactions, allowed, recent=recent, answered=answered, click_weights=click_weights)[0]
        return self.engine.rank(genres, reactions, (), allowed, include_reviewed=True, click_weights=click_weights)

    def diversity(self, top):
        genres = len({self.genres[k] for k in top})
        pairs = [(self.tags[i], self.tags[j]) for i, j in combinations(top, 2)]
        distance = sum(1 - len(a & b) / len(a | b) if a or b else 0 for a,b in pairs)
        return genres, distance / max(len(pairs), 1)

    def mix(self, base, extra, share, lock_first=False):
        """Reciprocal rank fusion. Back off if the new top five lose breadth."""
        if share == 0 or len(base) < 2:
            return base
        if share == 1:
            return extra
        floor_genres, floor_distance = self.diversity(base[:5])
        original = {key: 1 / (11+i) for i, key in enumerate(base)}
        fusion = {key: 1 / (11+i) for i, key in enumerate(extra)}
        for w in (share, share/2, share/4):
            mixed = sorted(base, key=lambda k: -(1-w)*original[k] - w*fusion[k])
            if lock_first:
                mixed.remove(base[0])
                mixed.insert(0, base[0])
            genres, distance = self.diversity(mixed[:5])
            if genres >= floor_genres and distance + 1e-10 >= floor_distance:
                return mixed
        return base

    def keep_discovery(self, reactions, answered):
        # Keep the Steam exploration slot on scheduled turns and after skip streaks.
        if not self.plus:
            return False
        cfg = self.plus.tuning
        streak = 0
        for action in reactions.values():
            if action != "skip":
                break
            streak += 1
        return bool((cfg.period and (answered + 1) % cfg.period == 0) or
                    (cfg.after_skips and streak and streak % cfg.after_skips == 0))

    def rank(self, genres, reactions, allowed, *, current=None, priority=None, recent=(), answered=0, click_weights=None):
        if self.share == 1:
            ranked = self.late(genres, reactions, allowed)
        else:
            ranked = self.original(genres, reactions, allowed, recent, answered, click_weights)
            if self.share and reactions and len(ranked) > 1:
                extra = self.late(genres, reactions, allowed)
                ranked = self.mix(ranked, extra, self.share, self.keep_discovery(reactions, answered))
        if priority:
            ranked.sort(key=priority)
        if current in ranked:
            ranked.remove(current)
            ranked.insert(0, current)
        return ranked, self.info()
