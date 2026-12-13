"""Serving adapter for the supplied late-fusion model. Uses only NumPy."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

from . import game_bandit_late_fusion as lf
from .build_fusion import stamp, TEXT_REV, IMAGE_REV
from .inputs import HERE, STEAM, model_games
from .plus import BanditPlus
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


# Chosen on the two development sets in experiments.compare_fusion.
BLEND = Weights(.35, .15, .50)
SHARE = .40


def features(path=None, first=False):
    catalog = "steam" if STEAM else "yandex"
    games = model_games()
    with np.load(path or HERE / f"fusion_{catalog}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [g["id"] for g in games] or data["stamp"].item() != stamp(games):
            raise ValueError("Stale fusion cache. Run python -m backend.bandit.build_fusion")
        text = data["text"].astype(float)
        visual = data["first" if first else "visual"].astype(float)
        frames = int(data["counts"].sum())
    for matrix, dim in ((text, 384), (visual, 768)):
        if matrix.shape != (len(games), dim) or not np.isfinite(matrix).all():
            raise ValueError("Invalid fusion features")
    return text, visual, frames


class FusionDeck:
    """share=1 uses the participant's scores directly. Smaller shares blend ranked lists."""

    def __init__(self, engine, weights=Weights(), share=1., *, first=False):
        if not 0 <= share <= 1:
            raise ValueError("Fusion share must be between 0 and 1")
        self.engine, self.weights, self.share = engine, weights, share
        self.plus = BanditPlus(engine) if STEAM else None
        text, visual, frames = features(first=first)
        self.frames = len(visual) if first else frames
        self.first = first
        self.modalities = [
            lf.Modality(name, matrix, weight, engine.G, "linear", .5)
            for name, matrix, weight in (("text", text, weights.text),
                                         ("genre", engine.G, weights.genre),
                                         ("visual", visual, weights.visual)) if weight > 0
        ]
        self.genres = {g["id"]: g["genre"] for g in GAMES}
        self.tags = {g["id"]: set(g["tags"]) for g in GAMES}

    def info(self):
        return {**self.engine.info(), "method": "fusion", "catalog": "steam" if STEAM else "yandex",
                "encoder": lf.MODEL, "revision": TEXT_REV, "visual_revision": IMAGE_REV,
                "visual_encoder": lf.VISUAL_MODEL, "images": self.frames,
                "weights": {m.name: m.weight for m in self.modalities}, "fusion_share": self.share,
                "base_method": "bandit_plus" if self.plus else "game_bandit"}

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

    def late(self, genres, reactions, allowed):
        rec = self.profile(genres, reactions)
        _, pos, neg, _ = rec.scores()
        # The app can start another round once all cards have been answered.
        # Reconstruct pre-mask scores so those cards can be ranked on that round.
        order = np.argsort(-(pos - rec.gamma * neg), kind="stable")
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
