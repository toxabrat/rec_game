"""Serve the original recommender with immutable, precomputed catalog features."""
from copy import copy
from functools import cached_property

import numpy as np

from ..games import GAMES, SOURCES
from . import game_bandit
from .inputs import CACHE, REVISION, STEAM, fingerprint, model_games

BETA = 0.0
PARAMETERS = dict(tau=0.1, gamma=0.4, beta=BETA, reg=0.1)


def click_bonus(similarity, index, reactions, click_weights):
    """Use only the strongest match. An explicit skip vetoes that anchor."""
    anchors = [(index[k], weight) for k, weight in (click_weights or {}).items()
               if k in index and weight > 0 and reactions.get(k) != "skip"]
    if not anchors:
        return 0.
    columns, weights = zip(*anchors)
    return np.maximum(0., (similarity[:, list(columns)] * weights).max(axis=1))


class GameBandit:
    def __init__(self, path=CACHE):
        games = model_games()
        self.ids = [game["id"] for game in GAMES]
        self.index = {key: i for i, key in enumerate(self.ids)}
        self.titles = {game["id"]: game["title"] for game in GAMES}
        labels = [[tag.strip().lower() for tag in g["genres"]] for g in games]
        self.genres = sorted({tag for row in labels for tag in row})
        self.G = np.array([[tag in row for tag in self.genres] for row in labels], dtype=float)
        self.G /= np.maximum(np.linalg.norm(self.G, axis=1, keepdims=True), 1e-12)
        self.G.flags.writeable = False
        self.primary = [self.genres.index(row[0]) if row else -1 for row in labels]
        self.encoder, self.revision = game_bandit.MODEL, REVISION
        self._legacy_path = path

    @cached_property
    def _matrices(self):
        """Load the older snapshot only for explicit reference runs."""
        games = model_games()
        with np.load(self._legacy_path, allow_pickle=False) as data:
            if data["ids"].tolist() != [g["id"] for g in games] or data["fingerprint"].item() != fingerprint(games):
                raise ValueError("Каталог или модель изменились. Выполни python -m backend.bandit.build")
            if data["genres"].tolist() != self.genres or not np.allclose(data["G"], self.G):
                raise ValueError("Genre features do not match the catalog")
            S, K, X = (data[key] for key in ("S", "K", "X"))
        n = len(games)
        if S.shape != (n, n) or K.shape != (n, n) or X.shape[0] != n:
            raise ValueError("Неверные размеры матриц game_bandit")
        for matrix in (S, K, X):
            if not np.isfinite(matrix).all():
                raise ValueError("Некорректные значения в матрицах game_bandit")
            matrix.flags.writeable = False
        return S, K, X

    @cached_property
    def S(self):
        return self._matrices[0]

    @cached_property
    def K(self):
        return self._matrices[1]

    @cached_property
    def X(self):
        return self._matrices[2]

    def with_text(self, text, encoder, revision, text_share=.7):
        """Replace the entire feature space, including the negative-feedback kernel."""
        if not 0 <= text_share <= 1 or len(text) != len(self.ids):
            raise ValueError("Invalid text share or catalog size")
        result = copy(self)
        result.encoder, result.revision = encoder, revision
        result.__dict__.pop("_matrices", None)
        vectors = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
        result.X = np.column_stack((np.sqrt(text_share)*vectors, np.sqrt(1-text_share)*self.G))
        result.S = result.K = result.X @ result.X.T
        result.X.flags.writeable = result.S.flags.writeable = False
        return result

    def info(self):
        return {"method": "game_bandit", "encoder": self.encoder, "revision": self.revision,
                "kernel": "linear", "games": len(self.ids), **PARAMETERS,
                **({"catalog": "steam", "language": "english"} if STEAM else {})}

    def profile(self, genres, reactions):
        # Same prior and constructor as game_bandit.main. Nothing mutable is shared between users.
        selected = {SOURCES.get(name, name.strip().lower()) for name in genres}
        prior = np.asarray([name in selected for name in self.genres], dtype=float)
        base = self.G @ prior / max(np.linalg.norm(prior), 1e-12)
        rec = game_bandit.Recommender(self.S, self.K, self.X, self.G, self.primary,
                                      base=base, prior=prior, **PARAMETERS)
        for key, kind in reactions.items():
            if key in self.index and kind in ("like", "skip"):
                rec.feedback(self.index[key], kind == "like")
        return rec

    def rank(self, genres, reactions, owned, allowed=None, *, include_reviewed=False, click_weights=None):
        eligible = set(self.ids if allowed is None else allowed).difference(owned)
        if not eligible:
            return []
        rec = self.profile(genres, reactions)
        bonus = click_bonus(self.S, self.index, reactions, click_weights)
        if click_weights:
            scores = rec.scores()[0] + bonus
            order = np.argsort(-scores, kind="stable")
            order = order[np.isfinite(scores[order])]
        else:
            order = rec.ranking()
        feed = [self.ids[i] for i in order if self.ids[i] in eligible]
        # Only the app's repeat rounds can make an already rated card eligible.
        # ranking() masks these with -inf. Recover their scores before that mask
        # while keeping all of the profile's likes and skips as feedback.
        if include_reviewed and eligible.intersection(reactions):
            _, pos, neg, unc = rec.scores()
            scores = pos - rec.gamma * neg + rec.beta * unc + bonus
            repeats = [i for i in rec.liked + rec.disliked if self.ids[i] in eligible]
            repeats.sort(key=lambda i: (-scores[i], i))
            feed.extend(self.ids[i] for i in repeats)
        return feed

    def reason(self, key, genres, reactions):
        if not key:
            return ""
        i = self.index[key]
        likes = [k for k, kind in reactions.items() if kind == "like" and k in self.index and k != key]
        if likes:
            closest = max(likes, key=lambda k: self.S[i, self.index[k]])
            return f"Из понравившихся игр ближе всего {self.titles[closest]} по описанию и жанрам."
        matches = [name for name in genres if name in SOURCES
                   and self.G[i, self.genres.index(SOURCES[name])] > 0]
        if matches:
            return "Совпадение по жанрам — " + ", ".join(matches) + "."
        return "Учтены пропуски." if "skip" in reactions.values() else "Порядок каталога."
