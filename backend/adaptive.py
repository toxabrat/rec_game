"""Adaptive ranking for the local preview. The catalog index is read-only."""
from heapq import heapify, heappop, heappush
from itertools import combinations

from .games import BY_ID, EXTRA_TAGS, GAMES, STEAM
from .recommender import CatalogIndex

MULTI_AT = 4
MAX_CENTERS = 3
TURN_EVERY = 3


def clusters(likes, kernel, limit=MAX_CENTERS):
    """Average-link merging, with a deterministic tie break on game IDs."""
    # Reuse pair sums after a merge. Rescanning all pairs and all members
    # at every step gets expensive when someone rates most of the 200 games.
    groups = {(i,) for i in likes}
    sums = {(a, b): kernel[a[0]][b[0]] for a, b in combinations(sorted(groups), 2)}
    queue = [(-score, a, b) for (a, b), score in sums.items()]
    heapify(queue)
    while len(groups) > 1:
        neg_score, a, b = heappop(queue)
        if a not in groups or b not in groups:
            continue
        if len(groups) <= limit and -neg_score < .5:
            break
        groups.remove(a)
        groups.remove(b)
        merged = tuple(sorted(a + b))
        for c in groups:
            key = tuple(sorted((merged, c)))
            total = sums[tuple(sorted((a, c)))] + sums[tuple(sorted((b, c)))]
            sums[key] = total
            heappush(queue, (-total / (len(merged) * len(c)), *key))
        groups.add(merged)
    return sorted(groups)


def center_scores(index, kernel, groups, genres, reactions, pool):
    """Match the benchmark: the dot product with a mean is a mean of dot products."""
    prior = index.prior(genres, len(reactions))
    skips = sorted(i for i in reactions if reactions[i] == "skip")
    penalty = {i: .45 * sum(kernel[i][j] for j in skips) / max(1, len(skips)) for i in pool}
    return [{i: prior[i] + sum(kernel[i][j] for j in group) / len(group) - penalty[i]
             for i in pool} for group in groups]


def rotate_interests(ranked, center, recent, answered, current, priority):
    """Every third card favors a less recently shown interest.

    Re-rank the preview as if cards were dealt one at a time. A pinned card
    still occupies its slot. Never promote an immediate repeat or a saved game
    over a candidate with a higher app-level priority.
    """
    pending = list(ranked)
    last = {center[i]: -n for n, i in reversed(list(enumerate(recent))) if i in center}
    result = []
    while pending:
        slot = answered + len(result) + 1
        first = pending[0]
        if slot % TURN_EVERY == 0 and first != current:
            candidates = (i for i in pending if priority(i) == priority(first))
            first = min(candidates, key=lambda i: last.get(center[i], -TURN_EVERY))
        last[center[first]] = len(result) + 1
        result.append(first)
        pending.remove(first)
    return result


class AdaptiveRanker:
    def __init__(self):
        self.encoder = "TF-IDF"
        if STEAM:
            from .catalog import ENGINE
            import numpy as np
            # This snapshot has no review texts. X starts with the 128-D
            # gamespace vectors, followed by the explicit genre block.
            embeddings = ENGINE.X[:, :128]
            vectors = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            gram = vectors @ vectors.T
            text = {key: dict(zip(ENGINE.ids, row.tolist())) for key, row in zip(ENGINE.ids, gram)}
            self.encoder = ENGINE.info()["encoder"]
            self.index = CatalogIndex(GAMES, EXTRA_TAGS, text=text)
            # Ignore incidental tags for onboarding, retain all tags for similarity.
            self.index.matches = {g["id"]: set(g["genres"]) for g in GAMES}
        else:
            self.index = CatalogIndex(GAMES, EXTRA_TAGS)

    def info(self):
        return {"method": "adaptive", "games": len(GAMES), "encoder": self.encoder,
                **({"catalog": "steam", "language": "english"} if STEAM else {}),
                "multiAt": MULTI_AT, "maxCenters": MAX_CENTERS, "turnEvery": TURN_EVERY}

    def rank(self, genres, reactions, allowed, *, current=None, answered=0,
             recent=(), priority=lambda game: 0):
        likes = sorted(i for i, v in reactions.items() if v == "like" and i in BY_ID)
        k = self.index.kernel
        groups = clusters(likes, k) if len(likes) >= MULTI_AT else ([tuple(likes)] if likes else [])
        center = {}
        if len(groups) < 2:
            mode = "centroid" if groups else "genres"
            # The caller excludes seen/owned games and re-enables reviewed ones
            # only in subsequent rounds.
            ranked = self.index.rank(genres, reactions, allowed=allowed, include_reviewed=True)
        else:
            mode = "multi_turns" if (answered + 1) % TURN_EVERY == 0 else "multi_max"
            pool = [i for i in self.index.games if i in allowed]
            scores = center_scores(self.index, k, groups, genres, reactions, self.index.games)
            center = {i: max(range(len(groups)), key=lambda j: scores[j][i]) for i in self.index.games}
            ranked = sorted(pool, key=lambda i: scores[center[i]][i], reverse=True)

        ranked.sort(key=priority)
        if current in ranked:
            ranked.remove(current)
            ranked.insert(0, current)
        if center:
            ranked = rotate_interests(ranked, center, recent, answered, current, priority)
        info = {**self.info(), "mode": mode, "groups": groups, "likes": len(likes),
                "position": answered + 1,
                "reason": self.index.reason(ranked[0] if ranked else None, genres, reactions)}
        return ranked, info
