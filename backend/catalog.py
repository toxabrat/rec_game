"""Personalized deck and independent demo chart."""
from .games import STEAM, BY_ID, EXTRA_TAGS, FIXTURE, GAMES, GENRES, PRIMARY_GENRES
from .bandit.runtime import GameBandit

ENGINE = GameBandit()
RANKER = ENGINE.info()["method"]


def rank_feed(genres, reactions, owned, allowed=None, *, include_reviewed=False):
    return ENGINE.rank(genres, reactions, owned, allowed, include_reviewed=include_reviewed)


def trends(period):
    if STEAM:
        return [{"id": g["id"], "reviews": g["review_count"]}
                for g in sorted(GAMES, key=lambda g: -g["review_count"])]
    items = []
    for game in GAMES:
        before, now = FIXTURE[game["id"]][period]
        items.append({"id": game["id"], "before": before, "now": now,
                      "growth": round(100 * (now - before) / before)})
    return sorted(items, key=lambda item: (-item["growth"], -item["now"]))
