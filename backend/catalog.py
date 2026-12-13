"""Personalized deck and a global chart independent of the current profile."""
from .games import STEAM, BY_ID, EXTRA_TAGS, FIXTURE, GAMES, GENRES, PRIMARY_GENRES
from .bandit.runtime import GameBandit

ENGINE = GameBandit()
RANKER = ENGINE.info()["method"]


def rank_feed(genres, reactions, owned, allowed=None, *, include_reviewed=False, click_weights=None):
    return ENGINE.rank(genres, reactions, owned, allowed, include_reviewed=include_reviewed, click_weights=click_weights)


def _baseline(period):
    if STEAM:
        return [{"id": g["id"], "reviews": g["review_count"]}
                for g in sorted(GAMES, key=lambda g: -g["review_count"])]
    items = []
    for game in GAMES:
        before, now = FIXTURE[game["id"]][period]
        items.append({"id": game["id"], "before": before, "now": now,
                      "growth": round(100 * (now - before) / before)})
    return sorted(items, key=lambda item: (-item["growth"], -item["now"]))


# Source popularity is fixed for the lifetime of the catalog, votes are live.
_BASELINES = {period: _baseline(period) for period in ("day", "week")}


def trends(period, db=None):
    """One current explicit like per profile. Stable fallback for cold starts and ties."""
    votes = {}
    if db is not None:
        window = "-1 day" if period == "day" else "-7 days"
        votes = dict(db.execute("""
            SELECT game,count(*) FROM reactions
            WHERE kind='like' AND liked_at >= strftime('%Y-%m-%dT%H:%M:%fZ','now',?)
            GROUP BY game""", (window,)))
    items = [dict(item, likes=votes.get(item["id"], 0)) for item in _BASELINES[period]]
    return sorted(items, key=lambda item: -item["likes"])
