"""Convert chronological outbound events into bounded, per-game similarity weights."""
from datetime import datetime, timedelta

GRACE = timedelta(hours=2)
DAY = timedelta(days=1)


def click_weight(gap):
    """gap is the interval between the last two accepted visits, or None."""
    if gap is None or gap < GRACE:
        return .08
    return .08 + .04 * min(1., gap / DAY)


def visit_gaps(rows):
    """Input rows are (game, UTC datetime), oldest first within each game."""
    last, gaps = {}, {}
    for game, at in rows:
        previous = last.get(game)
        if previous is not None and at - previous < GRACE:
            # A technical retry must not push the end of the window forward.
            continue
        gaps[game] = None if previous is None else at - previous
        last[game] = at
    return gaps


def profile_weights(db, profile):
    # The event log is the only source of truth, including after merge or reset.
    rows = db.execute("""SELECT game, at FROM events
                         WHERE profile=? AND kind IN ('store_open','community_open','launch_click')
                         AND detail IN ('feed','collection','trend')
                         ORDER BY game, at""", (profile,))
    visits = ((game, datetime.fromisoformat(at.rstrip('Z'))) for game, at in rows)
    return {game: click_weight(gap) for game, gap in visit_gaps(visits).items()}
