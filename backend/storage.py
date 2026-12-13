import hashlib
import json
import os
import secrets
import sqlite3
from pathlib import Path

from .telemetry import timed_rank
from .catalog import BY_ID, GAMES, GENRES, ENGINE, rank_feed, trends

DEFAULT_DB = Path(__file__).resolve().parents[1] / "var" / "duo.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE,
    salt BLOB, password_hash BLOB, genres TEXT NOT NULL DEFAULT '[]',
    configured INTEGER NOT NULL DEFAULT 0, prompt_seen INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE
);
-- Inactive accounts are scoped to one browser session, never to the user globally.
CREATE TABLE IF NOT EXISTS session_accounts (
    token TEXT NOT NULL REFERENCES sessions(token) ON DELETE CASCADE,
    profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    PRIMARY KEY (token,profile)
);
CREATE TABLE IF NOT EXISTS reactions (
    profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    game TEXT NOT NULL, kind TEXT NOT NULL, PRIMARY KEY (profile,game)
);
CREATE TABLE IF NOT EXISTS saved (
    profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    game TEXT NOT NULL, PRIMARY KEY (profile,game)
);
CREATE TABLE IF NOT EXISTS owned (
    profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    game TEXT NOT NULL, PRIMARY KEY (profile,game)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, game TEXT, detail TEXT,
    at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS events_at ON events(at);
CREATE INDEX IF NOT EXISTS events_transitions ON events(profile,game,detail)
    WHERE kind IN ('store_open','launch_click');
CREATE INDEX IF NOT EXISTS events_profile ON events(profile,id);
CREATE TABLE IF NOT EXISTS seen (
    profile INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    game TEXT NOT NULL, PRIMARY KEY (profile,game)
);
"""


def connect():
    db = sqlite3.connect(os.environ.get("PLAYDECK_DB", DEFAULT_DB), timeout=12)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def readonly():
    path = Path(os.environ.get("PLAYDECK_DB", DEFAULT_DB)).resolve()
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.5)


def check_ready():
    db = readonly()
    try:
        db.execute("SELECT id,current_game FROM profiles LIMIT 1").fetchone()
    finally:
        db.close()


def initialize():
    Path(os.environ.get("PLAYDECK_DB", DEFAULT_DB)).parent.mkdir(parents=True, exist_ok=True)
    db = connect()
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone()[0] < 1:
            db.execute("ALTER TABLE profiles ADD COLUMN current_game TEXT")
            db.execute("ALTER TABLE profiles ADD COLUMN browser_only INTEGER NOT NULL DEFAULT 0")
            db.execute("""INSERT OR IGNORE INTO seen SELECT profile,game FROM events
                          WHERE kind='impression' AND game IS NOT NULL""")
            db.execute("""UPDATE profiles SET current_game=(SELECT game FROM events
                          WHERE profile=profiles.id AND kind='impression' ORDER BY id DESC LIMIT 1)
                          WHERE configured=1""")
            db.execute("PRAGMA user_version=1")
        if db.execute("PRAGMA user_version").fetchone()[0] < 2:
            db.execute("ALTER TABLE profiles ADD COLUMN trend_game TEXT")
            db.execute("ALTER TABLE profiles ADD COLUMN trend_period TEXT NOT NULL DEFAULT 'week'")
            db.execute("ALTER TABLE reactions ADD COLUMN lane TEXT NOT NULL DEFAULT 'feed'")
            db.execute("PRAGMA user_version=2")
        if db.execute("PRAGMA user_version").fetchone()[0] < 3:
            db.execute("ALTER TABLE profiles ADD COLUMN strict_genres INTEGER NOT NULL DEFAULT 0")
            db.execute("PRAGMA user_version=3")
        if db.execute("PRAGMA user_version").fetchone()[0] < 4:
            db.execute("ALTER TABLE reactions ADD COLUMN liked_at TEXT")
            db.execute("""UPDATE reactions SET liked_at=(
                           SELECT at FROM events WHERE profile=reactions.profile AND game=reactions.game
                           AND kind='like' ORDER BY id DESC LIMIT 1) WHERE kind='like'""")
            db.execute("CREATE INDEX reactions_liked ON reactions(liked_at,game) WHERE kind='like'")
            db.execute("PRAGMA user_version=4")
        db.commit()
    finally:
        db.close()


def event(db, profile, kind, game=None, detail=None):
    db.execute("INSERT INTO events(profile,kind,game,detail) VALUES(?,?,?,?)", (profile, kind, game, detail))


def session(db, profile):
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO sessions VALUES(?,?)", (token, profile))
    return token


def other_accounts(db, token):
    return db.execute("""SELECT p.id, p.name FROM session_accounts a
                         JOIN profiles p ON p.id=a.profile
                         WHERE a.token=? AND p.name IS NOT NULL ORDER BY a.rowid""",
                      (token,)).fetchall()


def replace_session(db, token, active, others):
    """Rotate the cookie on every change and carry over only authenticated accounts."""
    db.execute("DELETE FROM sessions WHERE token=?", (token,))
    if active is None:
        return guest(db)
    fresh = session(db, active)
    db.executemany("INSERT INTO session_accounts(token,profile) VALUES(?,?)",
                   [(fresh, key) for key in others if key != active])
    return active, fresh


def guest(db):
    profile = db.execute("INSERT INTO profiles DEFAULT VALUES").lastrowid
    event(db, profile, "guest_created")
    return profile, session(db, profile)


def digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)


def migrate_guest(db, guest_id, account):
    for table in ("reactions", "saved", "owned", "seen"):
        cols = "game,kind,lane,liked_at" if table == "reactions" else "game"
        db.execute(f"INSERT OR IGNORE INTO {table}(profile,{cols}) SELECT ?,{cols} FROM {table} WHERE profile=?",
                   (account, guest_id))
    db.execute("""UPDATE profiles SET (genres,browser_only,strict_genres,configured) =
                  (SELECT genres,browser_only,strict_genres,1 FROM profiles WHERE id=?)
                  WHERE id=? AND configured=0 AND (SELECT configured FROM profiles WHERE id=?)=1""",
               (guest_id, account, guest_id))
    db.execute("UPDATE events SET profile=? WHERE profile=?", (account, guest_id))
    db.execute("DELETE FROM profiles WHERE id=?", (guest_id,))


def state(db, profile, adaptive=None):
    user = db.execute("SELECT * FROM profiles WHERE id=?", (profile,)).fetchone()
    genres = [g for g in json.loads(user["genres"]) if g in GENRES]
    reactions, recent = {}, {}
    for game, kind, lane in db.execute("SELECT game,kind,lane FROM reactions WHERE profile=? ORDER BY rowid DESC", (profile,)):
        if game not in BY_ID:
            continue
        reactions[game] = kind
        recent.setdefault(lane, game)
    saved = [r[0] for r in db.execute("SELECT game FROM saved WHERE profile=? ORDER BY rowid DESC", (profile,)) if r[0] in BY_ID]
    owned = [r[0] for r in db.execute("SELECT game FROM owned WHERE profile=? ORDER BY rowid DESC", (profile,)) if r[0] in BY_ID]
    seen = {r[0] for r in db.execute("SELECT game FROM seen WHERE profile=?", (profile,))}
    clicks = dict(db.execute("""SELECT game,min(2,count(*)) FROM events
                         WHERE profile=? AND kind IN ('store_open','launch_click')
                         AND detail IN ('feed','collection','trend') GROUP BY game""", (profile,)))
    current = user["current_game"]
    pool = [g["id"] for g in GAMES]
    strict = bool(user["strict_genres"] and genres)
    catalog = set(pool).difference(owned)
    eligible = ({key for key in catalog if set(genres).intersection(BY_ID[key]["genres"])}
                if strict else catalog)
    if current not in eligible:
        current = None
    pinned = user["trend_game"]
    if pinned not in catalog or pinned == current or (strict and pinned in eligible):
        pinned = None

    # Preview the next pass without changing progress. The other lane may
    # keep its active card for several passes through the filtered catalog.
    remaining = eligible.difference((current, pinned))
    allowed = remaining - seen
    next_round = bool(remaining and not allowed and (not current or not pinned))
    if next_round and not current:
        allowed = remaining
    if current:
        allowed.add(current)
    # Keep the existing ranking inside each group. Don't immediately deal
    # the last answered card again, even if every game has been saved.
    last = None
    if next_round:
        answer = db.execute("""SELECT game FROM events WHERE profile=?
                              AND kind IN ('like','skip','pass') ORDER BY id DESC LIMIT 1""",
                            (profile,)).fetchone()
        last = answer[0] if answer else None

    def priority(game):
        return game == last, reactions.get(game) == "like"

    if adaptive is None:
        feed = timed_rank(rank_feed, genres, reactions, owned, allowed, include_reviewed=True, clicks=clicks)
        feed.sort(key=priority)
        if current:
            feed.remove(current)
            feed.insert(0, current)
        model = {**ENGINE.info(), "reason": ENGINE.reason(feed[0] if feed else None, genres, reactions)}
    else:
        # Count actual answers in the personal feed. Reloads and browsing the
        # baseline must never advance the turn or reserve another card.
        previous = db.execute("""SELECT game, COUNT(*) OVER () AS answered FROM events
                                 WHERE profile=? AND detail='feed' AND kind IN ('like','skip','pass')
                                 ORDER BY id DESC LIMIT 2""", (profile,)).fetchall()
        signals = {"clicks": clicks} if clicks and adaptive.info()["method"] in ("bandit_plus", "fusion") else {}
        feed, model = timed_rank(adaptive.rank, genres, reactions, allowed, current=current, priority=priority,
                                    **signals,
                                    recent=[r["game"] for r in previous],
                                    answered=previous[0]["answered"] if previous else 0)
    period = user["trend_period"]
    # A pending draw in Trends must not expose next-round games behind
    # the last unreviewed card in the personal feed.
    candidates = remaining if next_round and current else set(feed[1:])
    if strict:
        # Keep the filtered deck independent even when only one game matches.
        candidates = catalog - eligible - seen
        next_round = bool(not current and next_round)
    chart = trends(period, db)
    available = [item["id"] for item in chart if item["id"] in candidates]
    if last in available:
        available.append(available.pop(available.index(last)))
    trend = pinned or next(iter(available), None)
    trend_metric = next((item for item in chart if item["id"] == trend), None)
    fixed = [g for g in pool if g in allowed]
    total = len(eligible)
    return {"catalog": GAMES, "genres": GENRES, "preferences": genres, "configured": bool(user["configured"]),
            "user": user["name"], "feed": feed, "reactions": reactions, "current": current,
            "browserOnly": False, "strictGenres": strict, "deckSize": total,
            "trendMetric": trend_metric, "trendNext": [key for key in available if key != trend][:2],
            "trendGame": trend, "trendShown": bool(pinned), "trendPeriod": period, "lastByLane": recent,
            "nextRound": next_round,
            "recommendation": {**model, "personalTop": feed[:5], "fixedTop": fixed[:5]},
            "baselinePosition": fixed.index(feed[0])+1 if feed else None,
            "saved": saved, "owned": owned, "lastReaction": next(iter(reactions), None),
            "prompt": not user["name"] and not user["prompt_seen"] and len(reactions) >= 3}


def start_round(db, profile, snapshot):
    """Advance only on an actual draw. Keep the profile and both active faces."""
    if not snapshot["nextRound"]:
        return
    keep = {snapshot["current"]}
    if snapshot["trendShown"]:
        keep.add(snapshot["trendGame"])
    scope = [(profile, g["id"]) for g in GAMES
             if g["id"] not in keep and (not snapshot["strictGenres"] or
                                         set(g["genres"]).intersection(snapshot["preferences"]))]
    db.executemany("DELETE FROM seen WHERE profile=? AND game=?", scope)
    event(db, profile, "revisit")


def draw_stamp(db, profile):
    # Reactions, genre changes, imports and card impressions all append events.
    # A period change may clear the pinned game without adding an event.
    return tuple(db.execute("""SELECT current_game,trend_game,trend_period,
                            (SELECT max(id) FROM events WHERE profile=p.id)
                            FROM profiles p WHERE id=?""", (profile,)).fetchone())


def reserve_card(db, profile, snapshot, adaptive=None):
    game = snapshot["feed"][0]
    start_round(db, profile, snapshot)
    db.execute("UPDATE profiles SET current_game=? WHERE id=?", (game, profile))
    db.execute("INSERT OR IGNORE INTO seen VALUES(?,?)", (profile, game))
    event(db, profile, "impression", game)
    # Pinning the first result keeps the rest in order. At a round boundary
    # the eligible pool may change, so recalculate both lanes there.
    if snapshot["nextRound"] or len(snapshot["feed"]) == 1:
        return {**state(db, profile, adaptive), "roundStarted": snapshot["nextRound"]}
    return {**snapshot, "current": game, "roundStarted": False}


def draw_card(db, profile, adaptive=None):
    snapshot = state(db, profile, adaptive)
    if snapshot["configured"] and not snapshot["current"] and snapshot["feed"]:
        return reserve_card(db, profile, snapshot, adaptive)
    return snapshot


def show_trend(db, profile, game, adaptive=None):
    row = state(db, profile, adaptive)
    if not row["configured"] or not game or row["trendGame"] != game:
        return False
    if not row["trendShown"]:
        if not row["strictGenres"]:
            start_round(db, profile, row)
        db.execute("UPDATE profiles SET trend_game=? WHERE id=?", (game, profile))
        db.execute("INSERT OR IGNORE INTO seen VALUES(?,?)", (profile, game))
        event(db, profile, "impression", game, "trend")
    return True
