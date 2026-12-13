"""Run in a separate process to avoid mixing global catalog snapshots."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class SteamTests(unittest.TestCase):
    def test_steam_catalog_and_rankers(self):
        subprocess.run([sys.executable, "-B", __file__], check=True,
                       cwd=Path(__file__).resolve().parents[1],
                       env={**os.environ, "PLAYDECK_CATALOG": "steam"})


if __name__ == "__main__":
    os.environ["PLAYDECK_CATALOG"] = "steam"
    os.environ["PLAYDECK_STEAM_REGION"] = "RU"
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from backend.adaptive import AdaptiveRanker
    from backend.bandit.fusion import production_model
    from backend.bandit.plus import BanditPlus, alternate_genre
    from backend.catalog import BY_ID, GAMES, GENRES, ENGINE, trends
    from backend.bandit.inputs import model_games
    from backend.steam import PICKS, community_apps

    assert len(BY_ID) == len(GAMES) == 200
    fallback = community_apps("ru")
    assert fallback and fallback < {g["source_id"] for g in GAMES}
    assert not community_apps("global")
    assert len(set(g["description"] for g in GAMES)) == 200
    assert len(set(g["title"] for g in GAMES)) == 200
    for card, source in zip(GAMES, model_games()):
        assert card["store"] == "steam" and card["description"] == source["description"]
        assert card["store_genres"] and card["tags"] and card["review_count"] >= 15000
        assert set(card["genres"]) <= set(card["store_genres"] + card["tags"])
        assert (root / "web" / card["art"][1:]).read_bytes()[:3] == b"\xff\xd8\xff"
    shots = json.loads((root / "web/steam-shots.json").read_text())
    assert set(shots) == {str(g["source_id"]) for g in GAMES}
    for appid, urls in shots.items():
        assert 4 <= len(urls) <= 5 and len(set(urls)) == len(urls)
        for number, url in enumerate(urls, 1):
            assert url.startswith(f"https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{appid}/")
            with (root / f"web/assets/shots/{appid}-{number}.jpg").open("rb") as preview:
                assert preview.read(3) == b"\xff\xd8\xff"
    counts = [m["reviews"] for m in trends("week")]
    assert counts == sorted(counts, reverse=True)

    adaptive = AdaptiveRanker()
    plus = BanditPlus(ENGINE)
    assert plus.info()['beta'] == 0 and plus.info()['method'] == 'bandit_plus'
    for model in (ENGINE, adaptive, plus):
        assert model.info()["encoder"] == "GulkoA/gamespace.2"
        assert model.info()["language"] == "english"
    assert ENGINE.info()["beta"] == 0
    assert list(PICKS) == GENRES
    for genre in GENRES:
        for feed in (ENGINE.rank([genre], {}, ()), adaptive.rank([genre], {}, set(BY_ID))[0],
                     plus.rank([genre], {}, set(BY_ID))[0]):
            assert len(feed) == len(set(feed)) == 200 and genre in BY_ID[feed[0]]["genres"]
    feedback = dict.fromkeys(["steam-620", "steam-210970", "steam-1551360", "steam-1222680"], "like")
    feedback["steam-730"] = "skip"
    allowed = set(BY_ID) - set(feedback)
    ranked, info = adaptive.rank([], feedback, allowed, answered=5)
    assert len(info["groups"]) >= 2 and info["mode"] == "multi_turns"
    for feed in (ranked, ENGINE.rank([], feedback, ())):
        assert set(feed) == allowed and feed[:5] != [i for i in BY_ID if i in allowed][:5]

    # A user can discover a new theme even with four consecutive likes.
    def next_games(history, current=None):
        return plus.rank(["Shooter"], history, set(BY_ID) - set(history),
                         current=current, answered=len(history))[0]

    likes = {}
    for turn in range(4):
        game = next_games(likes)[0]
        likes = {game: "like", **likes}
    next_offer = next_games(likes)
    assert "Shooter" not in BY_ID[next_offer[0]]["genres"]
    assert next_games(likes) == next_offer  # reads never consume a turn

    # Counterfactual test with a real sequence from the Steam snapshot.
    feedback = {"steam-1517290": "like", "steam-1238840": "like",
                "steam-1238810": "like", "steam-553850": "skip"}
    stardew, farming = "steam-413150", "steam-2300320"
    before = next_games(feedback)
    assert before[0] == stardew
    liked = next_games({stardew: "like", **feedback})
    skipped = next_games({stardew: "skip", **feedback})
    assert liked[0] == farming
    assert liked.index(farming) < before.index(farming) < skipped.index(farming)
    assert stardew not in liked and stardew not in skipped
    assert next_games(feedback, current=farming)[0] == farming
    assert plus.rank([], feedback, set())[0] == []
    assert plus.rank([], {}, list(BY_ID))[0] == list(BY_ID)
    # Repeat rounds: respect eligibility, saved-card priority and the pinned game.
    subset = set(feedback)
    repeated, _ = plus.rank([], feedback, subset, priority=lambda k: feedback[k] == "like")
    assert set(repeated) == subset and feedback[repeated[0]] == "skip"

    # A shared tag alone is not a switch. Both choices should appear as
    # primary genres early, even if the first two games are hybrids.
    live = production_model(ENGINE)
    for pair in combinations(GENRES, 2):
        for strict in (False, True):
            pool = {k for k, g in BY_ID.items() if not strict or set(pair).intersection(g["genres"])}
            history = {}
            for turn in range(4):
                order, _ = live.rank(pair, history, pool, recent=list(history)[:2], answered=turn)
                game = order[0]
                pool.remove(game)
                history = {game: "skip", **history}
            assert set(pair) <= {BY_ID[k]["genre"] for k in history}, (pair, strict, history)

    pair = ["Simulation", "Racing"]
    recent = [g["id"] for g in GAMES if g["genre"] == pair[0]][:2]
    racing = next(g["id"] for g in GAMES if g["genre"] == pair[1])
    rejected = dict.fromkeys(recent, "skip")
    assert alternate_genre([racing], pair, rejected, recent, 2) == racing
    assert alternate_genre([racing], pair, rejected, recent[:1], 2) is None
    assert alternate_genre([racing], pair, rejected, [], 2) is None  # Trends only
    assert alternate_genre([racing], pair, {**rejected, racing: "like"}, recent, 2) is None
    for key in recent:
        assert alternate_genre([racing], pair, {**rejected, key: "like"}, recent, 2) is None

    # A local fixture exercises the optional Steam API without an account or credentials.
    import tempfile
    from unittest.mock import patch
    from werkzeug.test import Client
    from backend import storage
    from server import Application

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
        "PLAYDECK_DB": str(Path(tmp) / "library.sqlite3"), "STEAM_WEB_API_KEY": "test-key"
    }), patch("backend.steam_library.HTTPSConnection") as https:
        storage.initialize()
        client = Client(Application(BanditPlus(ENGINE)))
        assert client.get("/api/state").json["steamLookup"]
        payload = {"steamId": "76561198000000000", "activeUser": "tester"}
        assert client.post("/api/import", json=payload).status_code == 401
        client.post("/api/register", json={"name":"tester", "password":"test-password"})
        assert client.post("/api/import", json=dict(payload,steamId="http://example.org")).status_code == 400
        assert not https.called
        reply = https.return_value.getresponse.return_value
        reply.status = 200
        reply.read.return_value = b'{"response":{}}'
        assert client.post("/api/import", json=payload).status_code == 400
        reply.read.return_value = b'{"response":{"game_count":3,"games":[{"appid":413150},{"appid":620},{"appid":1}]}}'
        result = client.post("/api/import", json=payload).json
        assert result["matched"] == 2 and result["outside"] == 1
        assert result["reactions"] == {"steam-413150":"like","steam-620":"like"}
        assert set(result["owned"]).isdisjoint(result["feed"])
        assert all(g["likes"]==0 for g in client.get("/api/trends").json["items"])
        assert client.post("/api/import", json=payload).json["imported"] == 0
        assert "test-key" not in json.dumps(result)

        # Exercise public redirects without contacting Steam or creating sessions.
        anonymous = Client(Application(BanditPlus(ENGINE)))
        for game in GAMES:
            appid = game["source_id"]
            store = f"https://store.steampowered.com/app/{appid}/?l=english"
            target = f"https://steamcommunity.com/app/{appid}" if appid in fallback else store
            path = "/play/" + game["id"]
            assert game["url"] == store and game["launch_url"] == target
            link = anonymous.get(path)
            assert link.status_code == 302 and link.location == target
            assert not link.headers.get("Set-Cookie")
            assert anonymous.get(path + "?dest=store").location == store
        assert anonymous.get("/play/steam-0").status_code == 404
        assert anonymous.get("/play/steam-620?dest=https://example.com").location == BY_ID["steam-620"]["url"]

        # Opening the hub and store in quick succession yields one signal.
        from contextlib import closing
        from backend.clicks import profile_weights
        route = "/play/steam-1091500?from=collection"
        assert client.head(route).status_code == 302
        assert client.get(route).location == "https://steamcommunity.com/app/1091500"
        assert client.get(route + "&dest=store").location == BY_ID["steam-1091500"]["url"]
        rows = client.get("/api/history").json["events"]
        visits = [(r["kind"], r["detail"]) for r in rows if r["game"] == "steam-1091500"]
        assert visits == [("store_open", "collection"), ("community_open", "collection")]
        with closing(storage.connect()) as db:
            profile = db.execute("SELECT id FROM profiles WHERE name='tester'").fetchone()[0]
            assert profile_weights(db, profile) == {"steam-1091500": .08}
