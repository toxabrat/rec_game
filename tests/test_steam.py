"""Run in a separate process to avoid mixing global catalog snapshots."""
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
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from backend.adaptive import AdaptiveRanker
    from backend.bandit.plus import BanditPlus
    from backend.catalog import BY_ID, GAMES, GENRES, ENGINE, trends
    from backend.bandit.inputs import model_games
    from backend.steam import PICKS

    assert len(BY_ID) == len(GAMES) == 200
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
