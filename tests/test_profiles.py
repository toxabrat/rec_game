"""Integration checks with a temporary local database, no network services."""
import http.client
import json
import os
import tempfile
import threading
import unittest
from contextlib import closing
from http.cookies import SimpleCookie
from wsgiref.simple_server import make_server, WSGIRequestHandler
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend import storage
from backend.games import GAMES, SOURCES
from backend.bandit import game_bandit
from backend.bandit.inputs import CACHE, HERE
from server import Application


class QuietHandler(WSGIRequestHandler):
    def log_message(self, fmt, *args):
        pass


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, {"PLAYDECK_DB": str(Path(directory.name)/"test.sqlite3")})
        env.start()
        self.addCleanup(env.stop)
        storage.initialize()
        self.server = make_server("127.0.0.1", 0, Application(), handler_class=QuietHandler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.cookie = ""
        self.call("state")

    def exchange(self, method, path, body=None, cookie=None):
        headers = {"Cookie": self.cookie if cookie is None else cookie}
        if body is not None:
            headers["Content-Type"] = "application/json"
        with closing(http.client.HTTPConnection(*self.server.server_address, timeout=4)) as client:
            client.request(method, path, json.dumps(body) if body is not None else None, headers)
            response = client.getresponse()
            raw = response.read()
            cookies = SimpleCookie(response.getheader("Set-Cookie", ""))
            if "pd_duo_session" in cookies:
                self.cookie = "pd_duo_session=" + cookies["pd_duo_session"].value
            return response.status, json.loads(raw) if raw else {}, response.getheader("Location")

    def call(self, route, body=None, expected=200):
        code, data, _ = self.exchange("POST" if body is not None else "GET", "/api/"+route, body)
        self.assertEqual(code, expected, data)
        return data

    def test_multi_account_isolation_and_rotation(self):
        alice = {"name":"Alice", "password":"password-A"}
        bob = {"name":"Bobby", "password":"password-B"}
        self.call("preferences", {"genres":["Гонки"]})
        game = self.call("card", {})["current"]
        self.call("react", {"game":game, "kind":"like"})
        self.call("register", alice)
        alice_card = self.call("card", {})["current"]
        previous_cookie = self.cookie
        second = self.call("register", bob)
        self.assertEqual(second["accounts"], ["Bobby", "Alice"])
        self.assertFalse(second["configured"])
        self.assertFalse(second["reactions"])
        self.assertEqual(self.exchange("GET", "/api/history", cookie=previous_cookie)[0], 401)
        self.call("preferences", {"genres":["Головоломки"]})
        bob_card = self.call("card", {})["current"]
        storage.initialize()
        first = self.call("switch", {"name":"Alice"})
        self.assertEqual(first["reactions"], {game:"like"})
        self.assertEqual(first["preferences"], ["Гонки"])
        self.assertEqual(first["current"], alice_card)
        self.call("preferences", {"activeUser":"Bobby","genres":[]}, 409)
        self.assertEqual(self.call("state")["preferences"], ["Гонки"])
        second = self.call("logout", {})
        self.assertEqual(second["accounts"], ["Bobby"])
        self.assertEqual(second["current"], bob_card)
        self.call("switch", {"name":"Alice"}, 403)
        self.call("login", {**alice, "password":"wrong-password"}, 401)
        self.assertEqual(self.call("state")["accounts"], ["Bobby"])
        first = self.call("login", alice)
        self.assertEqual(first["accounts"], ["Alice","Bobby"])
        self.assertEqual(first["current"], alice_card)
        second = self.call("reset", {"confirm":True})
        self.assertEqual(second["accounts"], ["Bobby"])
        self.assertEqual(second["preferences"], ["Головоломки"])
        self.assertEqual(self.call("logout", {})["accounts"], [])

    def test_switch_only_within_the_same_browser(self):
        first = {"name":"Demo1", "password":"password-1"}
        self.call("register", first)
        self.call("register", {"name":"Demo2", "password":"password-2"})
        self.call("register", {"name":"Demo3", "password":"password-3"})
        browser = self.cookie
        self.cookie = ""
        self.assertEqual(self.call("state")["accounts"], [])
        self.call("switch", {"name":"Demo1"}, 403)
        self.assertEqual(self.call("login", first)["accounts"], ["Demo1"])
        self.call("switch", {"name":"Demo2"}, 403)
        self.cookie = browser
        self.assertEqual(self.call("switch", {"name":"Demo1"})["accounts"], ["Demo1","Demo3","Demo2"])
        self.assertEqual(self.call("switch", {"name":"Demo2"})["accounts"], ["Demo2","Demo1","Demo3"])

    def test_personal_feed_matches_supplied_recommender(self):
        self.server.set_app(Application(adaptive=None))  # Explicit --ranker game_bandit reference.
        info = self.call("model")
        self.assertEqual(info["encoder"], "GulkoA/gamespace.2")
        self.assertEqual(info["method"], "game_bandit")
        self.assertEqual(info["beta"], 0)
        games = json.loads((HERE / "games.json").read_text(encoding="utf-8"))
        self.assertEqual(info["games"], len(games))
        with np.load(CACHE, allow_pickle=False) as data:
            S, K, X, G = [data[k] for k in ("S", "K", "X", "G")]
            genres = data["genres"].tolist()
        primary = [genres.index(g["genres"][0].lower()) for g in games]
        for selection in ([], ["Гонки"], ["Головоломки"]):
            self.cookie = ""
            self.call("state")
            self.call("preferences", {"genres": selection})
            prior = np.array([g in [SOURCES[name] for name in selection] for g in genres], float)
            base = G @ prior / max(np.linalg.norm(prior), 1e-12)
            direct = game_bandit.Recommender(S, K, X, G, primary, base=base, prior=prior, beta=0)
            for n in range(len(games)):
                card = self.call("card", {})
                order = direct.ranking()
                expected = [GAMES[i]["id"] for i in order]
                self.assertEqual(card["feed"], expected)
                self.assertEqual(card["current"], expected[0])
                like = n % 3 == 1
                direct.feedback(order[0], like)
                self.call("react", {"game": expected[0], "kind": "like" if like else "skip"})
            self.assertTrue(self.call("card", {})["roundStarted"])

    def test_catalog_launch_resume_and_exhaustion(self):
        self.call("preferences", {"genres":["Гонки"]})
        first = self.call("card", {})["current"]
        self.assertEqual(first, "yandex-208816")
        self.assertEqual(self.call("card", {})["current"], first)
        code, _, url = self.exchange("GET", "/play/yandex-208816")
        self.assertEqual(code, 302)
        self.assertEqual(url, "https://yandex.ru/games/app/epichnye-gonki-spusk-na-tachkakh-208816")
        self.call("react", {"game":first,"kind":"like"})
        self.call("react", {"game":first,"kind":"like"})
        self.call("react", {"game":"yandex-208807","kind":"skip"}, 409)
        shown = {first}
        for _ in range(len(GAMES)-1):
            state = self.call("card", {})
            game = state["current"]
            self.assertTrue(game)
            self.assertNotIn(game, shown)
            shown.add(game)
            self.call("react", {"game":game,"kind":"skip"})
        self.assertEqual(len(shown), len(GAMES))
        events = self.call("history")["events"]
        self.assertEqual(sum(row["kind"]=="impression" for row in events), len(GAMES))
        self.assertEqual(sum(row["kind"]=="like" for row in events), 1)
        self.assertEqual(sum(row["kind"]=="launch_click" for row in events), 1)
        # Reading the profile doesn't start a new round until a card is drawn.
        self.assertTrue(self.call("state")["nextRound"])
        self.assertFalse(any(row["kind"]=="revisit" for row in self.call("history")["events"]))
        again = self.call("card", {})
        self.assertTrue(again["roundStarted"])
        self.assertNotIn(again["current"], (first, game))
        self.assertEqual(again["reactions"][first], "like")
        self.assertEqual(len(again["reactions"]), len(GAMES))
        self.assertEqual(again["preferences"], ["Гонки"])
        self.assertFalse(again["browserOnly"])
        self.assertEqual(self.call("card", {})["current"], again["current"])
        self.assertEqual(sum(r["kind"]=="revisit" for r in self.call("history")["events"]), 1)
        self.call("react", {"game":again["current"],"kind":"like"})
        self.assertEqual(self.call("state")["reactions"][again["current"]], "like")

    def test_repeat_with_pinned_trend_and_all_likes(self):
        self.call("preferences", {"genres":["Гонки"]})
        first = self.call("card", {})
        trend = first["trendGame"]
        self.call("trend-shown", {"game":trend})
        last = None
        for n in range(3):
            seen = set()
            for i in range(len(GAMES)-1):
                data = self.call("card", {})
                game = data["current"]
                self.assertEqual(data["trendGame"], trend)
                self.assertNotEqual(game, trend)
                self.assertNotIn(game, seen)
                self.assertNotEqual(game, last)
                self.assertIn(game, {g["id"] for g in GAMES})
                if i == 0 and n:
                    self.assertTrue(data["roundStarted"])
                seen.add(game)
                last = game
                self.call("react", {"game":game,"kind":"skip" if n==1 else "like"})
        self.assertEqual(self.call("state")["reactions"], dict.fromkeys(seen,"like"))
        self.assertTrue(self.call("state")["trendShown"])

    def test_repeat_trends_keeps_personal_card(self):
        self.call("preferences", {"genres":[],"browserOnly":True})
        top = self.call("card", {})["current"]
        last = None
        for n in range(2):
            seen = set()
            for _ in range(len(GAMES)-1):
                state = self.call("state")
                game = state["trendGame"]
                self.assertEqual(state["current"], top)
                self.assertTrue(game)
                self.assertNotIn(game, seen)
                self.assertNotIn(game, (last, top))
                self.call("trend-shown", {"game":game})
                self.call("react", {"game":game, "kind":"skip","lane":"trend"})
                seen.add(game)
                last = game
        self.assertEqual(sum(r["kind"]=="revisit" for r in self.call("history")["events"]), 1)

    def test_reset_profile_isolation_and_persistence(self):
        self.call("preferences", {"genres":["Головоломки"]})
        first = self.call("card", {})["current"]
        self.assertEqual(first, "yandex-383850")
        self.call("react", {"game":first,"kind":"like"})
        self.call("save", {"game":first,"value":True})
        self.call("import", {"ids":["1145360"]})
        self.call("register", {"name":"demo_user","password":"demo-password"})
        token = self.cookie
        next_game = self.call("card", {})["current"]
        storage.initialize()
        self.assertEqual(self.call("state")["current"], next_game)
        self.call("reset", {"confirm":False}, 400)
        self.cookie = ""
        self.call("state")
        self.call("preferences", {"genres":["Гонки"]})
        other_cookie = self.cookie
        self.cookie = token
        fresh = self.call("reset", {"confirm":True})
        self.assertNotEqual(token, self.cookie)
        self.assertIsNone(fresh["user"])
        self.assertIsNone(fresh["current"])
        self.assertFalse(fresh["configured"])
        self.assertEqual((fresh["reactions"],fresh["owned"],fresh["preferences"],fresh["saved"]), ({},[],[],[]))
        self.assertEqual([e["kind"] for e in self.call("history")["events"]], ["guest_created"])
        self.assertEqual(self.exchange("GET", "/api/history", cookie=token)[0], 401)
        self.call("login", {"name":"demo_user","password":"demo-password"}, 401)
        self.cookie = other_cookie
        self.assertEqual(self.call("state")["preferences"], ["Гонки"])

    def test_explanation_and_baseline(self):
        self.call("preferences", {"genres":[]})
        first = self.call("card", {})["current"]
        self.call("react", {"game":first,"kind":"like"})
        state = self.call("card", {})
        info = state["recommendation"]
        self.assertEqual(state["current"], "yandex-400255")
        self.assertEqual(state["baselinePosition"], 2)
        self.assertEqual(info["personalTop"][0],state["current"])
        self.assertIn("Cute Tiles: Puzzle",info["reason"])
        self.assertNotIn(first,info["fixedTop"])
        self.assertNotEqual(info["fixedTop"],info["personalTop"])
        self.assertEqual(self.call("state")["recommendation"],info)

    def test_extended_genres_and_persistence(self):
        genres = self.call("state")["genres"]
        self.assertEqual(len(genres), 7)
        self.call("preferences", {"genres": genres})
        self.assertEqual(self.call("state")["preferences"], genres)
        self.call("preferences", {"genres": ["Аркады"]})
        self.assertEqual(self.call("card", {})["current"], "yandex-580426")
        self.call("preferences", {"genres": ["Спорт"]})
        self.assertEqual(self.call("card", {})["current"], "yandex-586420")
        self.call("preferences", {"genres": ["unknown"]}, 400)

    def test_two_decks_preserve_the_other_card_and_share_likes(self):
        self.call("preferences", {"genres":[]})
        view = self.call("card", {})
        top, trend = view["current"], view["trendGame"]
        self.assertNotEqual(top, trend)
        self.assertFalse(view["trendShown"])
        for _ in range(2):
            pinned = self.call("trend-shown", {"game":trend})
        self.assertTrue(pinned["trendShown"])
        self.assertNotIn(trend, pinned["feed"])
        self.assertEqual(len([e for e in self.call("history")["events"] if e["kind"]=="impression"]), 2)
        self.call("react", {"game":top, "lane":"trend", "kind":"like"}, 409)
        self.call("react", {"game":top, "kind":"skip"})
        second = self.call("card", {})
        self.assertEqual(second["trendGame"], trend)
        self.assertNotEqual(second["current"], trend)
        after = self.call("react", {"game":trend,"lane":"trend","kind":"like"})
        self.assertEqual(after["current"],second["current"])
        self.assertNotEqual(after["trendGame"],trend)
        self.assertEqual(after["lastByLane"], {"feed":top,"trend":trend})
        self.assertEqual(self.call("state")["reactions"][trend], "like")
        undo = self.call("undo", {"game":trend})
        self.assertEqual(undo["trendGame"],trend)
        self.assertEqual(undo["current"],second["current"])
        daily = self.call("period", {"period":"day"})
        self.assertEqual(daily["trendPeriod"],"day")
        self.assertNotEqual(daily["trendGame"], trend)

    def test_change_preferences_and_undo(self):
        self.call("preferences", {"genres":[]})
        first = self.call("card", {})["current"]
        self.call("preferences", {"genres":["Головоломки"]})
        changed = self.call("card", {})
        self.assertNotIn(first, changed["feed"])
        self.assertEqual(changed["current"], "yandex-312160")
        self.call("react", {"game":changed["current"],"kind":"like"})
        self.call("card", {})
        self.call("undo", {"game":changed["current"]})
        self.assertEqual(self.call("card", {})["current"], changed["current"])
        self.call("revisit", {}, 409)

    def test_trends_count_distinct_likes_and_expire(self):
        base = self.call("trends?period=week")["items"]
        self.call("preferences", {"genres": ["Гонки"]})
        game = self.call("card", {})["current"]
        for _ in range(2):
            self.call("react", {"game":game, "kind":"like"})
        top = self.call("trends?period=day")["items"][0]
        self.assertEqual((top["id"], top["likes"]), (game, 1))
        first = self.cookie
        self.cookie = ""
        self.call("state")
        self.call("preferences", {"genres": ["Гонки"]})
        self.assertEqual(self.call("card", {})["current"], game)
        self.call("react", {"game":game, "kind":"like"})
        self.assertEqual(self.call("trends?period=day")["items"][0]["likes"], 2)
        self.call("remove-like", {"game":game})
        self.assertEqual(self.call("trends?period=day")["items"][0]["likes"], 1)
        with closing(storage.connect()) as db, db:
            db.execute("UPDATE reactions SET liked_at=strftime('%Y-%m-%dT%H:%M:%fZ','now','-2 days')")
        self.assertEqual(sum(r["likes"] for r in self.call("trends?period=day")["items"]), 0)
        self.assertEqual(self.call("trends?period=week")["items"][0]["likes"], 1)
        self.cookie = first
        self.call("reset", {"confirm":True})
        self.assertEqual(self.call("trends?period=week")["items"], base)
