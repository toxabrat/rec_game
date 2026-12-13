"""Contracts shared by the WSGI server and single-request client."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from werkzeug.test import Client

from backend import storage
from backend.bandit.runtime import click_bonus
from server import Application


class SwipeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"PLAYDECK_DB": str(Path(tmp.name)/"test.sqlite3")})
        env.start()
        self.addCleanup(env.stop)
        storage.initialize()
        self.app = Application(metrics=True)
        self.client = Client(self.app)
        self.assertTrue(self.client.get("/api/state").json["supportsSwipe"])
        self.client.post("/api/preferences", json={"genres": []})
        self.game = self.client.post("/api/card", json={}).json["current"]

    def test_compact_response_retry_and_stale_account(self):
        payload = {"game": self.game, "kind": "like"}
        self.assertEqual(self.client.post("/api/swipe", json=dict(payload, activeUser="old")).status_code, 409)
        data = self.client.post("/api/swipe", json=payload).json
        self.assertNotIn("catalog", data)
        self.assertNotEqual(data["current"], self.game)
        self.assertEqual(data["reactions"], {self.game: "like"})
        self.assertEqual(self.client.post("/api/swipe", json=payload).json["current"], data["current"])
        full = self.client.get("/api/state").json
        for key in ("current", "reactions", "feed", "trendGame", "recommendation"):
            self.assertEqual(data[key], full[key])
        self.assertIn("catalog", full)
        events = self.client.get("/api/history").json["events"]
        self.assertEqual(sum(r["kind"] == "like" for r in events), 1)
        self.assertEqual(sum(r["kind"] == "impression" for r in events), 2)

    def test_new_and_legacy_clients_show_same_games_across_rounds(self):
        other = Client(self.app)
        other.get("/api/state")
        other.post("/api/preferences", json={"genres":[]})
        for i in range(len(storage.GAMES)+2):
            expected = other.post("/api/card", json={}).json["current"]
            self.assertEqual(self.game, expected)
            payload = {"game": expected, "kind": "skip" if i%3 else "like"}
            other.post("/api/react", json=payload)
            data = self.client.post("/api/swipe", json=payload).json
            self.game = data["current"]
            self.assertEqual(data["roundStarted"], i+1 == len(storage.GAMES))

    def test_concurrent_retry_one_impression(self):
        token = self.client.get_cookie(self.app.cookie_name).value
        gate = threading.Barrier(4)
        def post(_):
            c = Client(self.app)
            c.set_cookie(self.app.cookie_name, token)
            gate.wait(timeout=5)
            response = c.post("/api/swipe", json={"game": self.game,"kind": "skip"})
            self.assertEqual(response.status_code, 200)
            return response.json["current"]
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(len(set(pool.map(post, range(4)))), 1)
        with closing(storage.connect()) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='impression'").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='skip'").fetchone()[0], 1)

    def test_readiness_and_metrics(self):
        self.assertTrue(self.client.get("/healthz").json["ok"])
        self.assertEqual(Client(Application()).get("/metrics").status_code, 404)
        self.assertIn(b"playdeck_request_seconds_count", self.client.get("/metrics").data)
        secure = Client(Application(secure=True)).get("/api/state")
        self.assertIn("Secure", secure.headers["Set-Cookie"])

    def test_strict_genres_persist_and_scope_rounds(self):
        genre = "Гонки"
        matches = {g["id"] for g in storage.GAMES if genre in g["genres"]}
        prefs = {"genres": [genre], "strictGenres": True}
        self.client.post("/api/preferences", json=prefs)
        seen = set()
        data = self.client.post("/api/card", json={}).json
        self.assertTrue(self.client.get("/api/state").json["strictGenres"])
        self.assertEqual(data["deckSize"], len(matches))
        self.assertNotIn(data["trendGame"], matches)
        for _ in matches:
            self.assertNotIn(data["current"], seen)
            seen.add(data["current"])
            data = self.client.post("/api/swipe", json={"game": data["current"], "kind": "skip"}).json
        self.assertEqual(seen, matches)
        self.assertTrue(data["roundStarted"])
        self.assertIn(data["current"], matches)
        full = self.client.post("/api/preferences", json={"genres": []}).json
        self.assertFalse(full["strictGenres"])
        self.assertEqual(full["deckSize"], len(storage.GAMES))
        self.assertNotIn(self.game, full["feed"])
        self.assertEqual(self.client.post("/api/preferences", json={"genres": [], "strictGenres": 1}).status_code, 400)

    def test_external_clicks_are_weak_and_capped(self):
        target = next(game["id"] for game in storage.GAMES if game["id"] != self.game)
        before = self.client.get("/api/state").json
        self.client.get("/play/" + target + "?from=baseline")
        self.assertEqual(self.client.get("/api/state").json["feed"], before["feed"])
        with patch("backend.bandit.runtime.click_bonus", wraps=click_bonus) as boost:
            for i, origin in enumerate(("feed", "collection", "collection"), 1):
                self.assertEqual(self.client.get("/play/" + target + "?from=" + origin).status_code, 302)
                after = self.client.get("/api/state").json
                self.assertEqual(boost.call_args.args[-1], {target: min(2, i)})
                self.assertEqual(after["current"], before["current"])
                self.assertFalse(after["reactions"])
            self.assertNotEqual(before["feed"], after["feed"])
        self.assertEqual(storage.ENGINE.rank([], {target:"skip"}, (), clicks={target:2}),
                         storage.ENGINE.rank([], {target:"skip"}, ()))
        self.client.post("/api/reset", json={"confirm":True})
        self.assertEqual(self.client.get("/api/state").json["feed"], storage.ENGINE.ids)

    def test_writer_rollback_releases_queue_and_keeps_profiles_isolated(self):
        with closing(storage.connect()) as db:
            with self.assertRaises(RuntimeError):
                with self.app.write_transaction(db):
                    db.execute("INSERT INTO profiles(name) VALUES('rolled-back')")
                    raise RuntimeError("cancel write")
            self.assertIsNone(db.execute("SELECT id FROM profiles WHERE name='rolled-back'").fetchone())
        self.assertFalse(self.app.writer.locked())
        gate = threading.Barrier(6)

        def answer(i):
            client = Client(self.app)
            client.get("/api/state")
            client.post("/api/preferences", json={"genres": []})
            game = client.post("/api/card", json={}).json["current"]
            gate.wait(timeout=5)
            kind = "like" if i % 2 else "skip"
            data = client.post("/api/swipe", json={"game": game, "kind": kind}).json
            self.assertEqual(data["reactions"], {game: kind})
            return game

        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(set(pool.map(answer, range(6))), {self.game})
        self.assertFalse(self.client.get("/api/state").json["reactions"])
        rows = self.client.get("/api/trends?period=day").json["items"]
        self.assertEqual((rows[0]["id"], rows[0]["likes"]), (self.game, 3))
