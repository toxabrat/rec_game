"""Adaptive ranking and app-level dealing, separate from the bandit defaults."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import storage
from backend.adaptive import AdaptiveRanker, rotate_interests
from backend.games import BY_ID


class AdaptiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = AdaptiveRanker()

    def test_thresholds_and_reproducibility(self):
        games = ["yandex-383850", "yandex-208816", "yandex-312160", "yandex-208807",
                 "yandex-96447", "yandex-96445"]
        modes = ["genres", "centroid", "centroid", "centroid", "multi_max", "multi_turns", "multi_max"]
        for n, mode in enumerate(modes):
            likes = dict.fromkeys(games[:n], "like")
            allowed = set(BY_ID) - set(likes)
            feed, meta = self.model.rank(["Гонки"], likes, allowed, answered=n)
            self.assertEqual(meta["mode"], mode)
            self.assertEqual(len(meta["groups"]), [0, 1, 1, 1, 2, 3, 3][n])
            self.assertEqual(set(feed), allowed)
            self.assertEqual(len(feed), len(allowed))
            self.assertEqual(feed, self.model.rank(["Гонки"], dict(reversed(list(likes.items()))),
                                                   allowed, answered=n)[0])
            if n < 4:
                self.assertEqual(feed, self.model.index.rank(["Гонки"], likes, allowed=allowed))

    def test_one_interest_remains_one(self):
        liked = dict.fromkeys([i for i in BY_ID if BY_ID[i]["genre"] == "Гонки"], "like")
        _, info = self.model.rank([], liked, set(BY_ID) - set(liked))
        self.assertEqual(info["mode"], "centroid")

    def test_turn_respects_pin_and_priority(self):
        center = {"a":0, "b":0, "c":1, "d":2}
        def deal(current=None, saved=()):
            return rotate_interests(["a", "c", "d"], center, ["b", "c"], 5,
                                    current, lambda i: i in saved)
        self.assertEqual(deal()[0], "d")
        self.assertEqual(deal("a")[0], "a")
        self.assertEqual(deal(saved={"d"})[0], "c")

    def test_session_and_repeat(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
            "PLAYDECK_DB": str(Path(temp) / "test.sqlite3")
        }):
            storage.initialize()
            db = storage.connect()
            try:
                profile, _ = storage.guest(db)
                other, _ = storage.guest(db)
                db.execute("UPDATE profiles SET configured=1")
                for key in ["yandex-383850", "yandex-208816", "yandex-312160", "yandex-208807"]:
                    db.execute("INSERT INTO reactions(profile,game,kind) VALUES(?,?,'like')", (profile,key))
                    db.execute("INSERT INTO seen VALUES(?,?)", (profile, key))
                    storage.event(db, profile, "like", key, "feed")
                pinned = storage.draw_card(db, profile, self.model)
                self.assertEqual(pinned["recommendation"]["mode"], "multi_max")
                game = pinned["current"]
                db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
                db.execute("INSERT INTO reactions(profile,game,kind) VALUES(?,?,'skip')", (profile,game))
                storage.event(db, profile, "skip", game, "feed")
                storage.event(db, profile, "skip", pinned["trendGame"], "trend")
                turn = storage.draw_card(db, profile, self.model)
                self.assertEqual(turn["recommendation"]["mode"], "multi_turns")
                self.assertEqual(turn["recommendation"]["position"], 6)
                self.assertEqual(storage.draw_card(db, profile, self.model)["feed"], turn["feed"])
                self.assertEqual(storage.state(db, other, self.model)["recommendation"]["mode"], "genres")
                db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
                db.executemany("INSERT OR IGNORE INTO seen VALUES(?,?)", [(profile,i) for i in BY_ID])
                again = storage.draw_card(db, profile, self.model)
                self.assertTrue(again["roundStarted"])
                self.assertEqual(again["recommendation"]["likes"], 4)
                self.assertEqual(len(again["feed"]), len(BY_ID))
            finally:
                db.close()
