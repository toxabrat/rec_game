"""Deterministic tests of the live ranking and of evaluation isolation."""
import copy
import hashlib
import json
import unittest

from backend.catalog import BY_ID, GENRES, ENGINE, rank_feed
from backend.bandit.inputs import HERE, model_games
from backend.games import GAMES, SOURCES
from backend.recommender import CatalogIndex, direction, soft_match
from experiments.compare import INDEX, algorithms, metrics, read, validate


class RecommenderTest(unittest.TestCase):
    def test_original_model_and_catalog(self):
        originals = {
            "game_bandit.py": "56965ee13a095bf21b73f125e43b15cd52f2c3410afe312a6df8d80b8a4f8da8",
            "games.json": "cf8b8f706b2e1da7960acf7b2be317326c6f53a42524ea4bd540bd25f7f69ab7",
        }
        for file, digest in originals.items():
            self.assertEqual(hashlib.sha256((HERE / file).read_bytes()).hexdigest(), digest)
        self.assertEqual([(g["source_id"],g["title"]) for g in GAMES],
                         [(g["id"],g["title"]) for g in model_games()])
        for card, raw in zip(GAMES, model_games()):
            self.assertEqual([SOURCES[tag] for tag in card["genres"]], [name.lower() for name in raw["genres"]])
            self.assertTrue((HERE.parents[1] / "web" / card["art"][1:]).is_file())
        self.assertEqual(ENGINE.profile([], {}).beta, 0)
        self.assertTrue(set(SOURCES.values()) <= set(ENGINE.genres))

    def test_empty_and_multi_like(self):
        self.assertEqual(rank_feed([], {}, []), list(BY_ID))
        likes = {"yandex-208816":"like", "yandex-383850":"like"}
        a = rank_feed([], likes, [])
        self.assertEqual(a, rank_feed([], dict(reversed(list(likes.items()))), []))
        self.assertFalse(set(a) & set(likes))
        self.assertLess(a.index("yandex-266480"), 5)
        self.assertLess(min(a.index(i) for i in a if INDEX.primary[i]=="Головоломки"), 5)

    def test_first_dislike_is_not_a_ban(self):
        actions = {"yandex-208816":"skip"}
        ranked = rank_feed(["Гонки"], actions, [])
        self.assertNotIn("yandex-208816",ranked)
        self.assertEqual(INDEX.primary[ranked[0]],"Гонки")
        # The old centroid heuristic promoted another racer into the first four.
        # With no selected genres, the bandit keeps all five other racers eligible.
        self.assertEqual(sum(BY_ID[i]["genre"] == "Гонки" for i in rank_feed([], actions, [])), 5)
        self.assertIn("Гонки", [INDEX.primary[i] for i in INDEX.rank([],actions)[:4]])
        self.assertEqual(rank_feed([],actions,[],set()),[])
        self.assertEqual(rank_feed([],actions,[],{"yandex-383850"}),["yandex-383850"])

    def test_text_changes_order_with_constant_tags(self):
        rows = [dict(id=str(n),order=n,genre="A",description=s)
                for n,s in enumerate(("ферма урожай поле", "космос полет", "урожай поле пшеница", ""))]
        index = CatalogIndex(rows,{})
        self.assertEqual(index.rank([],{"0":"like"})[0],"2")
        self.assertEqual(len(index.rank([],{"0":"skip"},mode="hybrid")),3)
        self.assertEqual(len(index.rank([],{"0":"like","2":"skip"},mode="hybrid")),2)
        self.assertAlmostEqual(soft_match([1,1]),1)
        self.assertEqual(soft_match([]),0)
        self.assertEqual(direction({"x":{"x":0}},["x"]),{})

    def test_ownership_is_excluded(self):
        result = rank_feed([],{"yandex-208816":"like"},["yandex-383850"])
        self.assertNotIn("yandex-383850",result)
        self.assertEqual(result[0],"yandex-266480")

    def test_three_starting_profiles(self):
        self.assertEqual(rank_feed([],{},[])[0],"yandex-383850")
        self.assertEqual(rank_feed(["Гонки"],{},[])[0],"yandex-208816")
        self.assertEqual(rank_feed(["Головоломки"],{},[])[0],"yandex-383850")

    def test_split_and_methods(self):
        inputs, test = read("profiles.json"), read("holdout.json")
        pool = validate(inputs,test)
        broken = copy.deepcopy(inputs)
        broken["profiles"][0]["feedback"][0][0] = test["candidates"][0]
        with self.assertRaises(AssertionError):
            validate(broken,test)
        methods = algorithms({})
        for p in inputs["profiles"]:
            self.assertTrue(set(p["genres"])<=set(GENRES))
            args = p["genres"],dict(p["feedback"]),pool
            for name,method in methods.items():
                with self.subTest(model=name,profile=p["name"]):
                    result = method(*args)
                    self.assertEqual(len(result),len(pool))
                    self.assertEqual(set(result),pool)
                    if name=="centroid":
                        self.assertEqual(result, INDEX.rank(args[0],args[1],allowed=pool))
        self.assertEqual(metrics(list("abcde"),{"a","c"})["precision"],0.4)
