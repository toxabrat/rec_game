"""Keep the jury experiment reproducible and isolate evaluation labels from ranking."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from experiments import jury


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_jury_in_both_catalogs(self):
        saved = json.loads((jury.OUT / "jury.json").read_text(encoding="utf-8"))
        for catalog, source, check in (
            ("steam", "jury_steam.json", "jury_steam_labels.json"),
            ("yandex", "profiles.json", "holdout.json"),
        ):
            with self.subTest(catalog=catalog):
                test = jury.read(check)
                pool = set(test["candidates"])
                data = json.loads(subprocess.check_output(
                    [sys.executable, "-B", "-m", "experiments.jury", "--catalog", catalog],
                    cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}))
                self.assertEqual(data["k"], 5)
                self.assertEqual(len(data["profiles"]), 3)
                self.assertTrue(pool.isdisjoint(jury.read(source)["support"]))
                fixed = data["profiles"][0]["fixed"]["top"]
                for i, row in enumerate(data["profiles"]):
                    self.assertEqual(row["fixed"]["top"], fixed)
                    self.assertEqual(row["candidates"], len(pool))
                    self.assertTrue(pool.isdisjoint(dict(row["feedback"])))
                    for name in ("fixed", "model"):
                        top = row[name]["top"]
                        self.assertEqual(len(set(top)), 5)
                        self.assertTrue(pool.issuperset(top))
                        self.assertEqual(row[name]["precision5"], len(set(top) & set(row["relevant"])) / 5)
                        self.assertGreater(row[name]["ms"], 0)
                        self.assertEqual(top, saved[catalog]["profiles"][i][name]["top"])
                for name in ("fixed", "model"):
                    mean = sum(p[name]["precision5"] for p in data["profiles"]) / 3
                    self.assertAlmostEqual(data["mean"][name]["precision5"], mean)

    def test_visual_comparison_uses_the_served_model(self):
        saved = json.loads((jury.OUT / "multimodal.json").read_text(encoding="utf-8"))
        jury_results = json.loads((jury.OUT / "jury.json").read_text(encoding="utf-8"))
        for catalog in ("yandex", "steam"):
            with self.subTest(catalog=catalog):
                data = json.loads(subprocess.check_output(
                    [sys.executable, "-B", "-m", "experiments.multimodal", "--catalog", catalog],
                    cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}))
                self.assertEqual(data["config"], jury_results[catalog]["config"])
                self.assertEqual(data["config"]["catalog"], catalog)
                self.assertGreater(data["config"]["weights"]["visual"], 0)
                self.assertGreater(data["summary"]["no_visual"]["changed"], 0)
                for key, summary in data["summary"].items():
                    hits = 0
                    for row in data["profiles"]:
                        top = row["results"][key]["top"]
                        self.assertEqual(len(set(top)), 5)
                        self.assertTrue(set(top).isdisjoint(row["history"]))
                        hits += len(set(top).intersection(row["labels"]))
                    self.assertEqual(summary["hits"], hits)
                    self.assertAlmostEqual(summary["precision5"], hits / (5 * len(data["profiles"])))
                    self.assertEqual(hits, saved[catalog]["summary"][key]["hits"])

    def test_labels_only_affect_scoring(self):
        # The default test process runs the Yandex catalog.
        originals = {name: jury.read(name) for name in ("profiles.json", "holdout.json")}
        with patch.object(jury, "REPEATS", 1), patch.object(jury, "read", side_effect=originals.__getitem__):
            first = jury.trial(False)["profiles"]
            test = originals["holdout.json"]
            for row, profile in zip(first, originals["profiles.json"]["profiles"]):
                # Pick five new targets strictly outside both returned lists.
                shown = set(row["fixed"]["top"] + row["model"]["top"])
                test["labels"][profile["id"]]["relevant"] = [k for k in test["candidates"] if k not in shown][:5]
            second = jury.trial(False)["profiles"]
        for before, after in zip(first, second):
            for name in ("fixed", "model"):
                self.assertEqual(before[name]["top"], after[name]["top"])
                self.assertEqual(after[name]["precision5"], 0)
