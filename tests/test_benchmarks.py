"""Cross-check saved runs without making CI host a load test."""
import json
from statistics import mean
import unittest

from experiments.jury import OUT


def saved(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))


class BenchmarkTests(unittest.TestCase):
    def test_same_serving_configuration_for_each_catalog(self):
        jury = saved("jury")
        for name in ("multimodal", "components", "catalog", "discovery", "weight_check",
                     "click_timing", "click_dev", "click_context", "click_context_dev",
                     "limits", "http", "sweep"):
            data = saved(name)
            for c in ("yandex", "steam"):
                with self.subTest(report=name, catalog=c):
                    config = data["configs"][c] if "configs" in data else data[c]["config"]
                    self.assertEqual(config, jury[c]["config"])

    def test_paired_results_match_full_model(self):
        for c in ("yandex", "steam"):
            model = saved("multimodal")[c]
            rows = saved("components")[c]["final"]["samples"]
            profiles = {p["profile"]: p for p in model["profiles"]}
            self.assertEqual(len(rows), len(profiles))
            for row in rows:
                profile = profiles[row["profile"]]
                for key in ("full", "fixed", "no_visual", "no_diversity", "no_tags"):
                    expected = profile["results"]["no_tag_kernel" if key == "no_tags" else key]
                    self.assertEqual(row["results"][key]["top"], expected["top"])
            large = saved("catalog")[c]["quality"][-1]
            self.assertAlmostEqual(large["current"]["precision5"],
                                   model["summary"]["full"]["precision5"], places=5)
            self.assertEqual(saved("click_timing")[c]["summary"], model["clicks"])
            control = saved("click_context")[c]["current"]["single"]
            for metric in ("precision5", "ndcg5"):
                self.assertAlmostEqual(control[metric], model["clicks"]["live"][metric])

    def test_session_outcomes(self):
        for c, count in (("yandex", 42), ("steam", 110)):
            data = saved("discovery")[c]
            reference = set()
            for variant, rows in data["samples"].items():
                pairs = {(r["first"], r["second"]) for r in rows}
                self.assertEqual(len(rows), count)
                self.assertEqual(len(pairs), count)
                self.assertEqual(pairs, reference or pairs)
                reference = pairs
                for r in rows:
                    self.assertNotEqual(r["first"], r["second"])
                    self.assertEqual(len(r["cards"]), data["steps"])
                    self.assertEqual(len(set(r["cards"])), data["steps"])
                    self.assertTrue(all(1 <= i <= data["steps"] for i in r["hidden_steps"]))
                total = data["summary"][variant]
                self.assertEqual(total["once"], sum(bool(r["hidden_steps"]) for r in rows))
                self.assertEqual(total["twice"], sum(len(r["hidden_steps"]) >= 2 for r in rows))
                self.assertAlmostEqual(total["likes"], mean(r["likes"] for r in rows))
                self.assertAlmostEqual(total["adjacent"],
                                       mean(r["same_neighbors"] for r in rows)/(data["steps"] - 1))
