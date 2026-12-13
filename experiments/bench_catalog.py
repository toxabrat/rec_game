"""Fixed, current and visual rankers. Run python -m experiments.bench_catalog."""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
SEED = 7331


def scores(order, labels):
    hits = [int(g in labels) for g in order[:5]]
    assert len(set(order[:5])) == 5
    def dcg(values):
        return sum(v/math.log2(i+2) for i, v in enumerate(values))
    return {"precision5": sum(hits)/5, "ndcg5": dcg(hits)/dcg([1]*min(5, len(labels)))}


def steam_cases():
    from .bandit_plus import dev_set, holdout
    allowed, groups = holdout()
    judged = {g for _,_,_,targets in groups for g in targets}
    support = {g for _,_,seeds,_ in groups for g in seeds}
    assert judged <= allowed and judged.isdisjoint(support | dev_set()[0])
    assert len(judged) == sum(len(targets) for _,_,_,targets in groups)
    # Same six responses regardless of the candidate set. Target membership
    # follows the pre-existing single-interest test groups, never user logs.
    for i, (name, genre, seeds, targets) in enumerate(groups):
        negatives = [other[2][0] for other in groups if other[0] != name]
        responses = [(seeds[0], "like"), (negatives[0], "skip"),
                     (seeds[1], "like"), (negatives[1], "skip"),
                     (negatives[2], "skip"), (negatives[3], "skip")]
        history = dict(reversed(responses))
        assert len(history) == 6 and judged.isdisjoint(history)
        yield i, name, [genre], history, set(targets), judged


def yandex_cases():
    inputs, test = [json.loads((ROOT/"experiments"/(key+".json")).read_text())
                    for key in ("mixed_profiles", "mixed_holdout")]
    pool = set(test["candidates"])
    assert pool.isdisjoint(inputs["support"])
    for i, row in enumerate(inputs["profiles"]):
        name = row["id"]
        history = dict(reversed(row["feedback"]))
        assert set(history) <= set(inputs["support"])
        yield i, name, row["genres"], history, set(test["labels"][name]["relevant"]), pool


def evaluate(steam):
    from backend.catalog import ENGINE
    from backend.bandit.fusion import BLEND, SHARE, FusionDeck
    from backend.bandit.plus import BanditPlus
    from backend.bandit.inputs import STEAM
    assert STEAM == steam
    model = BanditPlus(ENGINE) if steam else ENGINE
    fusion = FusionDeck(ENGINE, BLEND, SHARE)
    cases = steam_cases() if steam else yandex_cases()
    samples = []
    for i, name, genres, history, labels, judged in cases:
        assert labels and labels <= judged <= set(ENGINE.ids)
        assert not judged.intersection(history)
        # Controlled sensitivity check on Steam only. Keep the same positives,
        # add distractors, then compare orders on exactly the same candidates.
        sizes = (24, len(judged)) if steam else (len(judged),)
        for size in sizes:
            for seed in range(20 if size < len(judged) else 1):
                rng = random.Random(SEED+100*i+seed)
                candidates = labels | set(rng.sample(sorted(judged-labels), size-len(labels)))
                fixed = [g for g in ENGINE.ids if g in candidates]
                sample = dict(profile=name, size=size, seed=seed, genres=genres, history=history,
                              labels=sorted(labels), candidates=fixed, fixed=scores(fixed, labels))
                for key, ranker in (("current", model), ("fusion", fusion)):
                    t0 = perf_counter_ns()
                    if ranker is ENGINE:
                        order = ENGINE.rank(genres, history, (), candidates)
                    else:
                        order = ranker.rank(genres, history, candidates, answered=len(history),
                                            recent=list(history)[:2])[0]
                    sample[key+"_ms"] = round((perf_counter_ns()-t0)/1e6, 4)
                    assert len(fixed) == len(order) == size and set(order) == candidates
                    sample[key+"_top"] = order[:5]
                    sample[key] = scores(order, labels)
                samples.append(sample)

    def aggregate(rows):
        return {key: {metric: round(mean(row[key][metric] for row in rows), 5)
                      for metric in ("precision5", "ndcg5")} for key in ("fixed", "current", "fusion")}

    summary = []
    for size in sorted({s["size"] for s in samples}):
        rows = [s for s in samples if s["size"] == size]
        profiles = {name: aggregate([r for r in rows if r["profile"] == name])
                    for name in sorted({r["profile"] for r in rows})}
        assert len({sum(r["profile"] == p for r in rows) for p in profiles}) == 1
        summary.append(dict(candidates=size, profiles=profiles, **aggregate(rows)))
    return dict(catalog_size=len(ENGINE.ids), ranker=model.info()["method"],
                fusion_share=SHARE, seed=SEED, quality=summary, samples=samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"reports/measurements/catalog.json")
    parser.add_argument("--worker", choices=["steam", "yandex"])
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.worker:
        data = evaluate(args.worker == "steam")
    else:
        data = {}
        with tempfile.TemporaryDirectory() as tmp:
            for catalog in ("steam", "yandex"):
                path = Path(tmp)/"scores.json"
                cmd = [sys.executable, "-B", "-m", "experiments.bench_catalog",
                       "--worker", catalog, "--out", str(path)]
                subprocess.run(cmd, check=True, cwd=ROOT, env={**os.environ,"PLAYDECK_CATALOG":catalog})
                data[catalog] = json.loads(path.read_text())
                for row in data[catalog]["quality"]:
                    print(catalog, row["candidates"], len(row["profiles"]),
                          row["fixed"], row["current"], row["fusion"])
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
