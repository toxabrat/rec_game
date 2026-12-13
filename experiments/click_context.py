"""Offline click policies. Run python -m experiments.click_context --dev.

Use the actual rankers. Replace only their click bonus inside this isolated
process. Do not import this module from the running service.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from itertools import chain, combinations
import json
import os
from statistics import mean
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from .bench_catalog import ROOT, scores
from .click_timing import TIMES, scenarios, weights
from .jury import rank


# (weight when already liked, trust rule, item similarity, maximum multiplier)
POLICIES = {
    "current": (1., "plain", "raw", 1.),
    "off": (0., "plain", "raw", 0.),
    "dedup": (0., "plain", "raw", 1.),
    "discount": (.25, "plain", "raw", 1.),
    "neighbours": (1., "plain", "near", 1.),
    "mutual": (1., "plain", "mutual", 1.),
    "gate": (0., "contrast", "raw", 1.),
    "gate2": (0., "contrast", "raw", 2.),
    "gate4": (0., "contrast", "raw", 4.),
    "soft_gate": (.25, "contrast", "raw", 2.),
    "near_gate": (0., "contrast", "near", 2.),
    "mutual_gate": (0., "contrast", "mutual", 2.),
    "agreement": (0., "agree", "raw", 2.),
    "near_agreement": (0., "agree", "near", 2.),
    "overlap": (0., "overlap", "mutual", 1.),
    "overlap2": (0., "overlap", "mutual", 2.),
    "overlap4": (0., "overlap", "mutual", 4.),
    "overlap_like": (1., "overlap", "mutual", 2.),
    "signed": (0., "signed", "mutual", 2.),
    "signed_like": (1., "signed", "mutual", 2.),
    "mixed": (0., "mixed", "mutual", 2.),
    "pair_only": (0., "pair", "mutual", 2.),
    "hybrid": None,
}


def affinities(sim):
    # Standardize each source game's similarities using catalog features only.
    mask = ~np.eye(len(sim), dtype=bool)
    rest = sim[mask].reshape(len(sim), -1)
    z = (sim - rest.mean(axis=1)[:,None]) / np.maximum(rest.std(axis=1)[:,None], 1e-8)
    near = np.clip(z / 2, 0., 1.)
    return {"raw": np.maximum(0., sim), "near": near,
            "mutual": np.sqrt(near * near.T)}


def bonus(similarity, index, reactions, click_weights, *, features, policy):
    if policy == "hybrid":
        # Do not let a single unconfirmed click dominate the next five games.
        known, unknown = {}, {}
        for k,w in (click_weights or {}).items():
            if k in index and w > 0 and reactions.get(k) != "skip":
                (known if reactions.get(k) == "like" else unknown)[k] = w
        has_support = sum(k in index and v == "like" for k,v in reactions.items())
        evaluate = partial(bonus, similarity, index, reactions, features=features)
        return np.maximum(
            evaluate(known, policy="signed_like" if has_support >= 2 else "current"),
            evaluate(unknown, policy="mutual_gate" if len(unknown) >= 2 and has_support else "current"))
    liked_weight, rule, metric, scale = POLICIES[policy]
    if not click_weights or not scale:
        return 0.
    likes = [index[k] for k, v in reactions.items() if k in index and v == "like"]
    skips = [index[k] for k, v in reactions.items() if k in index and v == "skip"]
    if rule == "pair" and sum(k in index and k not in reactions and w > 0
                              for k,w in click_weights.items()) < 2:
        rule, metric, scale, liked_weight = "plain", "raw", 1., 1.
    out = np.zeros(len(index))
    for k, weight in click_weights.items():
        if k not in index or weight <= 0 or reactions.get(k) == "skip":
            continue
        j = index[k]
        factor = scale
        clicked_like = reactions.get(k) == "like"
        if rule in ("overlap", "signed", "mixed"):
            if clicked_like and not liked_weight:
                continue
            others = [p for p in likes if p != j]
            if not others:
                if not clicked_like:
                    out = np.maximum(out, weight * features["raw"][j])
                continue
            # The candidate must also fit a separate liked game.
            match = features["mutual"][others].max(axis=0)
            if skips and rule in ("signed", "mixed"):
                match = np.maximum(0., match - features["mutual"][skips].max(axis=0))
            factor = scale * match
            if rule == "mixed":
                factor += .25
        elif clicked_like:
            factor = liked_weight
        elif rule != "plain":
            if not likes:
                factor = 1.
            else:
                close = features["near"][j]
                positive = close[likes].max()
                negative = close[skips].max() if skips else 0.
                if rule in ("contrast", "pair"):
                    factor = .25 + (scale - .25) * max(0., positive - negative)
                else:
                    factor = .25 + (scale - .25) * positive
        out = np.maximum(out, weight * factor * features[metric][j])
    return out


def trials(history):
    liked = next(k for k in history if history[k] == "like")
    skipped = next(k for k in history if history[k] == "skip")
    for mode, game in (("liked", liked), ("interest", liked), ("noise", skipped)):
        votes = history if mode == "liked" else {k:v for k,v in history.items() if k != game}
        for time, schedule in TIMES.items():
            yield mode, time, votes, {game:weights(schedule, False)["live"]}
    # A separate stress test: two unrated games, only one of them relevant.
    votes = {k:v for k,v in history.items() if k not in (liked, skipped)}
    once = weights(TIMES["once"], False)["live"]
    back = weights(TIMES["24h"], False)["live"]
    yield "pair", "same", votes, {liked:once, skipped:once}
    yield "pair", "right", votes, {liked:back, skipped:once}
    yield "pair", "wrong", votes, {liked:once, skipped:back}


def other_pairs(history):
    """Post-selection stress test. Omit the specific pair already reported."""
    liked = next(k for k in history if history[k] == "like")
    skipped = next(k for k in history if history[k] == "skip")
    once = weights(TIMES["once"], False)["live"]
    back = weights(TIMES["24h"], False)["live"]
    for first, second in combinations(history, 2):
        if {first, second} == {liked, skipped}:
            continue
        votes = {k:v for k,v in history.items() if k not in (first, second)}
        nlike = int(history[first] == "like") + int(history[second] == "like")
        mode = ("two_skips", "other_mixed", "two_likes")[nlike]
        for a,b in ((once, once), (back, once), (once, back)):
            yield mode, f"{first}:{a}/{second}:{b}", votes, {first:a, second:b}


def aggregate(rows):
    # Each taste gets equal weight, even with unequal numbers of rotations.
    result = {}
    single = ("liked", "interest", "noise")
    for key in ("single", *dict.fromkeys(r["mode"] for r in rows)):
        groups = defaultdict(list)
        for row in rows:
            mode = row["mode"]
            if (key == "single" and mode in single) or key == mode:
                groups[row["name"]].append(row)
        result[key] = {m:mean(mean(r[m] for r in group) for group in groups.values())
                       for m in ("precision5", "ndcg5", "genres")}
    return result


def evaluate(steam, dev):
    from backend.catalog import ENGINE, BY_ID
    from backend.bandit import runtime
    from backend.bandit.fusion import production_model
    model = production_model(ENGINE)
    assert model.info()["catalog"] == ("steam" if steam else "yandex")
    features = affinities(model.sim)
    cases = list(scenarios(steam, dev, ENGINE, BY_ID))
    choice = "hybrid" if steam else "mutual"
    policies = list(POLICIES) if dev else ["current", choice]
    reference = {}
    result = {}
    for policy in policies:
        rows = []
        fn = partial(bonus, features=features, policy=policy)
        experiment = nullcontext() if policy == "current" else patch.object(runtime, "click_bonus", fn)
        with experiment:
            for i,(name, genres, history, truth, pool) in enumerate(cases):
                assert truth and truth <= pool and len(pool) >= 5 and pool.isdisjoint(history)
                cache = {}
                extra = () if dev else other_pairs(history)
                for mode, time, votes, signals in chain(trials(history), extra):
                    assert pool.isdisjoint(signals)
                    key = (tuple(votes.items()), tuple(signals.items()))
                    if key not in cache:
                        order = rank(model, genres, votes, pool, signals)
                        assert len(order) == len(pool) and set(order) == pool
                        cache[key] = order[:5]
                    top = cache[key]
                    if policy == "current":
                        reference[i, mode, time] = top
                    rows.append(dict(name=name, mode=mode, time=time,
                                     gains=sum(k in truth for k in top) -
                                           sum(k in truth for k in reference[i,mode,time]),
                                     genres=len({BY_ID[k]["genre"] for k in top}),
                                     **scores(top, truth)))
        result[policy] = aggregate(rows)
        if not dev:
            result[policy]["changes"] = [[r["name"], r["mode"], r["time"], r["gains"]]
                                         for r in rows if r["gains"]]
    return {"config": model.info(), "policies": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--catalog", choices=("steam","yandex"))
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.catalog:
        os.environ["PLAYDECK_CATALOG"] = args.catalog
        print(json.dumps(evaluate(args.catalog == "steam", args.dev)))
        return
    results = {"synthetic": True, "development": args.dev, "configs": {}}
    for catalog in ("steam","yandex"):
        cmd = [sys.executable, "-B", "-m", "experiments.click_context", "--catalog", catalog]
        if args.dev:
            cmd.append("--dev")
        run = json.loads(subprocess.check_output(
            cmd, cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS":"1"}))
        results[catalog] = run["policies"]
        results["configs"][catalog] = run["config"]
        print(catalog, "P@5 / nDCG@5 / genres / P@5 by scenario")
        columns = ["liked", "interest", "noise", "pair"]
        if not args.dev:
            columns += ["other_mixed", "two_skips", "two_likes"]
        print("policy            single   nDCG genres ", " ".join(columns))
        for key, row in results[catalog].items():
            print(f"{key:16}", *(f"{v:6.2f}" for v in
                  (row["single"]["precision5"]*100, row["single"]["ndcg5"]*100,
                   row["single"]["genres"], *(row[m]["precision5"]*100 for m in columns))))
    if args.save:
        file = "click_context_dev.json" if args.dev else "click_context.json"
        path = ROOT / "reports" / "measurements" / file
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
