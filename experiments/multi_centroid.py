"""Offline benchmark. Run with python -m experiments.multi_centroid --runs 100."""
import argparse
import json
from itertools import combinations
from statistics import fmean

import numpy as np

from backend.adaptive import clusters, center_scores
from .compare import (BY_ID, ENGINE, INDEX, K, algorithms, latency, metrics,
                      read, summarize_latency, validate)


def dense_kernel():
    """Swap only the text features in INDEX.mix, retaining its genre and tag weights."""
    d = ENGINE.G.shape[1]
    if not np.allclose(ENGINE.X[:, -d:], np.sqrt(.3) * ENGINE.G):
        raise ValueError("Check feature layout before extracting the text block")
    text = ENGINE.X[:, :-d]
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    similarity = text @ text.T
    return INDEX.mix({i: dict(zip(ENGINE.ids, row.tolist()))
                      for i, row in zip(ENGINE.ids, similarity)})


def interleave(scores, pool):
    """Deal the best remaining item from each center once per round."""
    # Reverse starting order for ties, since the best item is popped from the end.
    queues = [sorted(reversed(pool), key=row.get) for row in scores]
    remaining = set(pool)
    available = set(range(len(scores)))
    order = []
    while remaining:
        if not available:
            available = set(range(len(scores)))
        for c in available:
            while queues[c][-1] not in remaining:
                queues[c].pop()
        c = max(available, key=lambda j: (scores[j][queues[j][-1]],
                                          -BY_ID[queues[j][-1]]["order"], -j))
        chosen = queues[c].pop()
        remaining.remove(chosen)
        available.remove(c)
        order.append(chosen)
    return order


def ranker(kernel, limit=3, alternate=False):
    def rank(genres, reactions, allowed):
        likes = [i for i in reactions if reactions[i] == "like"]
        groups = clusters(likes, kernel, limit) if limit > 1 else []
        if len(groups) <= 1:
            return INDEX.rank(genres, reactions, allowed=allowed, kernel=kernel, mode="mean")
        pool = [i for i in INDEX.games if i in allowed and i not in reactions]
        scores = center_scores(INDEX, kernel, groups, genres, reactions, pool)
        if alternate:
            return interleave(scores, pool)
        return sorted(pool, key=lambda i: max(row[i] for row in scores), reverse=True)
    return rank


def genre_cases(inputs, holdout, count):
    """Mechanics only: exhaust all genre pairs/triples, two likes per genre.
    Two negatives are the first support examples from two other genres.
    The same 28 candidates are used in each case. No test ratings go into rank().
    """
    support = inputs["support"]
    grouped = {}
    for i in support:
        grouped.setdefault(BY_ID[i]["genre"], []).append(i)
    assert len(grouped) == 7 and all(len(g) == 2 for g in grouped.values())
    profiles, labels = [], {}
    for n, genres in enumerate(combinations(grouped, count)):
        likes = [i for g in genres for i in grouped[g]]
        skips = [items[0] for g, items in grouped.items() if g not in genres][:2]
        key = str(n)
        profiles.append(dict(id=key, name=" + ".join(genres), genres=[],
                             feedback=[[i, "like"] for i in likes] + [[i, "skip"] for i in skips]))
        labels[key] = {"relevant": [i for i in holdout["candidates"] if BY_ID[i]["genre"] in genres]}
    return dict(support=support, profiles=profiles), dict(candidates=holdout["candidates"], labels=labels)


def combined_cases(inputs, holdout):
    """Reuse the manual profiles as a diagnostic, not as an independent test.
    Eligibility depends on support feedback alone: keep four distinct likes,
    reject contradictory answers. A game can fit either of the two tastes.
    """
    profiles, labels = [], {}
    for a, b in combinations(inputs["profiles"], 2):
        actions = a["feedback"] + b["feedback"]
        likes = {i for i, v in actions if v == "like"}
        skips = {i for i, v in actions if v == "skip"}
        if len(likes) != 4 or likes & skips:
            continue
        key = a["id"] + "+" + b["id"]
        profiles.append(dict(id=key, name=a["name"] + " + " + b["name"],
                             genres=sorted(set(a["genres"] + b["genres"])),
                             feedback=list(dict(actions).items())))
        relevant = [holdout["labels"][p["id"]]["relevant"] for p in (a, b)]
        labels[key] = {"relevant": sorted(set().union(*relevant))}
    return dict(support=inputs["support"], profiles=profiles), dict(candidates=holdout["candidates"], labels=labels)


def evaluate(inputs, test, methods, runs):
    pool = validate(inputs, test)
    results = {}
    for name, method in methods.items():
        rows, times = [], []
        for profile in inputs["profiles"]:
            genres, feedback = profile["genres"], dict(profile["feedback"])
            args = (genres, feedback, pool)
            ranked = method(*args)
            assert len(ranked) == len(pool) and set(ranked) == pool
            assert ranked == method(genres, dict(reversed(list(feedback.items()))), pool)
            if runs:
                times.extend(latency(method, args, runs))
            top = ranked[:K]
            relevant = set(test["labels"][profile["id"]]["relevant"])
            targets = {BY_ID[i]["genre"] for i in relevant}
            covered = {BY_ID[i]["genre"] for i in top[:3] if i in relevant}
            rows.append(dict(profile=profile["name"], top=top, hits=[i for i in top if i in relevant],
                             coverage3=len(covered)/len(targets), all3=int(covered == targets),
                             **metrics(top, relevant)))
        avg = {key: round(fmean(r[key] for r in rows), 6)
               for key in ("precision", "ndcg", "hit1", "coverage3", "all3")}
        results[name] = dict(avg, hits=sum(len(r["hits"]) for r in rows), rows=rows,
                             **(summarize_latency(times) if times else {}))
    return results


def benchmark(runs):
    original = algorithms({})
    methods = {name: original[name] for name in ("fixed", "game_bandit", "centroid")}
    methods["multi_max"] = ranker(INDEX.kernel)
    methods["multi_turns"] = ranker(INDEX.kernel, alternate=True)
    dense = dense_kernel()
    methods["dense_one"] = ranker(dense, limit=1)
    methods["dense_max"] = ranker(dense)
    methods["dense_turns"] = ranker(dense, alternate=True)
    mixed = read("mixed_profiles.json"), read("mixed_holdout.json")
    cases = {"simple": (read("profiles.json"), read("holdout.json")), "mixed": mixed,
             "combined": combined_cases(*mixed),
             "pairs": genre_cases(*mixed, 2), "triples": genre_cases(*mixed, 3)}
    report = {}
    for name, (inputs, test) in cases.items():
        result = evaluate(inputs, test, methods, runs if name == "mixed" else 0)
        report[name] = result
        print(name, len(inputs["profiles"]), "profiles,", len(test["candidates"]), "candidates")
        print("method         hits   P@5  nDCG@5   hit1    cov3    all3    median ms")
        for model, row in result.items():
            print(f"{model:13} {row['hits']:4d} {row['precision']:6.3f} {row['ndcg']:6.3f}"
                  f"  {row['hit1']:5.3f}  {row['coverage3']:6.3f}  {row['all3']:6.3f}   {row.get('median_ms','')}")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=int, default=100, help="timing repetitions on mixed profiles")
    cli.add_argument("--save", help="optional JSON file with each top five")
    options = cli.parse_args()
    if options.runs < 1:
        cli.error("runs must be positive")
    data = benchmark(options.runs)
    if options.save:
        with open(options.save, "w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write("\n")
