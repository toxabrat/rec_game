"""Steam 200. Run as .venv/bin/python -m experiments.bandit_plus [--dev]."""
import argparse
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import os
from statistics import mean
from time import perf_counter

os.environ["PLAYDECK_CATALOG"] = "steam"
from backend.catalog import ENGINE
from backend.bandit.plus import BanditPlus, Tuning

HERE = Path(__file__).parent
IDS = ENGINE.ids
LIMIT = 20


def ids(seq):
    return ["steam-" + str(n) for n in seq]


def dev_set():
    cases = json.loads((HERE / "steam_dev.json").read_text())["cases"]
    pool = set(ids(n for c in cases for n in c["like"] + c["targets"]))
    groups = [(c["key"], c["genres"][0], ids(c["like"]), ids(c["targets"]))
              for c in cases if len(c["genres"]) == 1]
    assert len(pool) == 111 and pool <= set(IDS)
    return pool, groups


def holdout():
    data = json.loads((HERE / "steam_holdout.json").read_text())
    groups = [(c["key"], c["genre"], ids(c["seeds"]), ids(c["relevant"])) for c in data]
    labels = [i for _, _, seeds, rel in groups for i in seeds + rel]
    assert len(labels) == len(set(labels)) and set(labels) <= set(IDS)
    candidates = set(IDS) - dev_set()[0] - {i for _, _, seeds, _ in groups for i in seeds}
    assert all(set(rel) <= candidates and len(seeds) >= 2 for _, _, seeds, rel in groups)
    return candidates, groups


def rank(model, genre, history, pool):
    allowed = pool.difference(history)
    if model is None:
        return [i for i in IDS if i in allowed]
    if model is ENGINE:
        return ENGINE.rank(genre, history, (), allowed)
    return model.rank(genre, history, allowed, answered=len(history), recent=list(history)[:2])[0]


def single_targets(model, groups, pool, cold=False):
    """First predeclared relevant ID is the target. Censor misses at 21."""
    solo = []
    for _, genre, seeds, relevant in groups:
        history = {}
        for step in range(1, LIMIT + 1):
            game = rank(model, [] if cold else [genre], history, pool)[0]
            if game == relevant[0]:
                break
            history = {game: "like" if game in seeds + relevant else "skip", **history}
        else:
            step = LIMIT + 1
        solo.append(step)
    return solo


def simulate(model, groups, pool, output=False):
    # No access to future responses. Only judge a card after it reaches the top.
    runs = []
    for a, b in permutations(groups, 2):
        primary = set(a[2] + a[3])
        hidden = set(b[2] + b[3]) - primary
        history, steps = {}, []
        for _ in range(LIMIT):
            game = rank(model, [a[1]], history, pool)[0]
            reaction = "like" if game in primary | hidden else "skip"
            history = {game: reaction, **history}
            steps.append((game, "hidden" if game in hidden else "primary" if game in primary else "skip"))
        hits = [n for n, (_, label) in enumerate(steps, 1) if label == "hidden"]
        runs.append(dict(primary=a[0], hidden=b[0], hits=hits,
                         likes=sum(v == "like" for v in history.values()), steps=steps))
    solo = single_targets(model, groups, pool)
    results = dict(n=len(runs), first=sum(bool(r["hits"]) for r in runs),
                   second=sum(len(r["hits"]) >= 2 for r in runs),
                   likes=round(mean(r["likes"] for r in runs), 3),
                   soloHits=sum(n <= LIMIT for n in solo), soloRank=round(mean(solo), 2))
    if output:
        cold = single_targets(model, groups, pool, cold=True)
        results.update(solo=solo, cold=cold, coldHits=sum(n <= LIMIT for n in cold), runs=runs)
    return results


def precision(model, groups, candidates):
    # Same test set, only feedback IDs outside test. Equal weight per ordered pair.
    scores, times = [], []
    for a, b in permutations(groups, 2):
        others = [g[2][0] for g in groups if g not in (a, b)]
        feedback = [(a[2][0], "like"), (others[0], "skip"), (a[2][1], "like"),
                    (b[2][0], "like"), (others[1], "skip"), (b[2][1], "like")]
        history = dict(reversed(feedback))
        relevant = set(a[3] + b[3])
        assert relevant <= candidates and not candidates.intersection(history)
        start = perf_counter()
        top = rank(model, [a[1]], history, candidates)[:5]
        times.append(1000 * (perf_counter() - start))
        assert len(set(top)) == 5
        scores.append(dict(primary=a[0], hidden=b[0], top=top,
                           p5=len(set(top) & relevant) / 5,
                           secondary=len(set(top) & set(b[3]))))
    return dict(candidates=len(candidates), p5=round(mean(r["p5"] for r in scores), 4),
                secondary=sum(r["secondary"] > 0 for r in scores),
                ms=round(mean(times), 3), pairs=scores)


def variants():
    plain = Tuning(.20, 0, 0, 0, 0, 0, False)
    tags = replace(plain, tags=.35)
    varied = replace(tags, variety=.10)
    follow = replace(varied, follow=.4)
    yield "prior", plain
    yield "tags", tags
    yield "variety", varied
    yield "follow", follow
    for p in (4, 5, 6):
        yield f"period{p}", replace(follow, period=p)
    for n in (2, 3):
        yield f"skips{n}", replace(follow, after_skips=n)
        yield f"both{n}", replace(follow, period=5, after_skips=n)

    for p in (4, 5, 6):
        for reach in (.35, .65, .95):
            yield f"open{p}-{reach}", replace(follow, period=p, after_skips=2, on_likes=True, reach=reach)
    for tags_weight in (0, .2, .5, .65):
        yield f"tags{tags_weight}", replace(follow, period=5, after_skips=2, on_likes=True, tags=tags_weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dev:
        pool, groups = dev_set()
        models = [("original", ENGINE)] + [(n, BanditPlus(ENGINE, cfg)) for n, cfg in variants()]
    else:
        candidates, groups = holdout()
        pool = set(IDS)
        models = [("fixed", None), ("original", ENGINE), ("plus", BanditPlus(ENGINE))]
    report = {}
    for name, model in models:
        results = simulate(model, groups, pool, output=not args.dev)
        print(name, {k: v for k, v in results.items() if k != "runs"}, flush=True)
        if args.dev:
            results["tuning"] = model.info().get("tuning")
        else:
            results["holdout"] = precision(model, groups, candidates)
            print("  holdout", {k: v for k, v in results["holdout"].items() if k != "pairs"}, flush=True)
        report[name] = results
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
