"""Profile the actual Steam Bandit+ rank() on CPU. No requests or disk IO in timers."""
import argparse
import copy
import json
import math
import os
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

os.environ["PLAYDECK_CATALOG"] = "steam"
from backend.bandit import game_bandit, plus
from backend.catalog import ENGINE, GAMES

ROOT = Path(__file__).resolve().parents[1]
SEED = 7331


def performance_snapshot(n):
    if n == len(GAMES):
        return ENGINE, plus.BanditPlus(ENGINE)
    # Performance fixture only. Distinct slots repeat the real feature vectors.
    # No requests, profiles, model weights or catalog files are overwritten.
    engine = copy.copy(ENGINE)
    slots = np.arange(n) % len(GAMES)
    engine.ids = ENGINE.ids + [f"fixture-{i}" for i in range(len(GAMES), n)]
    engine.index = {key:i for i,key in enumerate(engine.ids)}
    engine.primary = [ENGINE.primary[i] for i in slots]
    engine.X, engine.G = ENGINE.X[slots], ENGINE.G[slots]
    ix = np.ix_(slots, slots)
    engine.S, engine.K = ENGINE.S[ix], ENGINE.K[ix]
    games = [dict(GAMES[j], id=engine.ids[i]) for i,j in enumerate(slots)]
    with patch.object(plus, "GAMES", games):
        model = plus.BanditPlus(engine)
    return engine, model


def rank(model, genres, history, pool):
    return model.rank(genres, history, pool, answered=len(history), recent=list(history)[:2])[0]


def evaluate(engine, model, count, repeats):
    names = list(engine.ids)
    random.Random(SEED).shuffle(names)
    history = {g: "like" if i%3 == 0 else "skip" for i,g in enumerate(names[:count])}
    pool = set(engine.ids)-history.keys()
    times, solves = [], []
    original = game_bandit.uncertainty

    def timed(*args):
        t = perf_counter_ns()
        value = original(*args)
        solves.append((perf_counter_ns()-t)/1e6)
        return value

    for _ in range(3):
        rank(model, ["Adventure"], history, pool)
    with patch.object(game_bandit, "uncertainty", timed):
        for _ in range(repeats):
            start = perf_counter_ns()
            order = rank(model, ["Adventure"], history, pool)
            times.append((perf_counter_ns()-start)/1e6)
            assert len(order) == len(pool) and set(order) == pool
    return dict(history=count, median_ms=round(median(times), 2),
                p95_ms=round(sorted(times)[math.ceil(.95*repeats)-1], 2),
                uncertainty_ms=round(median(solves), 2) if solves else 0,
                rank_ms=[round(v, 3) for v in times])


def measure(size, repeats):
    engine, model = performance_snapshot(size)
    arrays = [engine.K, engine.S, model.sim, model.tags]
    result = dict(size=size, synthetic_catalog=size>200,
                  matrices_MB=sum(x.nbytes for x in arrays)/1e6, points=[])
    for count in (6, 50, 150, 300, 500, 750, 1000, 1500, 2000, 3000):
        if count >= size:
            break
        row = evaluate(engine, model, count, repeats)
        result["points"].append(row)
        print(size, count, "p50", row["median_ms"], "p95", row["p95_ms"],
              "uncertainty p50", row["uncertainty_ms"], flush=True)
        if row["p95_ms"] >= 200:
            break
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"reports/measurements/limits.json")
    args = parser.parse_args()
    report = dict(platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, ranker="bandit_plus", beta=0, seed=SEED,
                  warmup=3, repeats=40, stopping_p95_ms=200, measurements=[])
    for size in (200, 1000, 3000, 5000):
        report["measurements"].append(measure(size, report["repeats"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
