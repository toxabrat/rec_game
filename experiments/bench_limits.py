"""CPU-only timing of the default ranker. Run python -m experiments.bench_limits."""
import argparse
from copy import copy
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 7331
WARMUP = 3
LIMIT = 200


def performance_snapshot(n):
    from backend.bandit import fusion, plus
    from backend.catalog import ENGINE, GAMES
    if n == len(GAMES):
        model = fusion.production_model(ENGINE)
        return model.engine, model
    # Replicate only cached features and identity metadata. This fixture has no
    # relevance labels and is used exclusively for timing and memory accounting.
    engine = copy(ENGINE)
    slots = np.arange(n) % len(GAMES)
    engine.ids = ENGINE.ids + [f"fixture-{i}" for i in range(len(GAMES), n)]
    engine.index = {key: i for i, key in enumerate(engine.ids)}
    engine.titles = {k: GAMES[j]["title"] for k, j in zip(engine.ids, slots)}
    engine.primary = [ENGINE.primary[i] for i in slots]
    engine.G = ENGINE.G[slots]
    games = [dict(GAMES[j], id=key) for key, j in zip(engine.ids, slots)]
    text, visual, _ = fusion.features()
    features = (text[slots], visual[slots], n)
    with patch.object(plus, "GAMES", games), patch.object(fusion, "features", return_value=features):
        model = fusion.production_model(engine)
    return model.engine, model


def evaluate(engine, model, count, repeats):
    from backend.bandit import game_bandit, game_bandit_late_fusion as lf
    from backend.games import GENRES
    names = list(engine.ids)
    random.Random(SEED).shuffle(names)
    sequence = [(g, "like" if i%3 == 0 else "skip") for i, g in enumerate(names[:count])]
    history = dict(reversed(sequence))
    pool = set(engine.ids) - history.keys()
    times, solves = [], []

    def rank():
        return model.rank([GENRES[0]], history, pool, answered=count, recent=list(history)[:2])[0]

    for _ in range(WARMUP):
        expected = rank()
    assert len(expected) == len(pool) and set(expected) == pool
    for _ in range(repeats):
        start = perf_counter_ns()
        order = rank()
        times.append((perf_counter_ns()-start)/1e6)
        assert order == expected

    # Instrument separately to avoid inflating the wall time numbers above.
    def wrapped(fn):
        def timed(*args, **kwargs):
            t = perf_counter_ns()
            value = fn(*args, **kwargs)
            solves.append((perf_counter_ns()-t)/1e6)
            return value
        return timed

    totals = []
    with patch.object(game_bandit, "uncertainty", wrapped(game_bandit.uncertainty)), \
         patch.object(lf, "uncertainty", wrapped(lf.uncertainty)):
        for _ in range(7):
            solves.clear()
            assert rank() == expected
            totals.append(sum(solves))
    return dict(history=count, repeats=repeats, p50_ms=round(median(times), 3),
                p95_ms=round(sorted(times)[math.ceil(.95*repeats)-1], 3),
                uncertainty_ms=round(median(totals), 3), calls=len(solves),
                rank_ms=[round(v, 4) for v in times])


def measure(size):
    from backend.catalog import GAMES
    engine, model = performance_snapshot(size)
    arrays = [engine.K, engine.S, model.sim, model.tags]
    for m in model.fusion.modalities:
        arrays.extend([m.S, m.K])
    # Linear BGE features share S and K. Count each allocation only once.
    arrays = list({id(a): a for a in arrays}.values())
    assert all(x.shape == (size, size) for x in arrays)
    result = dict(size=size, synthetic_catalog=size>len(GAMES), matrices=len(arrays),
                  matrices_MB=sum(x.nbytes for x in arrays)/1e6, points=[])
    for count in (6, 20, 35, 50, 150, 300, 500, 750, 1000, 1500, 2000, 3000):
        if count >= size:
            break
        row = evaluate(engine, model, count, 101 if size <= 200 else 40)
        result["points"].append(row)
        print(size, count, "p50", row["p50_ms"], "p95", row["p95_ms"],
              "uncertainty p50", row["uncertainty_ms"], file=sys.stderr, flush=True)
        if row["p95_ms"] >= LIMIT:
            break
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"reports/measurements/limits.json")
    parser.add_argument("--worker", choices=["yandex", "steam"])
    args = parser.parse_args()
    if args.worker:
        os.environ["PLAYDECK_CATALOG"] = args.worker
        from backend.catalog import ENGINE
        from backend.bandit.fusion import production_model
        print(args.worker, file=sys.stderr)
        rows = [measure(n) for n in sorted({len(ENGINE.ids), 200, 1000, 3000, 5000})]
        print(json.dumps(dict(config=production_model(ENGINE).info(), measurements=rows)))
        return
    report = dict(platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, seed=SEED, warmup=WARMUP, stopping_p95_ms=LIMIT)
    for catalog in ("yandex", "steam"):
        out = subprocess.check_output([sys.executable, "-B", "-m", "experiments.bench_limits",
                                       "--worker", catalog], cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
        report[catalog] = json.loads(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
