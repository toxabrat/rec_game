"""Evaluate the submitted late-fusion module and a diversity-preserving blend.
Run python -m experiments.compare_fusion from the repository root.
"""
import argparse
from itertools import permutations
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile
from time import perf_counter

from .compare_inputs import development, evaluation

# Each tuple gives the fraction of image features in the new model and
# the contribution of the new ranked list to reciprocal rank fusion.
GRID = {f"v{v}_mix{w}": (v / 100, w / 100) for w in (20, 40, 60, 80) for v in (10, 25, 50)}
REFERENCE = {"current": (.25, 0), "no_image": (0, 1), "team_first": (.25, 1),
             "team": (.25, 1), "image_only": (1, 1)}


def model_for(key, config):
    from backend.catalog import ENGINE
    from backend.bandit.fusion import FusionDeck, Weights
    v, w = config
    weights = Weights(.7*(1-v), .3*(1-v), v) if v != .25 else Weights()
    return FusionDeck(ENGINE, weights, w, first=key == "team_first")


def evaluate(model, cases, dev):
    rows, times = [], []
    for key, genres, events, pool, labels in cases:
        history = dict(reversed(events))
        assert not pool.intersection(history) and labels and labels <= pool
        start = perf_counter()
        order, _ = model.rank(genres, history, pool, recent=list(history)[:2], answered=len(history))
        times.append(1000*(perf_counter() - start))
        assert len(order) == len(pool) and set(order) == pool and len(order) >= 5
        top = order[:5]
        hits = [int(i in labels) for i in top]
        dcg = sum(v/math.log2(i+2) for i, v in enumerate(hits))
        ideal = sum(1/math.log2(i+2) for i in range(min(5,len(labels))))
        count, dist = model.diversity(top)
        rows.append(dict(profile=key, p5=sum(hits)/5, ndcg5=dcg/ideal, genres=count,
                         distance=dist, top=top))
    keys = sorted(set(r["profile"] for r in rows))
    result = {k: mean(mean(row[k] for row in rows if row["profile"] == key) for key in keys)
              for k in ("p5", "ndcg5", "genres", "distance")}
    result.update(ms=median(times), cases=len(rows))
    if not dev:
        result["rows"] = rows
    return result


def selection(dev):
    def quality(name):
        return mean(.8*d[name]["p5"]+.2*d[name]["ndcg5"] for d in dev.values())
    safe = [k for k in GRID if all(d[k]["p5"] >= d["current"]["p5"]-.01 for d in dev.values())]
    return max(safe, key=quality) if safe else "v25_mix20"


def discovery(model):
    # Same 110 ordered pairs as the previous Steam simulation. Show just
    # one unseen game, then reveal a synthetic answer for that game only.
    from .bandit_plus import holdout
    _, groups = holdout()
    found, twice, likes = 0, 0, []
    for a,b in permutations(groups, 2):
        primary = set(a[2] + a[3])
        hidden = set(b[2] + b[3]) - primary
        history = {}
        for step in range(20):
            allowed = set(model.engine.ids) - set(history)
            game = model.rank([a[1]], history, allowed, answered=step, recent=list(history)[:2])[0][0]
            assert game in allowed
            history = {game: "like" if game in primary or game in hidden else "skip", **history}
        n = len(set(history) & hidden)
        found += n > 0
        twice += n >= 2
        likes.append(sum(v == "like" for v in history.values()))
    return dict(found=found, twice=twice, pairs=len(likes), likes=mean(likes))


def worker(phase, choice, simulate):
    from backend.catalog import BY_ID, ENGINE
    from backend.bandit.inputs import STEAM
    dev = list(development(STEAM, ENGINE.ids, BY_ID))
    if phase == "dev":
        cases = dev
        configs = {**REFERENCE, **GRID}
    else:
        cases = list(evaluation(STEAM))
        dev_ids = set().union(*(c[3] | set(dict(c[2])) for c in dev))
        assert all(c[3].isdisjoint(dev_ids) for c in cases)
        configs = {**REFERENCE, "blend_no_image": (0, GRID[choice][1]), "blend": GRID[choice]}
    report = {}
    for key, config in configs.items():
        model = model_for(key, config)
        row = evaluate(model, cases, phase=="dev")
        if phase != "dev":
            prefix = []
            for n in range(1,len(cases[0][2])+1):
                prefix.append(evaluate(model, [(k,g,h[:n],p,l) for k,g,h,p,l in cases], True)["p5"])
            row["step_p5"] = prefix
            if STEAM and simulate and key in ("current","team","blend","blend_no_image"):
                row["discovery"] = discovery(model)
        report[key] = row
    return report


def run(phase, choice, simulate):
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for catalog in ("yandex","steam"):
            path = Path(tmp) / (catalog+".json")
            cmd = [sys.executable, "-B", "-m", "experiments.compare_fusion", "--worker", phase,
                   "--choice", choice, "--output", str(path)]
            if simulate:
                cmd.append("--simulate")
            subprocess.run(cmd, check=True, env={**os.environ,"PLAYDECK_CATALOG":catalog})
            result[catalog] = json.loads(path.read_text())
    print(phase, "           P5 Ya    P5 St   P5 avg   nDCG5    genres Y/S    distance Y/S")
    for key,y in result["yandex"].items():
        s = result["steam"][key]
        print(f"{key:16} {y['p5']*100:6.2f} {s['p5']*100:7.2f} {(y['p5']+s['p5'])*50:7.2f}"
              f" {(y['ndcg5']+s['ndcg5'])*50:8.2f}    {y['genres']:.2f}/{s['genres']:.2f}"
              f"      {y['distance']:.3f}/{s['distance']:.3f}", s.get("discovery", ""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("var/fusion_comparison.json"))
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--simulate", action="store_true", help="Also run 20-turn Steam discovery sessions")
    parser.add_argument("--worker", choices=("dev","test"), help=argparse.SUPPRESS)
    parser.add_argument("--choice", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        data = worker(args.worker, args.choice, args.simulate)
    else:
        dev = run("dev", "", False)
        choice = selection(dev)
        print("Selected on development cases:",choice, flush=True)
        data = dict(dev=dev, choice=choice, grid=GRID)
        if not args.dev_only:
            data["test"] = run("test", choice, args.simulate)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
