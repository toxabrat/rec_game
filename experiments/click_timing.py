"""Paired sensitivity to synthetic click timing. Run from the repository root.
python -m experiments.click_timing --dev
python -m experiments.click_timing [--save]
"""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import json
import os
from statistics import mean
import subprocess
import sys

from backend.clicks import DAY, GRACE, click_weight, visit_gaps
from .bench_catalog import ROOT, scores, steam_cases, yandex_cases
from .cases import development
from .jury import rank

# The same timing schedules are used for both informative and misleading clicks.
TIMES = {"once": (0,), "retry": (0, 5, 90), "6h": (0, 360), "24h": (0, 1440)}
# First click / maximum weight / exponent for min(1, hours/24).
OPTIONS = {"half": (.04, .06, 1), "low_start": (.04, .12, 1),
           "linear": (.08, .12, 1), "fast": (.08, .12, .5),
           "slow": (.08, .12, 2), "double": (.16, .24, 1)}


def weights(minutes, dev):
    start = datetime(2026, 1, 1)
    events = [("g", start + timedelta(minutes=m)) for m in minutes]
    gap = visit_gaps(events)["g"]
    results = {"off": 0., "old": .12 if len(events) > 1 else .08,
               "grace": .12 if gap is not None else .08,
               "live": click_weight(gap)}
    if dev:
        fraction = gap / DAY if gap is not None else 0.
        for key, (first, cap, power) in OPTIONS.items():
            results[key] = first + (cap-first) * min(1., fraction)**power
    return results


def scenarios(steam, dev, engine, games):
    if dev:
        for name, genres, feedback, pool, truth in development(steam, engine.ids, games):
            yield name, genres, dict(reversed(feedback)), truth, pool
    else:
        for _, name, genres, history, truth, pool in (steam_cases() if steam else yandex_cases()):
            yield name, genres, history, truth, pool


def measure(steam, dev, model=None):
    from backend.catalog import ENGINE, BY_ID
    from backend.bandit.fusion import production_model
    if model is None:
        model = production_model(ENGINE)
    assert model.info()["catalog"] == ("steam" if steam else "yandex")
    schedule = {time: weights(events, dev) for time, events in TIMES.items()}
    metrics = defaultdict(list)
    n = 0
    for name, genres, history, truth, pool in scenarios(steam, dev, ENGINE, BY_ID):
        assert len(pool) >= 5 and truth and truth <= pool and pool.isdisjoint(history)
        n += 1
        liked = next(k for k in history if history[k] == "like")
        skipped = next(k for k in history if history[k] == "skip")
        for mode, game in (("liked", liked), ("interest", liked), ("noise", skipped)):
            # An unrated click replaces the feedback on this game in BOTH arms.
            votes = history if mode == "liked" else {k:v for k,v in history.items() if k != game}
            cache = {}
            for time, policies in schedule.items():
                for policy, value in policies.items():
                    if value not in cache:
                        signals = {game:value} if value else {}
                        order = rank(model, genres, votes, pool, signals)
                        assert len(order) == len(pool) and set(order) == pool
                        cache[value] = scores(order, truth)
                    metrics[name, mode, time, policy].append(cache[value])

    # Equal weight per profile, independently of how many seed rotations it has.
    rows = []
    for (profile, mode, time, policy), repeats in metrics.items():
        rows.append(dict(profile=profile, mode=mode, time=time, policy=policy,
                         **{k:mean(r[k] for r in repeats) for k in repeats[0]}))
    summary = {}
    for policy in next(iter(schedule.values())):
        block = [row for row in rows if row["policy"] == policy]
        summary[policy] = {k:mean(row[k] for row in block) for k in ("precision5", "ndcg5")}
        for mode in ("liked", "interest", "noise"):
            summary[policy][mode] = mean(r["precision5"] for r in block if r["mode"] == mode)
    return dict(config=model.info(), histories=n, profiles=len({r["profile"] for r in rows}),
                weights=schedule, summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--catalog", choices=("steam","yandex"))
    args = parser.parse_args()
    if args.catalog:
        os.environ["PLAYDECK_CATALOG"] = args.catalog
        print(json.dumps(measure(args.catalog == "steam", args.dev)))
        return
    data = {"synthetic": True, "development": args.dev, "grace_hours": GRACE.total_seconds()/3600,
            "minutes": TIMES}
    for catalog in ("steam","yandex"):
        cmd = [sys.executable, "-B", "-m", "experiments.click_timing", "--catalog", catalog]
        result = subprocess.check_output(cmd + (["--dev"] if args.dev else []), cwd=ROOT,
                                         env={**os.environ, "OPENBLAS_NUM_THREADS":"1"})
        data[catalog] = json.loads(result)
        print(catalog, data[catalog]["profiles"], "profiles,", data[catalog]["histories"], "histories")
        print("policy       P@5   nDCG@5   liked    interest  noise (%)")
        for policy, values in data[catalog]["summary"].items():
            print(f"{policy:10}", *(f"{value*100:7.3f}" for value in values.values()))
    print("Mean across catalogs, P@5 (%)")
    for key in data["steam"]["summary"]:
        print(key, round(100*mean(data[c]["summary"][key]["precision5"] for c in ("steam","yandex")), 3))
    if args.save:
        file = "click_dev.json" if args.dev else "click_timing.json"
        if args.dev:
            for catalog in ("steam", "yandex"):
                del data[catalog]["rows"]
        path = ROOT / "reports" / "measurements" / file
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
