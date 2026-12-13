"""Dev-only sensitivity check. Nothing is written to the serving configuration."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
from statistics import mean

from .bench_catalog import scores
from .cases import development
from .jury import rank, run_both


def evaluate(steam):
    from backend.bandit.fusion import BLEND, SHARE, LateFusion, Weights, production_model
    from backend.bandit.plus import BanditPlus
    from backend.catalog import BY_ID, ENGINE

    full = production_model(ENGINE)
    samples = list(development(steam, ENGINE.ids, BY_ID))
    rows = []
    for tags, visual, share in product((.40, .65, .85), (.25, .50, .75), (.20, .40, .60)):
        weights = BLEND if visual == BLEND.visual else Weights(.7*(1-visual), .3*(1-visual), visual)
        live = (tags, visual, share) == (full.tuning.tags, BLEND.visual, SHARE)
        model = full if live else BanditPlus(
            ENGINE, replace(full.tuning, tags=tags), fusion=LateFusion(ENGINE, weights, share))
        grouped = defaultdict(list)
        for profile, genres, feedback, pool, truth in samples:
            history = dict(reversed(feedback))
            assert pool.isdisjoint(history) and len(pool) >= 5 and truth and truth <= pool
            order = rank(model, genres, history, pool)
            grouped[profile].append(scores(order, truth))
        # Equal weight per interest regardless of its number of rotations.
        metrics = {m: mean(mean(row[m] for row in group) for group in grouped.values())
                   for m in ("precision5", "ndcg5")}
        rows.append(dict(tags=tags, visual=visual, share=share, live=live, **metrics))
    assert sum(r["live"] for r in rows) == 1
    return dict(synthetic=True, development=True, config=full.info(), histories=len(samples),
                profiles=len(grouped), rows=rows)


def display(data):
    print(data["profiles"], "profiles", data["histories"], "histories")
    for row in data["rows"]:
        print(row["tags"], row["visual"], row["share"], round(row["precision5"], 5),
              round(row["ndcg5"], 5), "live" if row["live"] else "")


if __name__ == "__main__":
    run_both("experiments.weight_check", evaluate, display, "weight_check.json")
