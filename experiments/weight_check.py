"""Dev-only sensitivity check. Nothing is written to the serving configuration."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
from statistics import mean

from .bench_catalog import scores
from .cases import development
from .jury import rank, run_both


def evaluate(steam):
    from backend.bandit.fusion import VISUAL_SHARE, production_model
    from backend.catalog import BY_ID, ENGINE

    full = production_model(ENGINE)
    samples = list(development(steam, ENGINE.ids, BY_ID))
    rows = []
    for tags, text, share in product((.40, .65, .85), (.50, .70, .90), (.10, .20, .30)):
        live = (tags, text, share) == (full.tuning.tags, .70, VISUAL_SHARE)
        model = full if live else production_model(
            ENGINE, tuning=replace(full.tuning, tags=tags), text_share=text, visual_share=share)
        grouped = defaultdict(list)
        for profile, genres, feedback, pool, truth in samples:
            history = dict(reversed(feedback))
            assert pool.isdisjoint(history) and len(pool) >= 5 and truth and truth <= pool
            order = rank(model, genres, history, pool)
            grouped[profile].append(scores(order, truth))
        # Equal weight per interest regardless of its number of rotations.
        metrics = {m: mean(mean(row[m] for row in group) for group in grouped.values())
                   for m in ("precision5", "ndcg5")}
        rows.append(dict(tags=tags, text=text, share=share, live=live, **metrics))
    assert sum(r["live"] for r in rows) == 1
    return dict(synthetic=True, development=True, config=full.info(), histories=len(samples),
                profiles=len(grouped), rows=rows)


def display(data):
    print(data["profiles"], "profiles", data["histories"], "histories")
    for row in data["rows"]:
        print(row["tags"], row["text"], row["share"], round(row["precision5"], 5),
              round(row["ndcg5"], 5), "live" if row["live"] else "")


if __name__ == "__main__":
    run_both("experiments.weight_check", evaluate, display, "weight_check.json")
