"""Paired checks on the default server model, without real accounts or live traffic."""
from copy import copy
from dataclasses import replace
from statistics import mean

from . import click_timing
from .bench_catalog import scores, steam_cases, yandex_cases
from .jury import rank, run_both


def evaluate(steam):
    from backend.bandit.fusion import BLEND, production_model
    from backend.bandit.plus import BanditPlus
    from backend.catalog import BY_ID, ENGINE

    full = production_model(ENGINE)
    assert full.info()["catalog"] == ("steam" if steam else "yandex")
    no_tags = copy(full)
    no_tags.tuning = replace(full.tuning, tags=0)
    # Remove the explicit tag kernel. BGE still sees the same game_text.
    no_tags.sim = full.fusion.blend(ENGINE.S, full.fusion.similarity())
    relevance = copy(full)
    relevance.tuning = replace(full.tuning, variety=0, period=0, after_skips=0)
    models = {
        "fixed": None,
        "previous": BanditPlus(ENGINE) if steam else ENGINE,
        "no_visual": production_model(ENGINE, weights=replace(BLEND, visual=0)),
        "no_tag_kernel": no_tags,
        "no_diversity": relevance,
        "full": full,
    }
    rows = []
    for _, name, genres, history, truth, pool in (steam_cases() if steam else yandex_cases()):
        assert len(pool) >= 5 and pool.isdisjoint(history) and truth and truth <= pool
        results = {}
        for key, model in models.items():
            order = rank(model, genres, history, pool)
            assert len(order) == len(pool) and set(order) == pool
            top = order[:5]
            results[key] = dict(top=top, genres=len({BY_ID[k]["genre"] for k in top}),
                                **scores(top, truth))
        rows.append(dict(profile=name, genres=genres, history=history, labels=sorted(truth),
                         candidates=len(pool), results=results))
    summary = {}
    for key in models:
        paired = [(r["results"][key], r["results"]["full"]) for r in rows]
        summary[key] = dict(
            hits=sum(round(a["precision5"] * 5) for a, _ in paired),
            slots=5*len(paired),
            changed=sum(a["top"] != b["top"] for a, b in paired),
            **{metric: mean(a[metric] for a, _ in paired) for metric in ("precision5", "ndcg5", "genres")})
    clicks = click_timing.measure(steam, dev=False, model=full)
    return dict(synthetic=True, config=full.info(), summary=summary, profiles=rows,
                clicks={k: clicks["summary"][k] for k in ("off", "live")})


def display(data):
    print("variant | hits | P@5 | nDCG@5 | genres | changed top five vs full")
    for key, r in data["summary"].items():
        print(f"{key:14} {r['hits']}/{r['slots']} {r['precision5']:.4f} "
              f"{r['ndcg5']:.4f} {r['genres']:.2f} {r['changed']}")
    for key, r in data["clicks"].items():
        print("clicks", key, f"{r['precision5']:.4f}", f"{r['ndcg5']:.4f}")


if __name__ == "__main__":
    run_both("experiments.multimodal", evaluate, display, "multimodal.json")
