"""Paired ablations of the serving model. No training or label access in ranking."""
from copy import copy
from dataclasses import replace
from statistics import mean
from types import MethodType

import numpy as np

from .bench_catalog import scores, steam_cases, yandex_cases
from .jury import rank, run_both


def project(engine, text):
    # The checked-in feature matrix is [sqrt(.7)*text, sqrt(.3)*genres].
    n = engine.G.shape[1]
    result = copy(engine)
    vectors = engine.X[:, :-n] if text else engine.G
    result.X = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    result.K = result.S = result.X @ result.X.T
    if text:
        result.G = np.zeros_like(engine.G)
        result.primary = [-1] * len(engine.ids)
    return result


def without_projection(engine):
    # Same negative coefficient, but do not protect positive directions.
    result = copy(engine)

    def profile(_, genres, reactions):
        rec = engine.profile(genres, reactions)
        rec.negative_vectors = lambda: rec.X[rec.disliked]
        return rec

    result.profile = MethodType(profile, result)
    return result


def variants(steam):
    from backend.catalog import ENGINE
    from backend.bandit.fusion import BLEND, production_model

    full = production_model(ENGINE)
    assert full.info()["catalog"] == ("steam" if steam else "yandex")
    raw = production_model(without_projection(ENGINE))
    original = raw.fusion.profile

    def unprotected(genres, reactions):
        rec = original(genres, reactions)
        rec.negative_vectors = lambda m, liked, disliked: m.X[disliked]
        return rec

    raw.fusion.profile = unprotected
    genre_only = project(ENGINE, False)
    result = {
        "full": full, "fixed": None, "no_preference": full,
        "no_positive": full, "no_negative": full, "no_projection": raw,
        "no_gamespace": production_model(genre_only),
        "no_bge": production_model(ENGINE, weights=replace(BLEND, text=0)),
        "no_text": production_model(genre_only, weights=replace(BLEND, text=0)),
        "no_genres": production_model(project(ENGINE, True), weights=replace(BLEND, genre=0)),
        "no_visual": production_model(ENGINE, weights=replace(BLEND, visual=0)),
        "no_fusion": type(full)(ENGINE, full.tuning),
    }
    for name, config in [
        ("no_tags", dict(tags=0)), ("no_recency", dict(follow=0)),
        ("no_variety", dict(variety=0)), ("no_prior", dict(prior=0)),
        ("no_exploration", dict(period=0, after_skips=0)),
        ("no_diversity", dict(period=0, after_skips=0, variety=0)),
        ("no_schedule", dict(period=0)), ("no_skip_slot", dict(after_skips=0))]:
        altered = copy(full)
        altered.tuning = replace(full.tuning, **config)
        if name == "no_tags":
            altered.sim = full.fusion.blend(ENGINE.S, full.fusion.similarity())
        result[name] = altered
    return result


def measure(models, samples):
    from backend.catalog import BY_ID
    result = []
    for _, name, genres, history, truth, pool in samples:
        assert len(pool) >= 5 and not pool.intersection(history) and truth and truth <= pool
        orders = {}
        for variant, model in models.items():
            prefs = [] if variant in ("no_preference", "no_genres") else genres
            drop = {"no_positive":"like", "no_negative":"skip"}.get(variant)
            votes = {k:v for k,v in history.items() if v != drop}
            if drop and model.info()["method"] == "bandit_plus":
                # Deleting a rating must not move the scheduled discovery turn.
                orders[variant] = model.rank(prefs, votes, pool, answered=len(history),
                                             recent=list(history)[:2])[0]
            else:
                orders[variant] = rank(model, prefs, votes, pool)
        data = {}
        for key, order in orders.items():
            assert len(order) == len(pool) and set(order) == pool
            top = order[:5]
            data[key] = dict(**scores(order, truth), top=top,
                             genres=len({BY_ID[k]["genre"] for k in top}))
        result.append(dict(profile=name, votes=len(history), results=data))
    common = set.intersection(*(set(r["results"]) for r in result))
    summary = {}
    for key in sorted(common):
        data = [r["results"] for r in result]
        avg = {m:round(mean(r[key][m] for r in data), 5) for m in ("precision5","ndcg5","genres")}
        summary[key] = dict(**avg, changed=sum(r[key]["top"] != r["full"]["top"] for r in data))
    return dict(count=len(result), averages=summary, samples=result)


def evaluate(steam):
    models = variants(steam)
    samples = list(steam_cases() if steam else yandex_cases())
    assert len({frozenset(s[-1]) for s in samples}) == 1
    output = dict(synthetic=True, config=models["full"].info(), final=measure(models, samples))
    # Histories are newest first. Show the effect after each answer as well.
    prefixes = [(i, name, genres, dict(list(history.items())[-n:]), truth, pool)
                for i, name, genres, history, truth, pool in samples
                for n in range(1, len(history)+1)]
    output["prefix"] = measure(models, prefixes)
    del output["prefix"]["samples"]
    return output


def display(data):
    for label in ("final", "prefix"):
        if label not in data:
            continue
        print(label, data[label]["count"], "P@5 / nDCG@5 / genres / changed top 5")
        for key, row in data[label]["averages"].items():
            print(key, *row.values())


if __name__ == "__main__":
    run_both("experiments.components", evaluate, display, "components.json")
