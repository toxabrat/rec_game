"""Evaluate the default multimodal model on both catalogs offline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean, median
from time import perf_counter_ns

from .bench_catalog import scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "measurements"
REPEATS = 101


def read(name):
    return json.loads((ROOT / "experiments" / name).read_text(encoding="utf-8"))


def inputs(steam, index):
    source = read("jury_steam.json" if steam else "profiles.json")
    test = read("jury_steam_labels.json" if steam else "holdout.json")
    support, pool = set(source["support"]), set(test["candidates"])
    assert source["synthetic"] and test["synthetic"]
    assert len(pool) == len(test["candidates"]) >= 5 and not support & pool
    assert pool | support <= set(index)
    if steam:
        from .bandit_plus import holdout
        assert pool == holdout()[0]
    assert len(source["profiles"]) == 3
    for p in source["profiles"]:
        votes = p["feedback"]
        assert set(dict(votes)) <= support and len(dict(votes)) == len(votes)
        assert {v for _, v in votes} == {"like", "skip"}
        labels = test["labels"][p["id"]]
        assert set(labels["relevant"]) <= pool and labels["relevant"]
        yield p, pool, labels


def rank(model, genres, history, pool, click_weights=None):
    """The serving implementation receives candidate IDs, never evaluation labels."""
    from backend.catalog import ENGINE
    if model is None:
        return [k for k in ENGINE.ids if k in pool]
    if model.info()["method"] == "game_bandit":
        return model.rank(genres, history, (), pool, click_weights=click_weights)
    return model.rank(genres, history, pool, recent=list(history)[:2],
                      answered=len(history), click_weights=click_weights)[0]


def timed(fn):
    expected = fn()
    samples = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        result = fn()
        samples.append(perf_counter_ns() - start)
        assert result == expected
    return expected, median(samples) / 1e6


def trial(steam):
    from backend.catalog import ENGINE
    from backend.bandit.fusion import production_model
    model = production_model(ENGINE)
    assert model.info()["catalog"] == ("steam" if steam else "yandex")
    rows = []
    for p, pool, labels in inputs(steam, ENGINE.ids):
        responses, genres = p["feedback"], p["genres"]
        history = dict(reversed(responses))
        row = dict(name=p["name"], rule=labels["rule"], genres=genres, feedback=responses,
                   candidates=len(pool), relevant=labels["relevant"])
        for name, algorithm in [("fixed", None), ("model", model)]:
            order, ms = timed(lambda: rank(algorithm, genres, history, pool))
            assert set(order) == pool and len(order) == len(pool)
            row[name] = dict(ms=ms, top=order[:5], titles=[ENGINE.titles[k] for k in order[:5]],
                             **scores(order, set(labels["relevant"])))
        # A trace across the SAME pool, including when a previously unselected genre surfaces.
        before = rank(model, genres, {}, pool)
        first = dict(responses[:1])
        after = rank(model, genres, first, pool)
        key = after[0]
        row["first_vote"] = dict(game=ENGINE.titles[next(iter(first))], candidate=ENGINE.titles[key],
                                 before=before.index(key) + 1, after=1)
        rows.append(row)
    assert all(r["fixed"]["top"] == rows[0]["fixed"]["top"] for r in rows)
    averages = {method: {k: mean(r[method][k] for r in rows) for k in ("ms", "precision5", "ndcg5")}
                for method in ("fixed", "model")}
    return dict(method=model.info()["method"], config=model.info(), synthetic=True, k=5,
                repeats=REPEATS, profiles=rows, mean=averages)


def run_both(module, callback, display, filename):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Update the saved measurement JSON")
    parser.add_argument("--catalog", choices=["steam", "yandex"])
    args = parser.parse_args()
    if args.catalog:
        os.environ["PLAYDECK_CATALOG"] = args.catalog
        print(json.dumps(callback(args.catalog == "steam"), ensure_ascii=False))
        return
    results = {}
    for catalog in ("steam", "yandex"):
        output = subprocess.check_output([sys.executable, "-B", "-m", module, "--catalog", catalog],
                                         cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
        data = results[catalog] = json.loads(output)
        print(catalog.upper())
        display(data)
    if args.save:
        OUT.mkdir(exist_ok=True, parents=True)
        (OUT / filename).write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def display(data):
    print("Профиль | P@5 каталог | P@5 модель | мс каталог | мс модель")
    for row in [*data["profiles"], data["mean"]]:
        base, current = row["fixed"], row["model"]
        print(f"{row.get('name','Среднее')} | {base['precision5']:.3f} | {current['precision5']:.3f}"
              f" | {base['ms']:.5f} | {current['ms']:.4f}")
    print("Первый лайк без жанров", data["profiles"][0]["first_vote"])


if __name__ == "__main__":
    run_both("experiments.jury", trial, display, "jury.json")
