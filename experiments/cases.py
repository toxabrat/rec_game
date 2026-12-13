"""Fixed development and evaluation sets for the two catalogs."""
from itertools import permutations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Seven overlapping interests defined on the 14 development IDs only.
DEV_YANDEX = {
    "quiet thinking": [383850, 400255, 96447, 507569, 372848],
    "competition": [104362, 347608, 580426, 197304, 222590],
    "card games": [104362, 96447, 222590],
    "obstacle courses": [564419, 208816, 580426, 347608],
    "visual recall": [400255, 383850, 372848],
    "progression": [171361, 586420, 104362],
    "quizzes and memory": [507569, 372848, 400255],
}


def read(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf-8"))


def ids(seq):
    return ["steam-" + str(n) for n in seq]


def steam_ids():
    from backend.steam import games
    return {f"steam-{g['id']}" for g in games()}


def dev_set():
    cases = read("steam_dev")["cases"]
    pool = set(ids(n for c in cases for n in c["like"] + c["targets"]))
    groups = [(c["key"], c["genres"][0], ids(c["like"]), ids(c["targets"]))
              for c in cases if len(c["genres"]) == 1]
    assert len(pool) == 111 and pool <= steam_ids()
    return pool, groups


def holdout():
    data = read("steam_holdout")
    groups = [(c["key"], c["genre"], ids(c["seeds"]), ids(c["relevant"])) for c in data]
    labels = [i for _, _, seeds, rel in groups for i in seeds + rel]
    assert len(labels) == len(set(labels)) and set(labels) <= steam_ids()
    candidates = steam_ids() - dev_set()[0] - {i for _, _, seeds, _ in groups for i in seeds}
    assert all(set(rel) <= candidates and len(seeds) >= 2 for _, _, seeds, rel in groups)
    return candidates, groups


def development(steam, ids, games):
    """Rotate seeds, with and without a single onboarding genre."""
    if steam:
        pool, groups = dev_set()
        tastes = [(key, seeds + rel) for key, _, seeds, rel in groups]
    else:
        pool = set(read("mixed_profiles")["support"])
        tastes = [(key, ["yandex-" + str(i) for i in values]) for key, values in DEV_YANDEX.items()]
    for key, positives in tastes:
        assert set(positives) <= pool
        negatives = [k for k in ids if k in pool and k not in positives]
        n = len(positives)
        for i in range(n):
            pos = [positives[(i+j) % n] for j in range(3 if steam else 2)]
            neg = [negatives[(i+j) % len(negatives)] for j in range(len(pos))]
            feedback = [(k, action) for p, q in zip(pos, neg) for k, action in [(q,"skip"),(p,"like")]]
            remaining = pool - set(dict(feedback))
            for pick in (False, True):
                genres = [games[pos[0]]["genre"]] if pick else []
                yield key, genres, feedback, remaining, set(positives) - set(pos)


def evaluation(steam):
    if steam:
        pool, groups = holdout()
        for a,b in permutations(groups, 2):
            others = [g[2][0] for g in groups if g not in (a,b)]
            feedback = [(a[2][0],"like"),(others[0],"skip"),(a[2][1],"like"),
                        (b[2][0],"like"),(others[1],"skip"),(b[2][1],"like")]
            yield a[0]+"+"+b[0], [a[1]], feedback, pool, set(a[3]+b[3])
    else:
        inputs, test = read("mixed_profiles"), read("mixed_holdout")
        pool = set(test["candidates"])
        assert pool.isdisjoint(inputs["support"])
        for row in inputs["profiles"]:
            labels = test["labels"][row["id"]]["relevant"]
            yield row["id"], row["genres"], row["feedback"], pool, set(labels)
