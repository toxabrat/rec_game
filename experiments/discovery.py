"""Replay synthetic two-interest sessions using the serving ranking path."""
from copy import copy
from dataclasses import replace
from itertools import permutations
from statistics import mean

from .cases import holdout
from .jury import rank, run_both

STEPS = 20


def simulate(model, ids, games, first, second):
    _, genre, known = first
    hidden = second[2] - known
    assert known and hidden and known | hidden <= ids
    history, shown, found = {}, [], []
    for step in range(1, STEPS + 1):
        pool = ids - history.keys()
        # The simulator alone knows the target sets. Vote after seeing the card.
        game = rank(model, [genre], history, pool)[0]
        assert game in pool
        if game in hidden:
            found.append(step)
        vote = "like" if game in known or game in hidden else "skip"
        history = {game: vote, **history}
        shown.append(games[game]["genre"])
    return dict(first=first[0], second=second[0], hidden_steps=found,
                likes=list(history.values()).count("like"), genres=len(set(shown)),
                same_neighbors=sum(a == b for a, b in zip(shown, shown[1:])),
                cards=list(reversed(history)))


def evaluate(steam):
    from backend.bandit.fusion import production_model
    from backend.bandit.plus import BanditPlus
    from backend.catalog import BY_ID, ENGINE, PRIMARY_GENRES

    ids = set(ENGINE.ids)
    if steam:
        groups = [(key, genre, set(seeds + targets)) for key, genre, seeds, targets in holdout()[1]]
    else:
        groups = [(g, g, {k for k in ids if BY_ID[k]["genre"] == g}) for g in PRIMARY_GENRES]
    full = production_model(ENGINE)
    relevance = copy(full)
    relevance.tuning = replace(full.tuning, variety=0, period=0, after_skips=0)
    models = {"fixed": None, "previous": BanditPlus(ENGINE) if steam else ENGINE,
              "no_diversity": relevance, "full": full}
    samples, summary = {}, {}
    for key, model in models.items():
        rows = [simulate(model, ids, BY_ID, a, b) for a, b in permutations(groups, 2)]
        samples[key] = rows
        summary[key] = dict(sessions=len(rows),
                            once=sum(len(r["hidden_steps"]) >= 1 for r in rows),
                            twice=sum(len(r["hidden_steps"]) >= 2 for r in rows),
                            likes=mean(r["likes"] for r in rows),
                            genres=mean(r["genres"] for r in rows),
                            adjacent=mean(r["same_neighbors"] for r in rows) / (STEPS - 1))
    return dict(synthetic=True, config=full.info(), steps=STEPS, summary=summary, samples=samples)


def display(data):
    for name, result in data["summary"].items():
        print(name, result)


if __name__ == "__main__":
    run_both("experiments.discovery", evaluate, display, "discovery.json")
