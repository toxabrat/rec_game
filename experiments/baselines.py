"""Comparison methods independent of the serving defaults."""
import math
from collections import Counter
from backend.catalog import GAMES, PRIMARY_GENRES, EXTRA_TAGS, BY_ID


def votes(genres, reactions, allowed, owned=()):
    weights = Counter({genre: 5 for genre in genres if genre in PRIMARY_GENRES})
    tags = {EXTRA_TAGS[genre] for genre in genres if genre in EXTRA_TAGS}
    for game_id, reaction in reactions.items():
        weights[BY_ID[game_id]["genre"]] += 2 if reaction == "like" else -1
    for game_id in owned:
        weights[BY_ID[game_id]["genre"]] += 1
    candidates = (g for g in GAMES if g["id"] in allowed and g["id"] not in reactions and g["id"] not in owned)

    def priority(game):
        matches = tags.intersection(game["genres"] + game["tags"])
        return -(weights[game["genre"]] + 5 * len(matches)), game["order"]

    return [g["id"] for g in sorted(candidates, key=priority)]



def linucb(index, genres, reactions, allowed):
    """Shared LinUCB in the dual using K = XX^T and ridge penalty 1."""
    k = index.kernel
    examples = sorted(reactions)
    prior = index.prior(genres,len(examples))
    ids = [i for i in index.games if i in allowed and i not in reactions]
    if not examples:
        return sorted(ids,key=prior.get,reverse=True)
    rewards = [1.0 if reactions[j]=="like" else -0.45 for j in examples]
    # Cholesky factor of I + X X^T. Only as many rows as there are reactions.
    L = []
    for r,i in enumerate(examples):
        row = []
        for c in range(r):
            v = k[i][examples[c]] - sum(x*y for x,y in zip(row,L[c]))
            row.append(v/L[c][c])
        row.append(math.sqrt(1+k[i][i]-sum(x*x for x in row)))
        L.append(row)

    def whiten(b):
        z = []
        for v,row in zip(b,L):
            z.append((v-sum(x*y for x,y in zip(z,row)))/row[-1])
        return z

    y = whiten(rewards)

    def priority(i):
        z = whiten([k[i][j] for j in examples])
        reward = sum(x*r for x,r in zip(z,y))
        uncertainty = math.sqrt(max(0,k[i][i]-sum(x*x for x in z)))
        return prior[i] + reward + 0.35*uncertainty

    return sorted(ids,key=priority,reverse=True)
