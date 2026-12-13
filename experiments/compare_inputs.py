"""Offline feature ablation for both Playdeck catalogs, with no writes to the model cache.
Run python -m experiments.compare_inputs with the supplied vectors.
Only --rebuild needs backend/bandit/requirements-build.txt.
"""
import argparse
from copy import copy
from itertools import permutations
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
# (transformer suffix, feature blocks, keep Steam+ postprocessing)
# The first five non-baseline settings hold the core Game Bandit ranker fixed.
CONFIG = {
    "fixed": None,
    "original": ("plain", "genres", False),
    "text_tags": ("tags", "genres", False),
    "all_text": ("both", "text_only", False),
    "double_genres": ("both", "genres", False),
    "blocks": ("plain", "blocks", False),
    "current": ("plain", "genres", True),
    "current_text_tags": ("tags", "genres", True),
    "current_double": ("both", "genres", True),
    "current_all_text": ("both", "text_only", True),
    "separate_tags": ("plain", "blocks", True),
}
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


def development(steam, ids, games):
    """Rotate seeds, with and without a single onboarding genre."""
    if steam:
        from experiments.bandit_plus import dev_set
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
        from experiments.bandit_plus import holdout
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


def normalize(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def embeddings(folder, games, catalog, rebuild):
    from backend.bandit.inputs import REVISION
    from backend.bandit.game_bandit import MODEL
    from backend.catalog import ENGINE
    texts = [f"{g['title']}. {g['description']}" for g in games]
    genres = [" Genres: " + ", ".join(g["genres"]) + "." for g in games]
    tags = [" Tags: " + ", ".join(g["tags"]) + "." for g in games]
    prompts = {mode: [s + (g if mode=="both" else "") + (t if mode!="plain" else "")
                      for s,g,t in zip(texts, genres, tags)] for mode in ("plain","tags","both")}
    cache = HERE / ("inputs_" + catalog + ".npz")
    stamp = hashlib.sha256(json.dumps([REVISION,ENGINE.ids,prompts],sort_keys=True).encode()).hexdigest()
    table = {"plain": normalize(ENGINE.X[:,:128])}
    if not rebuild and cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            if data["stamp"].item()!=stamp:
                raise ValueError("Stale experiment embeddings. Run with --rebuild")
            clipped = json.loads(data["clipped"].item())
            table.update({k:data[k] for k in ("tags","both")})
    else:
        from sentence_transformers import SentenceTransformer
        model = (SentenceTransformer(folder, device="cpu") if folder else
                 SentenceTransformer(MODEL, revision=REVISION, device="cpu"))
        clipped = {}
        for mode, batch in prompts.items():
            tokens = model.tokenizer(batch, truncation=False, verbose=False)["input_ids"]
            clipped[mode] = sum(len(t)>model.max_seq_length for t in tokens)
            e = model.encode(batch, normalize_embeddings=True, show_progress_bar=False).astype(float)
            if mode=="plain":
                np.testing.assert_allclose(e,table["plain"],atol=1e-5)
            table[mode] = e
        if rebuild:
            np.savez_compressed(cache,stamp=stamp,clipped=json.dumps(clipped),tags=table["tags"],both=table["both"])
    names = sorted({t for g in games for t in g["tags"]})
    # Tags on Yandex have no documented relevance order. Use the same IDF for both.
    tags = np.array([[t in g["tags"] for t in names] for g in games],dtype=float)
    table["idf"] = normalize(tags * (.5+np.log((len(games)+1)/(1+tags.sum(axis=0)))))
    return table, clipped


def ranker(base, spec, steam, table):
    from backend.bandit.plus import BanditPlus, Tuning
    if spec is None:
        return lambda g,h,p: [k for k in base.ids if k in p]
    mode, blocks, plus = spec
    x = table[mode]
    # In separate_tags, Steam already uses its own explicit weighted tag channel.
    if blocks=="blocks" and not (steam and plus):
        x = np.column_stack((math.sqrt(.5)*x, math.sqrt(.3)*base.G, math.sqrt(.2)*table["idf"]))
    elif blocks!="text_only":
        x = np.column_stack((math.sqrt(.7)*x, math.sqrt(.3)*base.G))
    engine = copy(base)
    engine.X = normalize(x)
    engine.K = engine.S = engine.X @ engine.X.T
    if mode=="plain" and (blocks=="genres" or (steam and plus)):
        np.testing.assert_allclose(engine.X, base.X, atol=1e-5)
        engine = base
    if not steam or not plus:
        return lambda g,h,p: engine.rank(g,h,(),p)
    if blocks=="text_only":
        model = BanditPlus(engine, Tuning(tags=0))
        model.sim = engine.S
    else:
        model = BanditPlus(engine)
    return lambda g,h,p: model.rank(g,h,p,answered=len(h),recent=list(h)[:2])[0]


def score(rank, cases):
    rows = []
    for key, genres, answers, allowed, labels in cases:
        history = dict(reversed(answers))
        assert not allowed.intersection(history) and labels and labels <= allowed
        top = rank(genres, history, allowed)[:5]
        assert len(set(top))==5 and set(top)<=allowed
        hits = [int(i in labels) for i in top]
        dcg = sum(v/math.log2(i+2) for i,v in enumerate(hits))
        ideal = sum(1/math.log2(i+2) for i in range(min(5,len(labels))))
        rows.append(dict(profile=key, p5=sum(hits)/5, ndcg5=dcg/ideal, top=top))
    # Equal weight per profile, including when some have more rotations.
    keys = sorted(set(r["profile"] for r in rows))
    def avg(metric):
        return mean(mean(r[metric] for r in rows if r["profile"]==k) for k in keys)
    return dict(p5=avg("p5"), ndcg5=avg("ndcg5"), count=len(rows), rows=rows)


def run_catalog(args):
    from backend.catalog import ENGINE, BY_ID
    from backend.bandit.inputs import STEAM, model_games
    assert STEAM == (args.catalog=="steam")
    table, clipped = embeddings(args.model_dir, model_games(), args.catalog, args.rebuild)
    dev = list(development(STEAM, ENGINE.ids, BY_ID))
    test = list(evaluation(STEAM))
    assert set().union(*(c[3] | set(dict(c[2])) for c in dev)).isdisjoint(test[0][3])
    out = dict(n=len(ENGINE.ids), clipped=clipped, test_pool=len(test[0][3]), results={})
    for name,spec in CONFIG.items():
        rank = ranker(ENGINE, spec, STEAM, table)
        out["results"][name] = {"dev": score(rank,dev), "eval": score(rank,test)}
        out["results"][name]["dev"].pop("rows")
        # Score the same pool after each prefix. Future answers stay out of the pool.
        steps = []
        for n in range(1,len(test[0][2])+1):
            partial = [(key,g,h[:n],p,l) for key,g,h,p,l in test]
            steps.append(score(rank,partial)["p5"])
        assert abs(steps[-1]-out["results"][name]["eval"]["p5"]) < 1e-9
        out["results"][name]["prefix_p5"] = steps
    args.output.write_text(json.dumps(out,ensure_ascii=False),encoding="utf-8")


def choose(catalogs):
    # Predefined conservative switch criterion on development data only.
    def scores(name):
        return [v["results"][name]["dev"]["p5"] for v in catalogs.values()]
    base = scores("current")
    options = [n for n in CONFIG if n!="fixed" and all(x>=y-.02 for x,y in zip(scores(n),base))]
    best = max(options, key=lambda n: mean(scores(n)))
    return best if mean(scores(best)) > mean(base)+.01 else "current"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate only experiment caches")
    parser.add_argument("--output", type=Path, default=Path("var/input_comparison.json"))
    parser.add_argument("--catalog", choices=["steam","yandex"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.catalog:
        run_catalog(args)
        return
    catalogs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("yandex","steam"):
            path = Path(tmp)/(name+".json")
            cmd=[sys.executable,"-B","-m","experiments.compare_inputs","--catalog",name,"--output",str(path)]
            if args.rebuild:
                cmd.append("--rebuild")
            if args.model_dir:
                cmd.extend(["--model-dir",args.model_dir])
            subprocess.run(cmd, check=True, env={**os.environ,"PLAYDECK_CATALOG":name})
            catalogs[name]=json.loads(path.read_text(encoding="utf-8"))
    winner = choose(catalogs)
    print("Selected on development cases:",winner)
    print("Input                    dev Y   dev S    dev    Y@5    S@5   mean  nDCG5 prefix")
    for name in CONFIG:
        y,s = [c["results"][name] for c in catalogs.values()]
        d1,d2 = y["dev"]["p5"],s["dev"]["p5"]
        a,b = y["eval"]["p5"],s["eval"]["p5"]
        ndcg = (y["eval"]["ndcg5"]+s["eval"]["ndcg5"])/2
        prefix = mean([mean(y["prefix_p5"]), mean(s["prefix_p5"])])
        metrics = (d1, d2, (d1+d2)/2, a, b, (a+b)/2, ndcg, prefix)
        print(f"{name:23}", *(f"{v*100:6.2f}" for v in metrics))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps({"selected":winner,**catalogs},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
