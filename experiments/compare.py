"""Reproduce the CPU experiment with Python 3.9+ and the checked-in features."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

from backend.catalog import BY_ID, GAMES, EXTRA_TAGS, ENGINE, rank_feed
from backend.recommender import CatalogIndex
from backend.dense import load_kernel
from .baselines import linucb, votes

HERE = Path(__file__).resolve().parent
K = 5
INDEX = CatalogIndex(GAMES, EXTRA_TAGS)


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def validate(inputs, test, catalog=BY_ID):
    support = set(inputs["support"])
    candidates = set(test["candidates"])
    assert len(candidates) == len(test["candidates"]) and len(candidates) >= K
    assert len(support) == len(inputs["support"])
    assert not (support & candidates) and support | candidates == set(catalog)
    profiles = inputs["profiles"]
    assert len(profiles) == len(test["labels"]) >= 3
    assert set(p["id"] for p in profiles) == set(test["labels"])
    for p in profiles:
        choices = p["feedback"]
        assert set(dict(choices)) <= support and len(dict(choices)) == len(choices)
        assert set(v for _,v in choices)=={"like","skip"}
        relevant = test["labels"][p["id"]]["relevant"]
        assert relevant and len(relevant) == len(set(relevant)) and set(relevant) <= candidates
    return candidates


def algorithms(neural):
    def ranker(kernel,mode):
        return lambda g,r,a: INDEX.rank(g,r,allowed=a,kernel=kernel,mode=mode)

    methods = {
        "fixed":lambda g,r,a: [i for i in BY_ID if i in a and i not in r],
        "votes":votes,
        "game_bandit":lambda g,r,a: rank_feed(g,r,[],a),
        "tfidf":ranker(INDEX.text,"mean"),
        "centroid":ranker(INDEX.kernel,"mean"),
        "softmax":ranker(INDEX.kernel,"softmax"),
        "linucb":lambda g,r,a:linucb(INDEX,g,r,a),
        "hybrid":ranker(INDEX.kernel,"hybrid"),
    }
    for name in neural:
        for variant in (name, name+"+meta"):
            methods[variant] = ranker(*load_kernel(INDEX,variant,neural))
    return methods


def metrics(top, relevant):
    assert len(top)==K and len(set(top))==K
    weights = [1/math.log2(i+2) for i in range(K)]
    hits = [int(i in relevant) for i in top]
    ndcg = sum(h*w for h,w in zip(hits,weights))/sum(weights[:len(relevant)]) if relevant else 0
    return {"precision":sum(hits)/K,"hit1":hits[0],"ndcg":ndcg}


def latency(func, args, trials):
    for _ in range(5):
        func(*args)
    durations = []
    for _ in range(trials):
        start = time.perf_counter_ns()
        func(*args)
        durations.append((time.perf_counter_ns()-start)/1e6)
    return durations


def summarize_latency(values):
    return {"median_ms":round(statistics.median(values),5),
            "p95_ms":round(sorted(values)[math.ceil(.95*len(values))-1],5)}


def run_suite(profiles, labels, pool, methods, trials):
    result = {}
    assert len(pool) >= K
    for name,method in methods.items():
        rows = {}
        durations = []
        steps = {0:[],1:[],2:[],4:[]}
        for p in profiles:
            # No relevance data is passed to the ranker, including during timing.
            args = (p["genres"], dict(p["feedback"]), pool)
            ranked = method(*args)
            assert set(ranked)==pool and len(ranked)==len(pool)
            times = latency(method,args,trials)
            durations.extend(times)
            relevant = pool.intersection(labels[p["id"]]["relevant"])
            top = ranked[:K]
            row = dict(metrics(top,relevant), **summarize_latency(times),
                       relevant_count=len(relevant), top=top, hits=[i for i in top if i in relevant])
            rows[p["id"]] = row
            row["top_by_steps"] = {}
            for n in steps:
                sub = method(p["genres"],dict(p["feedback"][:n]),pool)
                row["top_by_steps"][n] = sub[:K]
                steps[n].append(metrics(sub[:K],relevant)["precision"])
        avg = {k:round(statistics.fmean(v[k] for v in rows.values()),5)
               for k in ("precision","hit1","ndcg")}
        avg.update(summarize_latency(durations))
        result[name] = dict(avg, profiles=rows,
                            precision_by_steps={n:round(statistics.fmean(v),5) for n,v in steps.items()})
    return result


def demo():
    first, target = 'yandex-208816', 'yandex-266480'
    pool = set(BY_ID) - {first}
    return {'liked': BY_ID[first]['title'], 'candidate': BY_ID[target]['title'],
            'before':rank_feed([],{},[],pool).index(target)+1,
            'after':rank_feed([],{first:'like'},[],pool).index(target)+1}


def evaluate(trials=200, local_only=False):
    inputs = read("profiles.json")
    test = read("holdout.json")
    pool = validate(inputs,test)
    vectors = {}  # Prior 35-game embeddings do not apply to this catalog.
    methods = algorithms(vectors)
    info = {"k":K,"trials_per_profile":trials,"python":platform.python_version(),
            "arch":platform.machine(),"synthetic":True,"feedback_count":len(inputs["support"]),
            "candidates":len(pool),
            "encoders":{name:{k:v for k,v in row.items() if k!="vectors"} for name,row in vectors.items()}}
    for name,subset in [("yandex",pool)]:
        info[name] = run_suite(inputs["profiles"],test["labels"],subset,methods,trials)
    info["ceilings"] = {
        scope:sum(min(K,r["relevant_count"]) for r in info[scope]["fixed"]["profiles"].values()) /
        (K*len(inputs["profiles"])) for scope in ("yandex",)
    }
    info["demo"] = demo()
    return info


def report(info):
    print("Synthetic profiles | P@5 | nDCG@5 | median / p95 in ms (warm CPU ranking)")
    for name in ("yandex",):
        print("\n"+name)
        print(f"{'model':<21} {'P@5':>5} {'nDCG':>6} {'median':>8} {'p95':>8}    "+ " ".join(p["id"][:4] for p in read("profiles.json")["profiles"]))
        for key,row in info[name].items():
            values = " ".join(f"{r['precision']:4.1f}" for r in row["profiles"].values())
            print(f"{key:<21} {row['precision']:5.2f} {row['ndcg']:6.3f} {row['median_ms']:8.4f} {row['p95_ms']:8.4f}    {values}")
    print(json.dumps(info["demo"],ensure_ascii=False,indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs",type=int,default=200)
    cli.add_argument("--local-only",action="store_true",help="Ignore frozen neural vectors")
    cli.add_argument("--save",type=Path)
    opt = cli.parse_args()
    if opt.runs<1:
        cli.error("--runs must be positive")
    result = evaluate(opt.runs,opt.local_only)
    report(result)
    if opt.save:
        opt.save.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
