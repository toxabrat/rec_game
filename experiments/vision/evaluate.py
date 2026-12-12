"""Run from the Playdeck root with python -m experiments.vision.evaluate (NumPy only)."""
from itertools import combinations
from time import perf_counter_ns
from collections import defaultdict, Counter
import json
import platform
import argparse
import numpy as np
from .rank import HERE, NAMES, PROBES, Ranker

K = 5


def cases(buckets):
    # This function only sees the three demonstration games per interest.
    for count in (1,2):
        for target in combinations(sorted(buckets),count):
            other = sorted(set(buckets)-set(target))
            for j in range(3):
                likes = [buckets[target[0]][j],buckets[target[-1]][(j+1)%3]]
                skips = [buckets[other[j%len(other)]][j],buckets[other[(j+1)%len(other)]][(j+1)%3]]
                yield target,j,likes,skips


def load(index):
    d = json.loads((HERE/'split.json').read_text(encoding='utf-8'))
    support,test = [{index.index[int(i)]:v for i,v in d[k].items()} for k in ('support','test')]
    assert len(set(index.ids))==len(index.ids) and not (support.keys() & test.keys())
    assert support.keys()|test.keys()==set(range(len(index.ids)))
    assert not {index.rows[i]['studio'] for i in support} & {index.rows[i]['studio'] for i in test}
    assert set(support.values())==set(test.values())==set(d['sources'])
    assert set(Counter(support.values()).values())=={3} and min(Counter(test.values()).values())>=K
    assert len(set(r['sha256'] for r in index.rows))==len(index.ids)
    pools = defaultdict(list)
    demo = defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(index.rows):
        if i in support:
            demo[r['group']][support[i]].append(i)
        else:
            pools[r['group']].append(i)
    for group in demo:
        assert len(demo[group])==4 and set(demo[group])=={test[i] for i in pools[group]}
        pools[group] = np.array(pools[group])
    return demo,pools,test


def warm_latency(index,algo,batches):
    times = []
    for _ in range(5):
        index.top(algo,*batches[0])
    for _ in range(5):
        for args in batches:
            start = perf_counter_ns()
            index.top(algo,*args)
            times.append((perf_counter_ns()-start)/1e6)
    return [round(float(p),5) for p in np.percentile(times,[50,95])]


def cold(index,demo):
    res = {key:[] for key in PROBES}
    for group,buckets in demo.items():
        labels = {i:tag for tag,li in buckets.items() for i in li}
        # Synthetic closed loop limited to support. No access to test labels.
        for first in sorted(labels):
            for target in sorted(set(labels.values())-{labels[first]}):
                for policy in PROBES:
                    path = [first]
                    while labels[path[-1]]!=target:
                        possible = np.array(sorted(set(labels)-set(path)))
                        path.append(index.probe(policy,possible,path))
                    res[policy].append(len(path)-1)
    return {key:dict(trials=len(x),hit2=sum(t<=2 for t in x),
                     mean=round(sum(x)/len(x),3),p90=float(np.percentile(x,90))) for key,x in res.items()}


def shuffled_covers(index,batches,test,repeats=50):
    # Negative control. Preserve the broad group and train/test split, but randomize
    # cover assignment within test. Do not select or refit parameters from these scores.
    rng = np.random.default_rng(20261212)
    groups = sorted({r['group'] for r in index.rows})
    blocks = [[i for i in test if index.rows[i]['group']==g] for g in groups]
    results = []
    old = index.K['mix']
    try:
        for _ in range(repeats):
            order = np.arange(len(index.rows))
            for block in blocks:
                order[block] = rng.permutation(block)
            index.K['mix'] = .5*(index.K['e5']+index.K['clip'][np.ix_(order,order)])
            results.append(sum(sum(test[i] in target for i in index.top('mix',pool,likes,skips))
                               for target,pool,likes,skips in batches)/(len(batches)*K))
    finally:
        index.K['mix'] = old
    return dict(repeats=repeats,mean=round(float(np.mean(results)),4),
                low=round(min(results),4),high=round(max(results),4))


def run():
    start = perf_counter_ns()
    model = Ranker()
    init = (perf_counter_ns()-start)/1e6
    demo,pools,test = load(model)
    batches = []
    inputs = []
    out = []
    precision = defaultdict(list)
    for group,buckets in demo.items():
        pool = pools[group]
        for target,j,likes,skips in cases(buckets):
            assert len(set(likes+skips))==4 and not (set(likes+skips)&set(test))
            inputs.append((pool,likes,skips))
            batches.append((target,pool,likes,skips))
            row = dict(group=group,target=target,variant=j+1,likes=likes,skips=skips,top={})
            for name in NAMES:
                top = model.top(name,pool,likes,skips,K).tolist()
                assert len(set(top))==K and set(top)<=set(pool)
                row['top'][name] = top
                hits = [t for t in (test[i] for i in top) if t in target]
                precision[name].append((len(target),len(hits),len(set(hits)),int(test[top[0]] in target)))
            out.append(row)
    stats = {}
    for key,rows in precision.items():
        a = np.array(rows)
        one,two = a[a[:,0]==1],a[a[:,0]==2]
        stats[key] = dict(single=int(one[:,1].sum()),dual=int(two[:,1].sum()),
                          both=int((two[:,2]==2).sum()),first=int(a[:,3].sum()),
                          ms=warm_latency(model,key,inputs))
    full = sorted(test)
    whole = {}
    for key in ('fixed','e5','clip','mix','ridge','turns','walk'):
        raw = [(np.array(full),pos,neg) for _,_,pos,neg in batches]
        total = sum(sum(test[i] in goal for i in model.top(key,*args))
                    for (goal,*_),args in zip(batches,raw))
        whole[key] = dict(hits=total,ms=warm_latency(model,key,raw))
    report = dict(whole=whole,games=len(model.ids),examples=len(model.ids)-len(test),holdout=len(test),
                  single=sum(len(r['target'])==1 for r in out),dual=sum(len(r['target'])==2 for r in out),
                  names=NAMES,stats=stats,cold=cold(model,demo),probes=PROBES,
                  shuffled=shuffled_covers(model,batches,test),
                  runtime=dict(init_ms=round(init,2),cpu=platform.machine(),numpy=np.__version__),
                  cases=out)
    return report,model,demo,test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true',help='write a new snapshot and static lab data')
    args = parser.parse_args()
    res,model,demo,test = run()
    print('Single-interest scenarios',res['single'],'Dual-interest',res['dual'],'K',K)
    print('Method            P@5     single   dual  both@5   top1   p50/p95 (ms)')
    for key,row in res['stats'].items():
        n,m = res['single'],res['dual']
        print(f"{key:16} {(row['single']+row['dual'])/(K*(n+m)):6.3f} {row['single']/(n*K):7.3f} "
              f"{row['dual']/(m*K):7.3f} {row['both']/m:7.3f} {row['first']/(n+m):6.3f}   {row['ms']}")
    print('All candidates',res['whole'])
    print('Cold',res['cold'],'Shuffled',res['shuffled'],'Runtime',res['runtime'])
    if args.save:
        (HERE/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        labels = {**test,**{i:t for b in demo.values() for t,li in b.items() for i in li}}
        games = [dict(id=r['id'],title=r['title'],group=r['group'],cover=r['cover'],tag=labels[i])
                 for i,r in enumerate(model.rows)]
        # Only the two unlabeled within-group kernels are needed by the sandbox.
        matrices = {}
        for group in demo:
            ids = [i for i,r in enumerate(model.rows) if r['group']==group]
            matrices[group] = dict(ids=ids,**{k:model.K[k][np.ix_(ids,ids)].tolist()
                                             for k in ('e5','clip')})
        payload = dict(res,items=games,matrices=matrices)
        js = 'window.STUDY = '+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';\n'
        (HERE.parents[1]/'web/vision-data.js').write_text(js,encoding='utf-8')


if __name__=='__main__':
    main()
