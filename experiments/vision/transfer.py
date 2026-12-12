"""Diagnostic on the original 10 profiles. No tuning. Independent from the 383-game snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from backend.dense import load_kernel
from backend.recommender import CatalogIndex
from experiments.compare import read, validate, run_suite
from .original_catalog import BY_ID, GAMES, EXTRA_TAGS
from .rank import HERE, norm, gram, select


INDEX = CatalogIndex(GAMES, EXTRA_TAGS)


def artwork():
    for g in BY_ID.values():
        yield HERE.parents[1]/'web'/g['art'].lstrip('/')


def checksum():
    return hashlib.sha256(b''.join(p.read_bytes() for p in artwork())).hexdigest()


def rebuild(path):
    from .features import pixels, checked, CHECKSUM, ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(checked(path,CHECKSUM)),opts,providers=['CPUExecutionProvider'])
    files = list(artwork())
    chunks = [model.run(['image_embeds'],{'pixel_values':np.stack([pixels(f) for f in files[j:j+8]])})[0]
              for j in range(0,len(files),8)]
    np.savez_compressed(HERE/'original.npz',ids=list(BY_ID),clip=norm(np.vstack(chunks)),sha=checksum())


def evaluate():
    profiles = read("vision/original_profiles.json")
    holdout = read("vision/original_holdout.json")
    pool = validate(profiles, holdout, catalog=BY_ID)
    cache = read("vectors.json")
    methods = {
        "fixed": lambda g, r, a: [i for i in BY_ID if i in a and i not in r],
        "centroid": lambda g, r, a: INDEX.rank(g, r, allowed=a),
    }
    for key in ("bge_ru+meta", "e5_ru+meta"):
        kernel, mode = load_kernel(INDEX, key, cache)
        methods[key] = lambda g, r, a, k=kernel, m=mode: INDEX.rank(g, r, allowed=a, kernel=k, mode=m)
    with np.load(HERE/'original.npz',allow_pickle=False) as data:
        if data['sha'].item()!=checksum() or list(data['ids'])!=list(BY_ID):
            raise ValueError('Rebuild original cover vectors')
        images = data['clip'].astype(float)
    names = list(BY_ID)
    descriptions = np.asarray([cache['e5_ru']['vectors'][k] for k in names])
    def similarity(x):
        return gram(norm(x-x.mean(axis=0)))
    # Playdeck supplies the original prior for all personalized methods.
    kernels = {'clip':similarity(images),'e5':similarity(descriptions)}
    kernels['mix'] = .5*(kernels['e5']+kernels['clip'])
    for name in ('clip','mix'):
        k = {key:dict(zip(names,row)) for key,row in zip(names,kernels[name])}
        def rerank(genres,feedback,allowed,matrix=INDEX.mix(k)):
            return INDEX.rank(genres,feedback,allowed=allowed,kernel=matrix,mode='hybrid')
        methods[name+'+meta'] = rerank
    # Raw representations with the same onboarding prior. No metadata mixing.
    def make(key):
        def rank(genres,feedback,allowed):
            candidates = [i for i,n in enumerate(names) if n in allowed and n not in feedback]
            likes = [names.index(i) for i,a in feedback.items() if a=='like']
            skips = [names.index(i) for i,a in feedback.items() if a=='skip']
            prior = INDEX.prior(genres,len(feedback))
            bias = np.array([prior[names[i]] for i in candidates])
            kernel = kernels.get(key,kernels['mix'])
            order = select(key,kernel,np.asarray(candidates),likes,skips,len(candidates),bias)
            return [names[i] for i in order]
        return rank
    for key in ('e5','clip','mix','ridge','turns'):
        methods[key] = make(key)
    return run_suite(profiles['profiles'],holdout['labels'],pool,methods,30)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--rebuild',type=Path)
    cli.add_argument('--save',action='store_true')
    arg = cli.parse_args()
    if arg.rebuild:
        rebuild(arg.rebuild)
    res = evaluate()
    for key,row in res.items():
        print(key,row['precision'],row['ndcg'],row['precision_by_steps'])
    if arg.save:
        (HERE/'original.json').write_text(json.dumps(res,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
