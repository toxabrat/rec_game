import statistics
import hashlib
import json
from pathlib import Path

from .recommender import gram, unit

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def docs(lang, games):
    if lang == "en":
        english = json.loads((EXPERIMENTS / "english.json").read_text())
        return {g["id"]:english[g["id"]] for g in games}
    return {g["id"]: (f"{g['title']}. Genres: {', '.join(g['genres'])}. "
                      f"Tags: {', '.join(g['tags'])}. {g['description']}") for g in games}


def fingerprint(documents):
    return hashlib.sha256(json.dumps(documents,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def centered(vectors):
    # Remove the common direction of dense text embeddings, then cosine.
    mu = [statistics.fmean(col) for col in zip(*vectors.values())]
    return gram({i:unit({n:x-mu[n] for n,x in enumerate(v)}) for i,v in vectors.items()})


def load_kernel(index, name, cache=None):
    if cache is None:
        cache = json.loads((EXPERIMENTS / "vectors.json").read_text())
    key = name.removesuffix("+meta")
    if key not in cache:
        raise ValueError(f"Unknown PLAYDECK_RANKER: {name}")
    row = cache[key]
    if row["fingerprint"] != fingerprint(docs(row["language"],index.games.values())):
        raise ValueError(f"{name}: catalog changed, regenerate vectors or use centroid")
    vectors = row["vectors"]
    if set(vectors)!=set(index.games) or any(len(v)!=row["dimensions"] for v in vectors.values()):
        raise ValueError(f"Invalid vectors: {key}")
    kernel = centered(vectors)
    if name.endswith("+meta"):
        return index.mix(kernel), "hybrid"
    return kernel, "softmax"
