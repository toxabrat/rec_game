"""Small, immutable catalog index. Only the current guest's answers are needed."""
import math
import re
from collections import Counter

STOP = set("и в во к с на из за по не а но да или ты что чтобы пока от до под у для над из-за как чем это его её где даже после каждым тебе".split())
TAU = 0.1


def unit(values):
    scale = math.sqrt(sum(x*x for x in values.values())) or 1.0
    return {k: v/scale for k, v in values.items()}


def dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v*b.get(k, 0) for k,v in a.items())


def terms(text):
    """Word features plus Cyrillic subwords to match related word forms."""
    for word in re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё","е")):
        if len(word) < 3 or word in STOP:
            continue
        yield word
        for n in (3, 4):
            for i in range(len(word)-n+1):
                yield "#" + word[i:i+n]


def tfidf(games):
    counts = {g["id"]:Counter(terms(g.get("description",""))) for g in games}
    df = Counter(term for row in counts.values() for term in row)
    n = len(counts)
    return {i:unit({t:(1+math.log(freq))*(1+math.log((n+1)/(df[t]+1))) *
                    (0.55 if t.startswith("#") else 1.0) for t,freq in row.items()})
            for i,row in counts.items()}


def gram(vectors):
    """Dot products on this small, known inventory. Never uses user labels."""
    result = {i:{} for i in vectors}
    for i, row in vectors.items():
        for j, other in vectors.items():
            if j in result[i]:
                continue
            result[i][j] = result[j][i] = dot(row, other)
    return result


def soft_match(values):
    if not values:
        return 0.0
    best = max(values)
    return best + TAU * math.log(sum(math.exp((x-best)/TAU) for x in values) / len(values))


def mean(values):
    return sum(values) / len(values) if values else 0.0


def direction(kernel, examples):
    """<candidate, unit(mean(examples))> using only the Gram matrix."""
    if not examples:
        return {}
    length = math.sqrt(max(0.0, sum(kernel[i][j] for i in examples for j in examples)))
    if length < 1e-10:
        return {}
    return {i:sum(row[j] for j in examples)/length for i,row in kernel.items()}


class CatalogIndex:
    def __init__(self, games, extra_tags, *, text=None):
        self.games = {g["id"]:g for g in sorted(games,key=lambda g:g["order"])}
        self.primary = {i:g["genre"] for i,g in self.games.items()}
        self.facets = {i:set(g.get("genres", [])) | set(g.get("tags", [])) | {g["genre"]}
                       for i,g in self.games.items()}
        self.matches = {i:{self.primary[i]} | {name for name,tag in extra_tags.items() if tag in tags}
                        for i,tags in self.facets.items()}
        self.text = gram(tfidf(games)) if text is None else text
        self.metadata = gram({i:unit(dict.fromkeys(sorted(tags),1.0)) for i,tags in self.facets.items()})
        self.kernel = self.mix(self.text)

    def mix(self, text):
        return {i:{j:0.46*(self.primary[i]==self.primary[j]) + 0.24*self.metadata[i][j]
                    + 0.30*text[i][j] for j in self.games} for i in self.games}

    def prior(self, genres, n):
        selected = set(genres)
        weight = 0.54/(1.0+0.38*n)
        return {i:weight*(1 if selected & self.matches[i] else
                          0.38 if selected & self.facets[i] else 0.0) for i in self.games}

    def rank(self, genres, reactions, owned=(), allowed=None, *, kernel=None, mode="mean", include_reviewed=False):
        """All modes use identical exclusions and stable ordering. No request-time fitting."""
        pool = [i for i in self.games if (include_reviewed or i not in reactions) and i not in owned
                and (allowed is None or i in allowed)]
        if not pool or not (genres or reactions or owned):
            return pool
        k = self.kernel if kernel is None else kernel
        pos = sorted(i for i,v in reactions.items() if v=="like" and i in k)
        neg = sorted(i for i,v in reactions.items() if v=="skip" and i in k)
        imported = sorted(i for i in owned if i in k and i not in reactions)
        prior = self.prior(genres,len(pos)+len(neg))
        # One rejection is weak evidence about the common genre. With no
        # positives, protect the selected genres or the rejected genre's center.
        protected = {}
        if mode == "hybrid" and neg:
            anchor = pos or [i for i in k if self.matches[i].intersection(genres)]
            if anchor:
                u = direction(k,anchor)
                protected = dict.fromkeys(neg,u)
            else:
                for genre in {self.primary[j] for j in neg}:
                    u = direction(k,[i for i in k if self.primary[i]==genre])
                    protected.update({j:u for j in neg if self.primary[j]==genre})
        counts = Counter(self.primary[j] for j in neg)

        def penalty(i,j):
            raw = k[i][j]
            if j not in protected:
                return raw
            u = protected[j]
            residual = max(0.0,raw-u.get(i,0)*u.get(j,0))
            # Gradually restore the shared component after repeated skips.
            common = min(0.90, 0.12 + 0.30*(counts[self.primary[j]]-1))
            return common*max(raw,0) + (1-common)*residual

        combine = mean if mode=="mean" else soft_match

        def score(i):
            positive = combine([k[i][j] for j in pos])
            negative = combine([penalty(i,j) for j in neg])
            library = combine([k[i][j] for j in imported])
            return prior[i] + positive - 0.45*negative + 0.18*library

        pool.sort(key=score,reverse=True)
        if not genres and not imported and not pos and len(neg)==1:
            # One exploratory spot in the first five for the least similar sibling.
            siblings = [i for i in pool if self.primary[i]==self.primary[neg[0]]]
            if siblings and not set(siblings).intersection(pool[:4]):
                probe = min(siblings,key=lambda i:k[i][neg[0]])
                pool.remove(probe)
                pool.insert(3,probe)
        return pool

    def reason(self, game, genres, reactions, kernel=None):
        if game is None:
            return ""
        likes = [j for j,v in reactions.items() if v=="like" and j in self.games]
        if likes:
            anchor = max(likes,key=(kernel or self.kernel)[game].get)
            shared = self.facets[game] & self.facets[anchor]
            if shared:
                title = self.games[anchor]["title"]
                return f"Тебе понравилась «{title}». Общее у двух игр — {', '.join(sorted(shared)).lower()}."
        matched = sorted(self.matches[game].intersection(genres))
        if matched:
            return "Совпадает с твоим выбором жанров — " + ", ".join(matched) + "."
        return ""
