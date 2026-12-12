"""CPU retrieval. No access to the label file. Rows are ordered by SHA256(game id)."""
import hashlib
import json
from pathlib import Path
import numpy as np
from backend.recommender import tfidf

HERE = Path(__file__).resolve().parent
NAMES = {
    'fixed':'Фиксированный порядок', 'category':'Категории', 'lex':'TF-IDF + категории',
    'bge_meta':'BGE + категории', 'e5_meta':'E5 + категории',
    'e5':'E5 · название', 'clip':'CLIP · обложка', 'mix':'E5 + CLIP',
    'mix_meta':'E5 + CLIP + категории', 'walk':'Граф соседей', 'ridge':'Ядерная регрессия',
    'turns':'По очереди от лайков'
}
PROBES = {'fixed':'По порядку', 'far':'Самая непохожая', 'gain':'Охват соседей'}


def norm(x):
    return x / np.maximum(1e-10,np.linalg.norm(x,axis=1,keepdims=True))


def dense(rows):
    vocab = {s:i for i,s in enumerate(sorted(set().union(*rows)))}
    result = np.zeros((len(rows),len(vocab)),dtype=float)
    for i,features in enumerate(rows):
        for s,w in features.items():
            result[i,vocab[s]] = w
    return norm(result)


def gram(x):
    return np.round(x @ x.T,8)


def logmeanexp(x):
    if not len(x):
        return 0.
    return .1*np.log(np.exp(10*x).mean(axis=0))


class Ranker:
    def __init__(self):
        raw = (HERE/'catalog.json').read_bytes()
        self.rows = json.loads(raw)
        self.ids = [r['id'] for r in self.rows]
        self.index = {i:j for j,i in enumerate(self.ids)}
        self.K = {}
        with np.load(HERE/'features.npz',allow_pickle=False) as data:
            if data['catalog'].item() != hashlib.sha256(raw).hexdigest() or list(data['ids'])!=self.ids:
                raise ValueError('Catalog changed. Rebuild features.')
            for key in ('e5','clip','bge'):
                z = data[key].astype(float)
                self.K[key] = gram(norm(z-z.mean(axis=0)))
        self.K['category'] = gram(dense([dict.fromkeys(r['cats'],1.) for r in self.rows]))
        self.K['mix'] = .5*(self.K['e5']+self.K['clip'])
        # Same coefficients as Playdeck. The constant primary genre term
        # cancels under mean aggregation within a fixed group.
        tokens = tfidf([{'id':i,'description':r['title']} for i,r in enumerate(self.rows)])
        self.K['lex'] = .30*gram(dense(list(tokens.values())))+.24*self.K['category']
        for key in ('bge','e5','mix'):
            self.K[key+'_meta'] = .46 + .30*self.K[key] + .24*self.K['category']
        # A two-hop recommendation can link games with no direct similarity.
        # Diffuse on the unlabeled catalog, with 8 outgoing edges per node.
        s = self.K['mix'].copy()
        np.fill_diagonal(s,-np.inf)
        nn = np.argsort(-s,axis=1,kind='stable')[:,:8]
        P = np.zeros_like(s)
        a = np.arange(len(s))[:,None]
        P[a,nn] = np.exp(10*s[a,nn])
        P /= P.sum(axis=1,keepdims=True)
        self.K['walk'] = .5*P + .3*P@P + .2*(P@P)@P

    def top(self, name, pool, likes=(), skips=(), k=5):
        """pool contains unseen eligible indices. Return at most k indices."""
        if name not in NAMES:
            raise ValueError(name)
        if name=='fixed' or not len(pool) or not (len(likes) or len(skips)):
            return pool[:k]
        kernel = self.K['mix' if name in ('turns','ridge') else name]
        return select(name,kernel,pool,likes,skips,k)

    def probe(self, policy, available, rejected):
        """Choose the next probe on a streak of dislikes. Only support games are selectable."""
        if policy=='fixed':
            return available[0]
        if policy not in PROBES:
            raise ValueError(policy)
        x = self.K['mix'][np.ix_([*rejected,*available],available)]
        prev,options = x[:len(rejected)],x[len(rejected):]
        if policy=='far':
            return available[prev.mean(axis=0).argmin()]
        # Facility-location gain. A game close to several unexplored
        # alternatives may be more informative than a single distant outlier.
        covered = np.maximum(0.,prev.max(axis=0))
        gain = np.maximum(0.,options-covered).sum(axis=1)
        return available[gain.argmax()]


def select(name,kernel,pool,likes,skips,k,bias=0.):
    """Common scoring and allocation across both catalogs."""
    if not (len(likes) or len(skips)):
        return pool[np.argsort(-np.broadcast_to(bias,len(pool)),kind="stable")[:k]]
    observed = [*likes,*skips]
    x = kernel[np.ix_(observed,pool)]
    n = len(likes)
    pos,neg = x[:n],x[n:]
    minus = .45*neg.mean(axis=0) if len(neg) else 0.
    if name=='ridge':
        # Small linear solve over answers only. No fit on held-out games.
        alpha = np.linalg.solve(kernel[np.ix_(observed,observed)]+.3*np.eye(len(observed)),
                                np.r_[np.ones(n),np.full(len(skips),-.45)])
        score = alpha @ x
    elif name=='turns' and n>=2:
        scores = bias+pos-minus
        order = np.argsort(-scores.max(axis=1),kind='stable')
        picks = []
        for t in range(min(k,len(pool))):
            j = scores[order[t%n]].argmax()
            picks.append(pool[j])
            scores[:,j] = -np.inf
        return np.array(picks)
    elif name.endswith('_meta') and len(neg):
        # Weak projected penalty, as in the original hybrid. Same group for all.
        if n:
            u = kernel[list(likes)].sum(axis=0) / np.sqrt(max(kernel[np.ix_(likes,likes)].sum(),1e-10))
        else:
            anchor = np.r_[pool,skips].astype(int)
            u = kernel[anchor].sum(axis=0) / np.sqrt(max(kernel[np.ix_(anchor,anchor)].sum(),1e-10))
        common = min(.90,.12+.30*(len(neg)-1))
        residual = np.maximum(0.,neg-np.outer(u[list(skips)],u[pool]))
        score = logmeanexp(pos)-.45*logmeanexp(common*np.maximum(neg,0.)+(1-common)*residual)
    elif name.endswith('_meta'):
        score = logmeanexp(pos)
    else:
        score = (pos.mean(axis=0) if n else 0.)-minus
    return pool[np.argsort(-np.round(score+bias,10),kind='stable')[:k]]
