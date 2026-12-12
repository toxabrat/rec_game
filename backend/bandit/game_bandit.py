import argparse
import json
from pathlib import Path

import numpy as np

MODEL = 'GulkoA/gamespace.2'


def log_mean_exp(S, tau=0.1):
    z = S / tau
    m = z.max(axis=1, keepdims=True)
    return tau * (m[:, 0] + np.log(np.exp(z - m).mean(axis=1)))


def uncertainty(K, seen, reg=0.1):
    if not seen:
        return np.sqrt(np.maximum(np.diag(K), 0))
    h = np.asarray(seen, dtype=int)
    K_hh = K[np.ix_(h, h)]
    K_hx = K[h, :]
    solution = np.linalg.solve(K_hh + reg * np.eye(len(h)), K_hx)
    variance = np.diag(K) - (K_hx * solution).sum(axis=0)
    return np.sqrt(np.maximum(variance, 0))


def normalize_vector(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.zeros_like(v)


def genre_centroids(X, G):
    """One unit-length prototype per genre, in the game feature space."""
    return np.stack([
        normalize_vector(X[G[:, j] > 0].mean(axis=0))
        if np.any(G[:, j] > 0) else np.zeros(X.shape[1])
        for j in range(G.shape[1])
    ]) if G.shape[1] else np.empty((0, X.shape[1]))


class Recommender:
    def __init__(self, S, K, X, G, primary_genres, base=None, prior=None,
                 tau=0.1, gamma=0.4, beta=0.2, reg=0.1):
        self.S, self.K, self.X = S, K, X
        self.base = np.zeros(len(S)) if base is None else np.asarray(base, dtype=float)
        self.tau, self.gamma, self.beta, self.reg = tau, gamma, beta, reg
        self.liked, self.disliked = [], []
        self.centroids = genre_centroids(X, G)
        self.primary_genres = primary_genres
        selected = (np.flatnonzero(prior) if prior is not None
                    else np.empty(0, dtype=int))
        self.u0 = (normalize_vector(self.centroids[selected].mean(axis=0))
                   if len(selected) else np.zeros(X.shape[1]))

    def feedback(self, i, liked):
        if i in self.liked or i in self.disliked:
            raise ValueError('Игра уже оценена')
        (self.liked if liked else self.disliked).append(i)

    def protected_direction(self, n):
        """Local positive direction for a particular disliked game."""
        anchors = [self.X[p] for p in self.liked]
        if np.linalg.norm(self.u0) > 1e-12:
            anchors.append(self.u0)
        if anchors:
            P = np.asarray(anchors)
            logits = (P @ self.X[n]) / self.tau
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            direction = normalize_vector(weights @ P)
            if np.linalg.norm(direction) > 1e-12:
                return direction
        # Cold start: the first listed genre is treated as the macro-genre.
        g = self.primary_genres[n]
        if g >= 0:
            return self.centroids[g]
        # No genre or usable positive direction: no projection possible.
        return np.zeros(self.X.shape[1])

    def negative_vectors(self):
        """Recompute all dislikes against the current positive anchors."""
        residuals = []
        for n in self.disliked:
            v = self.X[n]
            u = self.protected_direction(n)  # unit vector (or zero)
            residuals.append(v - max(0.0, float(v @ u)) * u)
        return np.asarray(residuals).reshape(-1, self.X.shape[1])

    def scores(self):
        pos = (log_mean_exp(self.S[:, self.liked], self.tau)
               if self.liked else self.base.copy())
        # Do not L2-normalize residuals: a small residual is a weak negative.
        neg = (np.maximum(log_mean_exp(self.X @ self.negative_vectors().T,
                                       self.tau), 0)
               if self.disliked else np.zeros(len(self.S)))
        seen = self.liked + self.disliked
        unc = uncertainty(self.K, seen, self.reg)
        total = pos - self.gamma * neg + self.beta * unc
        total[seen] = -np.inf
        return total, pos, neg, unc

    def ranking(self):
        total, *_ = self.scores()
        order = np.argsort(-total, kind='stable')
        return order[np.isfinite(total[order])]


def build_matrices(games, device, kernel, ell, review_weight):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device=device)
    texts = [f"{g['title']}. {g['description']}" for g in games]
    E = np.asarray(model.encode(texts, normalize_embeddings=True,
                               show_progress_bar=True), dtype=np.float64)
    genres = sorted({x.lower().strip() for g in games for x in g['genres']})
    G = np.array([[x in {y.lower().strip() for y in g['genres']}
                   for x in genres] for g in games], dtype=float)
    G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    # Positive-semidefinite base kernel, including explicit genres.
    X = np.concatenate([np.sqrt(0.7) * E, np.sqrt(0.3) * G], axis=1)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S_base = X @ X.T
    # Reviews are optional. Use a common explicit vector space so projections
    # and all content similarities are geometrically consistent.
    # The uncertainty kernel stays based on descriptions and genres (PSD).
    review_texts = []
    idx = []
    if review_weight > 0:
        for i, g in enumerate(games):
            raw = g.get('reviews') or []
            raw = [raw] if isinstance(raw, str) else raw
            raw = [r.strip() for r in raw if r.strip()]
            if raw:
                idx.append(i)
                review_texts.append(raw)
    if idx:
        flat = [r for group in review_texts for r in group]
        R = np.asarray(model.encode(flat, normalize_embeddings=True,
                                    show_progress_bar=True), dtype=float)
        means = np.array([a.mean(axis=0) for a in np.split(R, np.cumsum([len(r) for r in review_texts])[:-1])])
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        R_all = np.zeros((len(games), means.shape[1]), dtype=float)
        R_all[idx] = means
        X = np.concatenate([np.sqrt(1 - review_weight) * X,
                            np.sqrt(review_weight) * R_all], axis=1)
        # Games without reviews retain their original nonzero content vectors,
        # even if review_weight == 1.
        if review_weight == 1:
            missing = np.ones(len(games), dtype=bool)
            missing[idx] = False
            X[missing, :E.shape[1] + G.shape[1]] = np.concatenate(
                [np.sqrt(0.7) * E[missing], np.sqrt(0.3) * G[missing]], axis=1)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = X @ X.T
    if kernel == 'linear':
        K = S_base
    else:
        d2 = np.maximum(2 - 2 * S_base, 0)
        K = np.exp(-d2 / (2 * ell**2))
    return S, K, X, G, genres


def show_top(rec, games, k=5):
    scores, pos, neg, unc = rec.scores()
    print('\nTop рекомендаций:')
    print(f"{'Игра':27} {'Pos':>7} {'-γNeg':>7} {'βUnc':>7} {'Score':>8}")
    for i in rec.ranking()[:k]:
        print(f"{games[i]['title'][:27]:27} {pos[i]:7.3f} {-rec.gamma*neg[i]:7.3f} "
              f"{rec.beta*unc[i]:7.3f} {scores[i]:8.3f}")


def main():
    p = argparse.ArgumentParser(description='Локальная рекомендация игр с exploration')
    p.add_argument('catalog', nargs='?', type=Path, default=Path(__file__).with_name('games.json'))
    p.add_argument('--device', default=None, help='cpu, cuda или авто (по умолчанию)')
    p.add_argument('--kernel', choices=['linear', 'rbf'], default='linear')
    p.add_argument('--tau', type=float, default=0.1)
    p.add_argument('--gamma', type=float, default=0.4)
    p.add_argument('--beta', type=float, default=0.2)
    p.add_argument('--reg', type=float, default=0.1)
    p.add_argument('--ell', type=float, default=0.5)
    p.add_argument('--review-weight', type=float, default=0.3)
    args = p.parse_args()
    if min(args.tau, args.reg, args.ell) <= 0 or min(args.gamma, args.beta) < 0 or not 0 <= args.review_weight <= 1:
        p.error('tau, reg, ell > 0; gamma, beta >= 0; review-weight in [0, 1]')
    games = json.loads(args.catalog.read_text(encoding='utf-8'))
    if not games:
        p.error('Пустой каталог')
    for g in games:
        if 'title' not in g and 'name' in g:
            g['title'] = g['name']
    S, K, X, G, genres = build_matrices(games, args.device, args.kernel, args.ell, args.review_weight)
    genre_ids = {name: j for j, name in enumerate(genres)}
    primary_genres = [genre_ids[g['genres'][0].strip().lower()] if g['genres'] else -1
                      for g in games]
    print(f'\nЗагружено игр: {len(games)}. Ядро: {args.kernel}, beta: {args.beta}')
    print('Жанры:', ', '.join(genres))
    selected = {x.strip().lower() for x in input('Любимые жанры через запятую (Enter — пропустить): ').split(',') if x.strip()}
    unknown = selected - set(genres)
    if unknown:
        print('Неизвестные жанры проигнорированы:', ', '.join(sorted(unknown)))
    prior = np.asarray([g in selected for g in genres], dtype=float)
    base = G @ prior / max(np.linalg.norm(prior), 1e-12)
    rec = Recommender(S, K, X, G, primary_genres, base=base, prior=prior,
                      tau=args.tau, gamma=args.gamma, beta=args.beta, reg=args.reg)
    show_top(rec, games)
    while True:
        order = rec.ranking()
        if not len(order):
            print('\nВсе игры оценены.')
            break
        i = int(order[0])
        game = games[i]
        print(f"\n{'='*55}\n{game['title']} | {', '.join(game['genres'])}\n{game['description']}")
        print(f"Оценено: {len(rec.liked)+len(rec.disliked)}/{len(games)}")
        cmd = input('[+] интересно  [-] неинтересно  [t] top-5  [q] выход: ').strip().lower()
        if cmd == 'q':
            break
        if cmd == 't':
            show_top(rec, games)
            continue
        if cmd not in ('+', '-'):
            continue
        rec.feedback(i, cmd == '+')
        show_top(rec, games)
    print('\nПонравившиеся игры:')
    for i in rec.liked:
        print(' -', games[i]['title'])


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nВыход.')
