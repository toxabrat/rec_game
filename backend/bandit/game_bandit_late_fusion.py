import argparse
import json
from pathlib import Path

import numpy as np

MODEL = 'brunoramos09/game-similarity-bge-small'
VISUAL_MODEL = 'google/siglip2-base-patch16-256'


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


class Modality:
    """Independent feature space and bandit kernel for one signal."""
    def __init__(self, name, X, weight, G, kernel, ell):
        self.name, self.weight = name, weight
        self.X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        self.valid = np.linalg.norm(self.X, axis=1) > 1e-12
        self.S = np.clip(self.X @ self.X.T, -1, 1)
        if kernel == 'linear':
            self.K = self.S.copy()
        else:
            d2 = np.maximum(2 - 2 * self.S, 0)
            self.K = np.exp(-d2 / (2 * ell**2))
        # Missing vectors are not evidence, even with an RBF kernel.
        self.K *= self.valid[:, None] & self.valid[None, :]
        self.centroids = genre_centroids(self.X, G)


class Recommender:
    def __init__(self, modalities, G, primary_genres, base=None, prior=None,
                 tau=0.1, gamma=0.4, beta=0.2, reg=0.1):
        self.modalities = modalities
        self.n = len(G)
        self.base = np.zeros(self.n) if base is None else np.asarray(base, dtype=float)
        self.tau, self.gamma, self.beta, self.reg = tau, gamma, beta, reg
        self.liked, self.disliked = [], []
        self.primary_genres = primary_genres
        selected = np.flatnonzero(prior) if prior is not None else []
        self.u0 = {}
        for m in modalities:
            self.u0[m.name] = (normalize_vector(m.centroids[selected].mean(axis=0))
                               if len(selected) else np.zeros(m.X.shape[1]))

    def feedback(self, i, liked):
        if not 0 <= i < self.n:
            raise IndexError('Индекс игры вне каталога')
        if i in self.liked or i in self.disliked:
            raise ValueError('Игра уже оценена')
        (self.liked if liked else self.disliked).append(i)

    def protected_direction(self, m, n, liked):
        anchors = [m.X[p] for p in liked]
        u0 = self.u0[m.name]
        if np.linalg.norm(u0) > 1e-12:
            anchors.append(u0)
        if anchors:
            P = np.asarray(anchors)
            logits = (P @ m.X[n]) / self.tau
            weights = np.exp(logits - logits.max())
            direction = normalize_vector((weights / weights.sum()) @ P)
            if np.linalg.norm(direction) > 1e-12:
                return direction
        g = self.primary_genres[n]
        return m.centroids[g] if g >= 0 else np.zeros(m.X.shape[1])

    def negative_vectors(self, m, liked, disliked):
        residuals = []
        for n in disliked:
            v = m.X[n]
            u = self.protected_direction(m, n, liked)
            residuals.append(v - max(0.0, float(v @ u)) * u)
        return np.asarray(residuals).reshape(-1, m.X.shape[1])

    def modality_scores(self, m):
        liked = [i for i in self.liked if m.valid[i]]
        disliked = [i for i in self.disliked if m.valid[i]]
        zero = np.zeros(self.n)
        pos = log_mean_exp(m.S[:, liked], self.tau) if liked else zero.copy()
        neg = (np.maximum(log_mean_exp(m.X @ self.negative_vectors(m, liked, disliked).T,
                                       self.tau), 0)
               if disliked else zero.copy())
        unc = uncertainty(m.K, liked + disliked, self.reg)
        # Pos/neg use only channels with valid feedback; exploration is available
        # even before any feedback. Missing candidate features never contribute.
        return (pos, neg, unc), (m.valid & bool(liked), m.valid & bool(disliked), m.valid)

    def score_details(self):
        """Late fusion: independently aggregate each modality's pos/neg/unc."""
        rows = [self.modality_scores(m) for m in self.modalities]
        denominators = np.zeros((3, self.n))
        for m, (_, masks) in zip(self.modalities, rows):
            denominators += m.weight * np.asarray(masks)
        denominators = np.where(denominators > 0, denominators, 1.0)
        parts = {}
        sums = np.zeros((3, self.n))
        for m, (values, masks) in zip(self.modalities, rows):
            weighted = m.weight * np.asarray(values) * np.asarray(masks) / denominators
            sums += weighted
            p, n, u = weighted
            parts[m.name] = p - self.gamma * n + self.beta * u
        # Preserve the original explicit genre prior until the first like.
        cold_prior = self.base.copy() if not self.liked else np.zeros(self.n)
        pos, neg, unc = sums
        pos = pos + cold_prior
        total = pos - self.gamma * neg + self.beta * unc
        total[self.liked + self.disliked] = -np.inf
        return total, pos, neg, unc, parts, cold_prior

    def scores(self):
        return self.score_details()[:4]

    def ranking(self):
        total, *_ = self.scores()
        order = np.argsort(-total, kind='stable')
        return order[np.isfinite(total[order])]


def encode_images(games, images_dir, device, batch_size=16):
    """Return normalized image embeddings in catalog order (zero for missing images)."""
    import warnings
    from PIL import Image, ImageOps

    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        warnings.warn(f'Директория {images_dir} не найдена. Используем только текст и жанры.')
        return np.empty((len(games), 0), dtype=float)

    # Support files named exactly <id>, as well as <id>.jpg/.png/.webp/etc.
    paths = {}
    extensions = {'', '.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.avif', '.tif', '.tiff', '.jfif'}
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            paths.setdefault(path.stem, []).append(path)

    model = processor = None
    V = None
    missing = []
    for start in range(0, len(games), batch_size):
        images, indices = [], []
        for i in range(start, min(start + batch_size, len(games))):
            game_id = str(games[i].get('id', ''))
            for path in paths.get(game_id, []):
                try:
                    with Image.open(path) as img:
                        images.append(ImageOps.exif_transpose(img).convert('RGB'))
                    indices.append(i)
                    break
                except (OSError, ValueError) as exc:
                    warnings.warn(f'Не удалось открыть {path}: {exc}')
            else:
                missing.append(game_id or f'index={i}')

        if not images:
            continue
        if model is None:
            import torch
            from transformers import AutoModel, AutoProcessor
            device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
            processor = AutoProcessor.from_pretrained(VISUAL_MODEL)
            model = AutoModel.from_pretrained(VISUAL_MODEL).to(device).eval()

        inputs = processor(images=images, return_tensors='pt').to(device)
        with torch.inference_mode():
            features = model.get_image_features(**inputs)
            # transformers 4.x returns a tensor; newer versions may return a model output.
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            features = torch.nn.functional.normalize(features.float(), dim=-1)
        features = features.cpu().numpy().astype(np.float64)
        if V is None:
            V = np.zeros((len(games), features.shape[1]), dtype=float)
        V[indices] = features

    if missing:
        warnings.warn(f'Нет доступных изображений для {len(missing)} игр: {", ".join(missing)}. '
                      'Для них используем текст и жанры.')
    print(f'Изображения SigLIP 2: {len(games) - len(missing)}/{len(games)}')
    return V if V is not None else np.empty((len(games), 0), dtype=float)


def game_text(g):
    # Match the model's training inputs: name, genres, themes and summary.
    return (f"{g['title']}. Genres: {', '.join(g.get('genres') or [])}. "
            f"Themes: {', '.join(g.get('tags') or [])}. "
            f"Summary: {g.get('description') or ''}")


def build_matrices(games, device, kernel, ell, review_weight=0.3,
                   images_dir='images', visual_weight=0.25, image_batch_size=16,
                   text_weight=0.525, genre_weight=0.225, text_model=MODEL):
    weights = dict(text=text_weight, genre=genre_weight, visual=visual_weight,
                   reviews=review_weight)
    if any(not np.isfinite(w) or w < 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError('Modality weights must be finite, nonnegative, with at least one positive')
    if image_batch_size <= 0:
        raise ValueError('image_batch_size must be positive')
    genres = sorted({x.lower().strip() for g in games for x in g['genres']})
    G = np.array([[x in {y.lower().strip() for y in g['genres']}
                   for x in genres] for g in games], dtype=float)
    G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    features = {}
    review_texts, idx = [], []
    if review_weight > 0:
        for i, g in enumerate(games):
            raw = g.get('reviews') or []
            raw = [raw] if isinstance(raw, str) else raw
            raw = [r.strip() for r in raw if isinstance(r, str) and r.strip()]
            if raw:
                idx.append(i)
                review_texts.append(raw)
    if text_weight > 0 or idx:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(text_model, device=device)
        if text_weight > 0:
            features['text'] = np.asarray(model.encode(
                [game_text(g) for g in games], normalize_embeddings=True,
                show_progress_bar=True), dtype=float)
        if idx:
            flat = [r for group in review_texts for r in group]
            R = np.asarray(model.encode(flat, normalize_embeddings=True,
                                        show_progress_bar=True), dtype=float)
            means = np.array([a.mean(axis=0) for a in np.split(
                R, np.cumsum([len(r) for r in review_texts])[:-1])])
            R_all = np.zeros((len(games), means.shape[1]), dtype=float)
            R_all[idx] = means
            features['reviews'] = R_all
        del model
    if genre_weight > 0:
        features['genre'] = G
    if visual_weight > 0:
        features['visual'] = encode_images(games, images_dir, device, image_batch_size)
    modalities = []
    for name, weight in weights.items():
        X = features.get(name)
        if weight > 0 and X is not None and np.any(np.linalg.norm(X, axis=1) > 1e-12):
            modalities.append(Modality(name, X, weight, G, kernel, ell))
    if not modalities:
        raise ValueError('Нет доступных признаков с положительным весом')
    return modalities, G, genres


def show_top(rec, games, k=5):
    scores, pos, neg, unc, parts, prior = rec.score_details()
    names = list(parts)
    print('\nTop рекомендаций (взвешенные вклады):')
    columns = ' '.join(f'{name:>8}' for name in names)
    print(f"{'Игра':27} {columns} {'Prior':>8} {'Score':>8}")
    order = np.argsort(-scores, kind='stable')
    order = order[np.isfinite(scores[order])]
    for i in order[:k]:
        vals = ' '.join(f'{parts[name][i]:8.3f}' for name in names)
        print(f"{games[i]['title'][:27]:27} {vals} {prior[i]:8.3f} {scores[i]:8.3f}")
        print(f"  Pos={pos[i]:.3f}  -gamma*Neg={-rec.gamma*neg[i]:.3f}  beta*Unc={rec.beta*unc[i]:.3f}")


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
    p.add_argument('--text-model', default=MODEL, help='SentenceTransformer для текста и отзывов')
    p.add_argument('--text-weight', type=float, default=0.525)
    p.add_argument('--genre-weight', type=float, default=0.225)
    p.add_argument('--review-weight', type=float, default=0.3)
    p.add_argument('--images-dir', type=Path, default=None,
                   help='Директория изображений (по умолчанию images рядом с каталогом)')
    p.add_argument('--visual-weight', type=float, default=0.25,
                   help='Вес визуальной близости; 0 отключает SigLIP 2')
    p.add_argument('--image-batch-size', type=int, default=16)
    args = p.parse_args()
    if min(args.tau, args.reg, args.ell) <= 0 or min(args.gamma, args.beta) < 0:
        p.error('tau, reg, ell > 0; gamma, beta >= 0')
    weights = [args.text_weight, args.genre_weight, args.visual_weight, args.review_weight]
    if any(not np.isfinite(w) or w < 0 for w in weights) or not any(weights) or args.image_batch_size <= 0:
        p.error('weights >= 0, at least one > 0; image-batch-size > 0')
    images_dir = args.images_dir if args.images_dir is not None else args.catalog.parent / 'images'
    games = json.loads(args.catalog.read_text(encoding='utf-8'))
    if not games:
        p.error('Пустой каталог')
    for g in games:
        if 'title' not in g and 'name' in g:
            g['title'] = g['name']
    modalities, G, genres = build_matrices(
        games, args.device, args.kernel, args.ell, args.review_weight,
        images_dir=images_dir, visual_weight=args.visual_weight,
        image_batch_size=args.image_batch_size, text_weight=args.text_weight,
        genre_weight=args.genre_weight, text_model=args.text_model,
    )
    genre_ids = {name: j for j, name in enumerate(genres)}
    primary_genres = [genre_ids[g['genres'][0].strip().lower()] if g['genres'] else -1
                      for g in games]
    print(f'\nЗагружено игр: {len(games)}. Ядро: {args.kernel}, beta: {args.beta}')
    print('Активные модальности:', ', '.join(f'{m.name}={m.weight:g} ({m.valid.sum()}/{len(games)})' for m in modalities))
    print('Жанры:', ', '.join(genres))
    selected = {x.strip().lower() for x in input('Любимые жанры через запятую (Enter — пропустить): ').split(',') if x.strip()}
    unknown = selected - set(genres)
    if unknown:
        print('Неизвестные жанры проигнорированы:', ', '.join(sorted(unknown)))
    prior = np.asarray([g in selected for g in genres], dtype=float)
    base = G @ prior / max(np.linalg.norm(prior), 1e-12)
    rec = Recommender(modalities, G, primary_genres, base=base, prior=prior,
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
