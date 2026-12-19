import numpy as np
from memelite.io import write_meme as _write_meme
from sklearn.metrics import roc_auc_score

from .common import BACKGROUND, GATA1_PFM, L


def information_content(pfm, background=BACKGROUND):
    return float((pfm * np.log2(pfm / background[None, :])).sum())


def log_odds(pfm, background=BACKGROUND):
    return np.log2(pfm / background[None, :])


def pwm_max_score(seqs, pfm, background=BACKGROUND):
    lo = log_odds(pfm, background)
    lo_rc = lo[::-1, ::-1]
    w = lo.shape[0]
    seqs = np.asarray(seqs, dtype=int)
    n, length = seqs.shape
    idx = np.arange(length - w + 1)[:, None] + np.arange(w)[None, :]
    win = seqs[:, idx]
    cols = np.arange(w)[None, None, :]
    fwd = lo[cols, win].sum(-1)
    rev = lo_rc[cols, win].sum(-1)
    return np.maximum(fwd, rev).max(axis=1)


def simulate(n, seed, pfm=GATA1_PFM, background=BACKGROUND, length=L,
             max_instances=3):
    rng = np.random.default_rng(seed)
    w = pfm.shape[0]
    seqs = rng.choice(4, size=(n, length), p=background).astype(np.int8)
    y = np.zeros(n, dtype=np.float32)
    y[rng.permutation(n)[: n // 2]] = 1.0
    mask = np.zeros((n, length), dtype=bool)
    starts = -np.ones((n, max_instances), dtype=int)
    for i in np.flatnonzero(y):
        k = rng.integers(1, max_instances + 1)
        placed = []
        while len(placed) < k:
            s = int(rng.integers(0, length - w + 1))
            if all(abs(s - p) >= w for p in placed):
                placed.append(s)
        for j, s in enumerate(sorted(placed)):
            motif = np.array([rng.choice(4, p=pfm[r]) for r in range(w)], dtype=np.int8)
            seqs[i, s:s + w] = motif
            mask[i, s:s + w] = True
            starts[i, j] = s
    return seqs, y, mask, starts


def split_indices(n, seed, frac=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(n)
    a = int(frac[0] * n)
    b = a + int(frac[1] * n)
    split = np.empty(n, dtype="<U5")
    split[perm[:a]], split[perm[a:b]], split[perm[b:]] = "train", "val", "test"
    return split


def ceiling_auroc(seqs, y, pfm=GATA1_PFM):
    return float(roc_auc_score(y, pwm_max_score(seqs, pfm)))


def write_meme(pfm, name, path):
    _write_meme(path, {name: pfm.T})
