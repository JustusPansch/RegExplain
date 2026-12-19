import random
import time

import numpy as np
import torch
from captum.attr import DeepLift
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .common import L, dinuc_shuffle, onehot
from .model import predict


def ism(net, seqs, batch=4096):
    seqs = np.asarray(seqs)
    n = len(seqs)
    p0 = predict(net, seqs)
    pos = np.repeat(np.arange(L), 4)
    base = np.tile(np.arange(4), L)
    mutants = np.repeat(seqs, 4 * L, axis=0).reshape(n, 4 * L, L)
    mutants[:, np.arange(4 * L), pos] = base
    p = predict(net, mutants.reshape(-1, L), batch=batch).reshape(n, L, 4)
    delta = (p - p0[:, None, None]).transpose(0, 2, 1)
    obs = onehot(seqs).astype(bool)
    delta[obs] = 0.0
    score = -delta.sum(1) / 3.0
    return delta, score


def shuffled_references(seq, n_refs, rng):
    return np.stack([dinuc_shuffle(seq, rng) for _ in range(n_refs)])


def deeplift(net, seqs, reference="shuffle", n_refs=10, seed=0, batch=64):
    seqs = np.asarray(seqs)
    rng = random.Random(seed)
    dl = DeepLift(net)
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        x = torch.from_numpy(onehot(chunk))
        if reference == "shuffle":
            refs = np.stack([shuffled_references(s, n_refs, rng) for s in chunk])
            base = torch.from_numpy(onehot(refs.reshape(-1, L)))
            xin = x.repeat_interleave(n_refs, dim=0)
            a = dl.attribute(xin, baselines=base).detach().numpy()
            a = a.reshape(len(chunk), n_refs, 4, L).mean(1)
        elif reference == "uniform":
            a = dl.attribute(x, baselines=torch.full_like(x, 0.25)).detach().numpy()
        else:
            raise ValueError(reference)
        out.append(a)
    attr = np.concatenate(out)
    return attr, attr.sum(1)


def timed(fn, *args, **kw):
    t0 = time.time()
    out = fn(*args, **kw)
    return out, time.time() - t0


def motif_auprc(scores, mask):
    return np.array([average_precision_score(m, np.abs(s)) for s, m in zip(scores, mask)])


def per_seq_spearman(a, b):
    return np.array([spearmanr(x, y)[0] for x, y in zip(a, b)])


def deletion_curves(net, seqs, scores, fracs, seed=0, random_order=False):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    seqs = np.asarray(seqs)
    variants = []
    for s, sc in zip(seqs, scores):
        bg = dinuc_shuffle(s, rng)
        order = nrng.permutation(L) if random_order else np.argsort(-np.asarray(sc))
        for f in fracs:
            k = int(round(f * L))
            v = s.copy()
            v[order[:k]] = bg[order[:k]]
            variants.append(v)
    p = predict(net, np.stack(variants))
    return p.reshape(len(seqs), len(fracs))


def curve_auc(fracs, probs):
    return np.trapezoid(probs, fracs, axis=1)
