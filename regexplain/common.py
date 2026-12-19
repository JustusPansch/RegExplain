import json
import os
import random

import numpy as np
import torch

from build_tier1 import dinuc_shuffle as _dinuc_shuffle_str

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
for _d in (DATA, MODELS, RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)

TIER1_NPZ = os.path.join(ROOT, "tier1_CTCF_K562.npz")
TIER1_MEME = os.path.join(ROOT, "tier1_CTCF_K562.meme")
TIER0_MEME = os.path.join(DATA, "tier0_GATA1.meme")

L = 101
ALPHABET = "ACGT"
BACKGROUND = np.array([0.3, 0.2, 0.2, 0.3])

WINDOW = np.arange(30, 71)

GATA1_PFM = np.array([
    [0.10, 0.05, 0.05, 0.80],
    [0.03, 0.03, 0.91, 0.03],
    [0.91, 0.03, 0.03, 0.03],
    [0.03, 0.03, 0.03, 0.91],
    [0.91, 0.03, 0.03, 0.03],
    [0.88, 0.04, 0.04, 0.04],
    [0.05, 0.05, 0.85, 0.05],
])

SEEDS = {
    "tier0_data_a": 1, "tier0_data_b": 2,
    "tier0_model_a": 11, "tier0_model_b": 12,
    "tier1_model_a": 21, "tier1_model_b": 22,
    "e2_select": 100, "e3_select": 200, "shuffle": 300, "control": 400,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def onehot(seqs):
    seqs = np.asarray(seqs)
    n, length = seqs.shape
    X = np.zeros((n, 4, length), dtype=np.float32)
    X[np.arange(n)[:, None], seqs.astype(int), np.arange(length)[None, :]] = 1.0
    return X


def to_str(seq):
    return "".join(ALPHABET[int(b)] for b in seq)


def from_str(s):
    return np.array([ALPHABET.index(c) for c in s], dtype=np.int8)


def dinuc_shuffle(seq, rng):
    return from_str(_dinuc_shuffle_str(to_str(seq), rng))


def gc_content(seqs):
    seqs = np.atleast_2d(seqs)
    return ((seqs == 1) | (seqs == 2)).mean(axis=1)


def iqr_summary(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"median": float("nan"), "q1": float("nan"), "q3": float("nan"), "n": 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3),
            "mean": float(x.mean()), "n": int(len(x))}


def fmt_iqr(s, digits=2):
    return f"{s['median']:.{digits}f} ({s['q1']:.{digits}f}-{s['q3']:.{digits}f})"


def save_json(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    return path


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
