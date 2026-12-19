import numpy as np
from memelite import fimo
from memelite.io import read_meme

from .common import onehot

P_THRESHOLD = 1e-4


def read_meme_pfm(path):
    return np.asarray(next(iter(read_meme(path).values()))).T


def scan(meme_path, seqs, threshold=P_THRESHOLD):
    seqs = np.asarray(seqs)
    hits = [dict() for _ in range(len(seqs))]
    if len(seqs) == 0:
        return hits
    df = fimo(meme_path, onehot(seqs), threshold=threshold)[0]
    for s, start, strand, p in zip(df["sequence_name"], df["start"], df["strand"], df["p-value"]):
        hits[int(s)][(int(start), strand)] = float(p)
    return hits


def best_pvalue(meme_path, seqs):
    seqs = np.asarray(seqs)
    if len(seqs) == 0:
        return np.zeros(0)
    df = fimo(meme_path, onehot(seqs), threshold=1.0)[0]
    best = np.ones(len(seqs))
    g = df.groupby("sequence_name")["p-value"].min()
    best[g.index.astype(int)] = g.values
    return best


def created_hits(meme_path, originals, counterfactuals):
    h_orig = scan(meme_path, originals)
    h_cf = scan(meme_path, counterfactuals)
    return [{k: v for k, v in c.items() if k not in o} for o, c in zip(h_orig, h_cf)]
