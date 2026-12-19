import matplotlib

matplotlib.use("Agg")
import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .common import onehot

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def pfm_logo(pfm, ax, title=None):
    df = pd.DataFrame(pfm, columns=list("ACGT"))
    ic = logomaker.transform_matrix(df, from_type="probability", to_type="information")
    logomaker.Logo(ic, ax=ax, color_scheme="classic")
    ax.set_ylim(0, 2)
    ax.set_xticks([])
    if title:
        ax.set_title(title, fontsize=8)


def attribution_logo(seq, scores, ax):
    mat = onehot(seq[None])[0].T * np.asarray(scores)[:, None]
    logomaker.Logo(pd.DataFrame(mat, columns=list("ACGT")), ax=ax, color_scheme="classic")
    ax.axhline(0, color="grey", lw=0.5)


@torch.no_grad()
def filter_pfms(net, seqs, frac=0.5, pseudocount=0.01):
    x = torch.from_numpy(onehot(seqs))
    act = net.relu1(net.conv1(x)).numpy()
    k = net.conv1.kernel_size[0]
    n_f = act.shape[1]
    pfms = np.zeros((n_f, k, 4))
    counts = np.zeros(n_f, dtype=int)
    for f in range(n_f):
        a = act[:, f, :]
        thr = frac * a.max()
        if thr <= 0:
            pfms[f] = 0.25
            continue
        ii, jj = np.nonzero(a > thr)
        windows = seqs[ii[:, None], jj[:, None] + np.arange(k)[None, :]]
        c = np.stack([(windows == b).sum(0) for b in range(4)], axis=1) + pseudocount
        pfms[f] = c / c.sum(1, keepdims=True)
        counts[f] = len(ii)
    return pfms, counts


def best_match(filter_pfm, motif_pfm, min_overlap=None):
    w = motif_pfm.shape[0]
    k = filter_pfm.shape[0]
    min_overlap = min_overlap or min(w, k)
    best = (-1.0, 0, "+")
    for strand, m in (("+", motif_pfm), ("-", motif_pfm[::-1, ::-1])):
        for off in range(-(w - min_overlap), k - min_overlap + 1):
            fi = np.arange(max(0, off), min(k, off + w))
            if len(fi) < min_overlap:
                continue
            mi = fi - off
            cors = [np.corrcoef(filter_pfm[a], m[b])[0, 1] for a, b in zip(fi, mi)]
            r = float(np.nanmean(cors))
            if r > best[0]:
                best = (r, off, strand)
    return best
