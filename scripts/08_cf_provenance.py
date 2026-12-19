import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from regexplain.common import RESULTS, WINDOW, iqr_summary, save_json
from regexplain.data import load_tier
from regexplain.metrics import valid_unique
from regexplain.model import load_model

METHODS = ["dice_gradient", "dice_genetic", "greedy"]


def main():
    out = {}
    for tier in ("tier0", "tier1"):
        (X, y), _, _ = load_tier(tier)
        pos, neg = X[y == 1][:, WINDOW], X[y == 0][:, WINDOW]
        d = np.load(os.path.join(RESULTS, f"e3_cfs_{tier}.npz"))
        queries = d["queries"]
        net = load_model(f"{tier}_a")
        out[tier] = {"queries_to_positive": iqr_summary(
            [(pos != q[WINDOW]).sum(1).min() for q in queries])}
        for m in METHODS:
            dp, dn = [], []
            for q in range(len(queries)):
                for c in valid_unique(net, d[f"{m}__{q}"])[:4]:
                    w = c[WINDOW]
                    dp.append((pos != w).sum(1).min())
                    dn.append((neg != w).sum(1).min())
            dp = np.array(dp)
            out[tier][m] = {"to_positive": iqr_summary(dp), "to_negative": iqr_summary(dn),
                            "frac_within_5_of_positive": float((dp <= 5).mean()),
                            "frac_exact_copy": float((dp == 0).mean())}
            print(f"{tier} {m:14s} nearest training positive window: median {np.median(dp):.1f}, "
                  f"<=5 edits {100 * (dp <= 5).mean():.0f}%, exact copy {100 * (dp == 0).mean():.0f}%; "
                  f"nearest negative median {np.median(dn):.1f}")
    save_json(out, "e3_provenance.json")


if __name__ == "__main__":
    main()
