import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.calibration import calibration_curve

from regexplain.common import FIGURES, GATA1_PFM, RESULTS, SEEDS, TIER1_MEME, load_json, save_json
from regexplain.data import load_tier0, load_tier
from regexplain.model import evaluate, predict, save_model, train
from regexplain.motifs import read_meme_pfm
from regexplain.plotting import best_match, filter_pfms, pfm_logo

torch.set_num_threads(max(1, os.cpu_count() // 2))
MATCH_THRESHOLD = 0.75

RUNS = {
    "tier0_a": (lambda: load_tier0("a")[:3], SEEDS["tier0_model_a"], GATA1_PFM, "GATA1"),
    "tier0_b": (lambda: load_tier0("b")[:3], SEEDS["tier0_model_b"], GATA1_PFM, "GATA1"),
    "tier1_a": (lambda: load_tier("tier1"), SEEDS["tier1_model_a"], None, "CTCF MA0139.2"),
    "tier1_b": (lambda: load_tier("tier1"), SEEDS["tier1_model_b"], None, "CTCF MA0139.2"),
}


def main(only=None):
    path = os.path.join(RESULTS, "e1_models.json")
    results = load_json("e1_models.json") if only and os.path.exists(path) else {}
    ctcf = read_meme_pfm(TIER1_MEME)
    fig_cal, ax_cal = plt.subplots(figsize=(3.2, 3.0))
    for name, (loader, seed, motif, motif_name) in RUNS.items():
        if only and name not in only:
            continue
        motif = ctcf if motif is None else motif
        tr, va, te = loader()
        print(f"[{name}] train {len(tr[1])} val {len(va[1])} test {len(te[1])}, seed {seed}")
        net, info = train(tr, va, seed)
        save_model(net, name)
        ev = evaluate(net, te)
        print(f"[{name}] test AUROC {ev['auroc']:.3f} AUPRC {ev['auprc']:.3f} "
              f"({info['seconds']:.0f} s)")

        p = predict(net, te[0])
        frac_pos, mean_pred = calibration_curve(te[1], p, n_bins=10, strategy="quantile")
        ax_cal.plot(mean_pred, frac_pos, marker="o", ms=3, label=name)

        pos = te[0][te[1] == 1][:3000]
        pfms, counts = filter_pfms(net, pos)
        matches = [best_match(f, motif) if c >= 20 else (np.nan, 0, "+")
                   for f, c in zip(pfms, counts)]
        r = np.array([m[0] for m in matches])
        n_match = int(np.nansum(r >= MATCH_THRESHOLD))
        order = np.argsort(-np.nan_to_num(r, nan=-1))
        print(f"[{name}] filters matching {motif_name} (r >= {MATCH_THRESHOLD}): "
              f"{n_match}/{len(r)}; best r = {np.nanmax(r):.2f}")

        if name == "tier1_a":
            fig, axes = plt.subplots(2, 4, figsize=(9, 2.8))
            pfm_logo(motif, axes[0, 0], f"known: {motif_name}")
            for ax, f in zip(axes.flat[1:], order[:7]):
                pfm_logo(pfms[f], ax, f"filter {f}  r={r[f]:.2f}")
            fig.suptitle(f"{name}: first-layer filters, best matches to {motif_name}", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(FIGURES, f"e1_filters_{name}.png"))
            plt.close(fig)

        results[name] = {**ev, "seed": seed, "train_seconds": info["seconds"],
                         "best_val_auroc": info["best_val_auroc"],
                         "epochs": len(info["history"]),
                         "calibration": {"mean_pred": mean_pred, "frac_pos": frac_pos},
                         "filters_matching": n_match, "filters_total": len(r),
                         "filter_match_threshold": MATCH_THRESHOLD,
                         "best_filter_r": float(np.nanmax(r)),
                         "filter_r": r}

    ax_cal.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax_cal.set_xlabel("mean predicted P(bound)")
    ax_cal.set_ylabel("fraction bound")
    ax_cal.set_title("E1 calibration (test split)")
    ax_cal.legend(fontsize=7)
    fig_cal.tight_layout()
    fig_cal.savefig(os.path.join(FIGURES, "e1_calibration.png"))
    save_json(results, "e1_models.json")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
