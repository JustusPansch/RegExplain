import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from regexplain.attributions import (curve_auc, deeplift, deletion_curves, ism,
                                     motif_auprc, per_seq_spearman, timed)
from regexplain.common import (FIGURES, SEEDS, fmt_iqr,
                               iqr_summary, save_json)
from regexplain.data import load_tier, load_tier0
from regexplain.model import load_model, predict
from regexplain.plotting import attribution_logo

torch.set_num_threads(max(1, os.cpu_count() // 2))
N_SEQ = 200
FRACS = np.arange(102) / 101


def run(tier):
    net = load_model(f"{tier}_a")
    if tier == "tier0":
        _, _, (X, y), extras = load_tier0("a")
        mask_all = extras["test_mask"]
    else:
        _, _, (X, y) = load_tier("tier1")
        mask_all = None
    rng = np.random.default_rng(SEEDS["e2_select"])
    idx = np.sort(rng.choice(np.flatnonzero(y == 1), N_SEQ, replace=False))
    seqs = X[idx]

    (_, s_ism), t_ism = timed(ism, net, seqs)
    (_, s_dl), t_dl = timed(deeplift, net, seqs, "shuffle", seed=SEEDS["shuffle"])
    (_, s_dlu), t_dlu = timed(deeplift, net, seqs, "uniform")
    rnd = np.random.default_rng(SEEDS["control"]).random(s_ism.shape)
    scores = {"ISM": s_ism, "DeepLIFT (shuffled ref)": s_dl,
              "DeepLIFT (uniform ref)": s_dlu, "random": rnd}

    res = {"n_sequences": N_SEQ, "model": f"{tier}_a",
           "mean_p_bound": float(predict(net, seqs).mean()),
           "seconds_per_sequence": {"ISM": t_ism / N_SEQ,
                                    "DeepLIFT (shuffled ref)": t_dl / N_SEQ,
                                    "DeepLIFT (uniform ref)": t_dlu / N_SEQ}}

    if mask_all is not None:
        mask = mask_all[idx]
        res["motif_auprc"] = {k: iqr_summary(motif_auprc(v, mask)) for k, v in scores.items()}
        res["mask_fraction"] = float(mask.mean())
        res["motif_auprc_pooled"] = {
            k: float(average_precision_score(mask.ravel(), np.abs(v).ravel()))
            for k, v in scores.items()}
        copies = (extras["test_starts"][idx] >= 0).sum(1)
        res["motif_auprc_by_copies"] = {
            k: {int(c): iqr_summary(motif_auprc(v[copies == c], mask[copies == c]))
                for c in np.unique(copies)} for k, v in scores.items()}
        res["mean_abs_score_on_motif_by_copies"] = {
            k: {int(c): float(np.abs(v[copies == c])[mask[copies == c]].mean())
                for c in np.unique(copies)} for k, v in scores.items()}

    res["spearman_dl_vs_ism"] = iqr_summary(per_seq_spearman(s_dl, s_ism))
    res["spearman_dl_uniform_vs_ism"] = iqr_summary(per_seq_spearman(s_dlu, s_ism))
    res["reference_sensitivity_spearman"] = iqr_summary(per_seq_spearman(s_dl, s_dlu))

    curves = {}
    for k, v in scores.items():
        curves[k] = deletion_curves(net, seqs, v, FRACS, seed=SEEDS["shuffle"],
                                    random_order=(k == "random"))
    res["deletion_auc"] = {k: iqr_summary(curve_auc(FRACS, c)) for k, c in curves.items()}
    res["deletion_curve_mean"] = {k: c.mean(0) for k, c in curves.items()}
    res["fracs"] = FRACS

    if tier == "tier0":
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        for k, c in curves.items():
            ax.plot(FRACS * 100, c.mean(0), label=f"{k} (AUC {np.median(curve_auc(FRACS, c)):.2f})",
                    ls="--" if k == "random" else "-")
        ax.set_xlabel("% of positions replaced (top by attribution)")
        ax.set_ylabel("mean P(bound)")
        ax.set_title(f"E2 deletion curve, {tier}")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, f"e2_deletion_{tier}.png"))
        plt.close(fig)

        j = int(np.random.default_rng(SEEDS["e2_select"] + 1).integers(N_SEQ))
        seq = seqs[j]
        marks = np.flatnonzero(mask[j])
        mark_label = "embedded GATA1"
        fig, axes = plt.subplots(3, 1, figsize=(9, 3.6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 3, 0.6]})
        attribution_logo(seq, s_ism[j], axes[0])
        axes[0].set_ylabel("ISM")
        attribution_logo(seq, s_dl[j], axes[1])
        axes[1].set_ylabel("DeepLIFT")
        axes[2].bar(marks, np.ones(len(marks)), width=1.0, color="tab:red")
        axes[2].set_yticks([])
        axes[2].set_ylabel(mark_label, rotation=0, ha="right", va="center", fontsize=7)
        axes[2].set_xlim(-0.5, len(seq) - 0.5)
        axes[2].set_xlabel("position")
        fig.suptitle(f"E2: attribution logo, {tier} test sequence #{idx[j]} "
                     f"(random pick), P(bound)={predict(net, seq[None])[0]:.3f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, f"e2_logo_{tier}.png"))
        plt.close(fig)

    save_json(res, f"e2_{tier}.json")
    print(f"== E2 {tier} ==")
    if "motif_auprc" in res:
        for k, v in res["motif_auprc"].items():
            print(f"  motif AUPRC   {k:26s} {fmt_iqr(v)}  pooled {res['motif_auprc_pooled'][k]:.2f}  "
                  f"by copies {[round(x['median'], 2) for x in res['motif_auprc_by_copies'][k].values()]}")
    for k, v in res["deletion_auc"].items():
        print(f"  deletion AUC  {k:26s} {fmt_iqr(v)}")
    print(f"  Spearman DeepLIFT vs ISM          {fmt_iqr(res['spearman_dl_vs_ism'])}")
    print(f"  Spearman shuffled vs uniform ref  {fmt_iqr(res['reference_sensitivity_spearman'])}")
    print(f"  seconds/seq {res['seconds_per_sequence']}")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["tier0", "tier1"]:
        run(t)
