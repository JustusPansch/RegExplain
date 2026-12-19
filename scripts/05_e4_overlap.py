import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import torch

from regexplain.attributions import deeplift, ism
from regexplain.common import FIGURES, RESULTS, SEEDS, WINDOW, iqr_summary, load_json, save_json
from regexplain.metrics import valid_unique
from regexplain.model import load_model
from regexplain.runner import run_tasks

TIER = "tier0"
METHODS = ["dice_gradient", "dice_genetic", "greedy"]
KS = [5, 10]
N_CONTROL = 200
N_NS = 30


def top_window_positions(score, k):
    w = np.abs(score[WINDOW])
    return WINDOW[np.argsort(-w)[:k]]


def precision_at_k(edited, top):
    edited = set(edited)
    return len(edited & set(top)) / min(len(top), len(edited))


def main():
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    net = load_model(f"{TIER}_a")
    e3 = load_json(f"e3_{TIER}.json")
    d = np.load(os.path.join(RESULTS, f"e3_cfs_{TIER}.npz"))
    queries, qidx = d["queries"], d["query_idx"]
    n_q = len(queries)

    _, s_ism = ism(net, queries)
    _, s_dl = deeplift(net, queries, "shuffle", seed=SEEDS["shuffle"])
    attrs = {"ISM": s_ism, "DeepLIFT": s_dl}

    rng = np.random.default_rng(SEEDS["control"])
    overlap = {}
    for m in METHODS:
        overlap[m] = {}
        recs = e3["records"][m]
        for k in KS:
            for a, s in attrs.items():
                prec = [precision_at_k(r["edited_positions"], top_window_positions(s[r["query"]], k))
                        for r in recs]
                overlap[m][f"{a}@{k}"] = {"mean": float(np.mean(prec)), **iqr_summary(prec)}
            ctrl = [np.mean([precision_at_k(r["edited_positions"], rng.choice(WINDOW, k, replace=False))
                             for _ in range(N_CONTROL)]) for r in recs]
            overlap[m][f"random@{k}"] = {"mean": float(np.mean(ctrl)), **iqr_summary(ctrl)}

    had_cf = {m: {q for q in range(N_NS) if len(valid_unique(net, d[f"{m}__{q}"])) > 0}
              for m in METHODS}
    tasks = []
    for a, s in attrs.items():
        for k in KS:
            for q in range(N_NS):
                top = top_window_positions(s[q], k)
                rest = np.array([p for p in WINDOW if p not in set(top)])
                for m in METHODS:
                    tasks.append(((a, k, "nec", m, q), m, queries[q], np.sort(top), int(qidx[q])))
                    tasks.append(((a, k, "suf", m, q), m, queries[q], rest, int(qidx[q])))
    print(f"[E4] {len(tasks)} restricted counterfactual searches")
    out = run_tasks(tasks, TIER, f"{TIER}_a")

    ns = {}
    for a in attrs:
        for k in KS:
            for m in METHODS:
                valid = {kind: [len(valid_unique(net, out[(a, k, kind, m, q)][0])) for q in range(N_NS)]
                         for kind in ("nec", "suf")}
                base = sorted(had_cf[m])
                ns[f"{m}|{a}|top{k}"] = {
                    "necessity": float(np.mean([v > 0 for v in valid["nec"]])),
                    "sufficiency": float(np.mean([valid["suf"][q] == 0 for q in base])) if base else float("nan"),
                    "mean_valid_cfs_only_S": float(np.mean(valid["nec"])),
                    "mean_valid_cfs_S_frozen": float(np.mean(valid["suf"])),
                    "n_queries": N_NS, "n_queries_with_unrestricted_cf": len(base)}

    save_json({"overlap": overlap, "necessity_sufficiency": ns, "ks": KS}, f"e4_{TIER}.json")

    print("== E4 overlap: mean precision@k (random control) ==")
    for m in METHODS:
        print(f"  {m:14s} " + "  ".join(
            f"{a}@{k} {overlap[m][f'{a}@{k}']['mean']:.2f} ({overlap[m][f'random@{k}']['mean']:.2f})"
            for k in KS for a in attrs))
    print("== E4 necessity / sufficiency ==")
    for key, v in ns.items():
        print(f"  {key:28s} necessity {100 * v['necessity']:5.1f}%   sufficiency {100 * v['sufficiency']:5.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    groups = [f"{a}\ntop{k}" for a in attrs for k in KS]
    x = np.arange(len(groups))
    width = 0.27
    for ax, metric in zip(axes, ["necessity", "sufficiency"]):
        for i, m in enumerate(METHODS):
            vals = [100 * ns[f"{m}|{a}|top{k}"][metric] for a in attrs for k in KS]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=m)
            ax.bar_label(bars, fmt="%.0f", fontsize=6, padding=1)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=7)
        ax.set_title(metric)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("% of queries")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, ncol=3, loc="lower center")
    fig.suptitle("E4: necessity (only S may change) and sufficiency (S frozen)", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIGURES, "e4_necessity_sufficiency.png"))


if __name__ == "__main__":
    main()
