import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools

import numpy as np
import torch

from regexplain.common import RESULTS, SEEDS, TIER0_MEME, TIER1_MEME, WINDOW, fmt_iqr, load_json, save_json
from regexplain.metrics import score_counterfactuals
from regexplain.model import load_model, predict
from regexplain.runner import run_tasks

MEME = {"tier0": TIER0_MEME, "tier1": TIER1_MEME}
TARGETS = {"ledidi": 3.0, "ledidi@8": 8.0}


def single_batch_diversity(net, queries, n=10, k=4):
    from ledidi import Ledidi
    from regexplain.common import L, onehot
    for p in net.parameters():
        p.requires_grad_(False)
    mask = torch.ones(L, dtype=torch.bool)
    mask[WINDOW] = False
    div = []
    for q in range(n):
        designer = Ledidi(net, shape=(4, L), input_mask=mask, verbose=False, random_state=q)
        d = designer.fit_transform(torch.from_numpy(onehot(queries[q][None])),
                                   torch.tensor([[3.0]])).argmax(1).numpy().astype(np.int8)
        d = np.unique(d[predict(net, d) >= 0.5], axis=0)
        d = d[np.argsort((d != queries[q]).sum(1))][:k]
        if len(d) >= 2:
            div.append(np.mean([(a != b).sum() for a, b in itertools.combinations(d, 2)]))
    return div


def main():
    torch.set_num_threads(1)
    out = {}
    for tier in ("tier0", "tier1"):
        net_a, net_b = load_model(f"{tier}_a"), load_model(f"{tier}_b")
        d = np.load(os.path.join(RESULTS, f"e3_cfs_{tier}.npz"))
        queries, idx = d["queries"], d["query_idx"]
        e3 = load_json(f"e3_{tier}.json")["table"]
        from regexplain.data import load_tier
        (X, y), _, _ = load_tier(tier)
        pos = X[y == 1][:, WINDOW]
        out[tier] = {}
        cols = {}
        for name in TARGETS:
            tasks = [(q, name, queries[q], WINDOW, int(idx[q])) for q in range(len(queries))]
            res = run_tasks(tasks, tier, f"{tier}_a")
            summary, records = score_counterfactuals(res, queries, net_a, net_b, MEME[tier],
                                                     k=4, seed=SEEDS["control"])
            dp = []
            for r in records:
                for c in res[r["query"]][0]:
                    if list(np.flatnonzero(c != queries[r["query"]])) == r["edited_positions"]:
                        dp.append((pos != c[WINDOW]).sum(1).min())
                        break
            summary["exact_copy_of_training_positive"] = float(np.mean(np.array(dp) == 0)) if dp else 0.0
            out[tier][name] = {"summary": summary, "records": records, "target_logit": TARGETS[name]}
            cols[name] = summary
        div1 = single_batch_diversity(net_a, queries)
        out[tier]["diversity_single_batch"] = {"median": float(np.median(div1)) if div1 else float("nan"),
                                               "n": len(div1)}
        print(f"== Ledidi vs E3, {tier} ==")
        rows = [("% valid", lambda s: f"{s['pct_valid']:.0f}"),
                ("edits, median (IQR)", lambda s: fmt_iqr(s["sparsity_edits"], 0)),
                ("diversity", lambda s: f"{s['diversity_mean_pairwise_hamming']['median']:.1f}"),
                ("motif creation", lambda s: f"{100 * s['motif_creation_rate']:.0f}%"),
                ("random-edit control", lambda s: f"{100 * s['motif_creation_rate_random_edit_control']:.0f}%"),
                ("transferability", lambda s: f"{100 * s['transferability']:.0f}%"),
                ("P(bound) of CF, median", lambda s: f"{s['p_cf_model_a']['median']:.3f}"),
                ("best-hit -log10p drop", lambda s: f"{s['best_hit_log10p_drop']['median']:.2f}"),
                ("CPU s/query", lambda s: f"{s['seconds_per_query']['median']:.1f}")]
        cols.update(e3)
        print(f"{'':22s}" + "".join(f"{m:>16s}" for m in cols))
        for name, f in rows:
            print(f"{name:22s}" + "".join(f"{f(s):>16s}" for s in cols.values()))
        print(f"  Ledidi diversity within ONE batch: {out[tier]['diversity_single_batch']['median']:.1f}")
    save_json(out, "ext_ledidi.json")


if __name__ == "__main__":
    main()
