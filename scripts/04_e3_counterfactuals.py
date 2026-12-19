import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from regexplain.common import (L, RESULTS, SEEDS, TIER0_MEME, TIER1_MEME, WINDOW, fmt_iqr,
                               load_json, save_json, to_str)
from regexplain.data import load_tier
from regexplain.metrics import score_counterfactuals
from regexplain.model import load_model, predict
from regexplain.runner import run_tasks

N_QUERIES = 50
K = 4
METHODS = ["dice_gradient", "dice_genetic", "greedy"]
MEME = {"tier0": TIER0_MEME, "tier1": TIER1_MEME}
MOTIF_W = {"tier0": 7, "tier1": 15}


def select_queries(tier, net):
    _, _, (X, y) = load_tier(tier)
    p = predict(net, X)
    cand = np.flatnonzero((y == 0) & (p < 0.5))
    rng = np.random.default_rng(SEEDS["e3_select"])
    idx = np.sort(rng.choice(cand, N_QUERIES, replace=False))
    return idx, X[idx]


def alignment(orig, cf, created, motif_w, lo=28, hi=75):
    edits = "".join("^" if orig[i] != cf[i] else " " for i in range(lo, hi))
    hit_lines = []
    for (s, _), _p in sorted(created.items()):
        hit = [" "] * (hi - lo)
        for i in range(s, s + motif_w):
            if lo <= i < hi:
                hit[i - lo] = "-"
        if lo <= s < hi:
            hit[s - lo] = "["
        if lo <= s + motif_w - 1 < hi:
            hit[s + motif_w - 1 - lo] = "]"
        hit_lines.append(f"FIMO hit {''.join(hit)}".rstrip())
    ruler = "".join(str(i)[-2:].ljust(10) if i % 10 == 0 else "" for i in range(lo, hi))
    pad = " " * ((10 - lo % 10) % 10)
    return "\n".join([
        f"pos      {pad}{ruler}".rstrip(),
        f"original {to_str(orig[lo:hi])}",
        f"counterf {to_str(cf[lo:hi])}",
        f"edits    {edits}".rstrip()] + (hit_lines or ["FIMO hit"]))


def write_alignments(tier, n_show=3):
    e3 = load_json(f"e3_{tier}.json")
    d = np.load(os.path.join(RESULTS, f"e3_cfs_{tier}.npz"))
    queries, idx = d["queries"], d["query_idx"]
    w = MOTIF_W[tier]
    lines = []
    for q in range(n_show):
        lines.append(f"===== query #{q} (test index {idx[q]}) =====")
        for m in METHODS:
            for r in [r for r in e3["records"][m] if r["query"] == q]:
                cf = next(c for c in d[f"{m}__{q}"]
                          if list(np.flatnonzero(c != queries[q])) == r["edited_positions"])
                created = {(s, st): p for s, st, p in r["created_hits"]}
                lines.append(f"{m:14s} edits={r['edits']:2d}  P(bound): {r['p_orig']:.3f} -> "
                             f"{r['p_cf']:.3f}   second model: {r['p_second_model']:.3f}")
                lines.append(alignment(queries[q], cf, created, w))
                for (s, st), p in sorted(created.items()):
                    lines.append(f"         created {to_str(cf[s:s + w])} ({st}) at {s}-{s + w - 1}, "
                                 f"p = {p:.1e}")
                lines.append("")
    with open(os.path.join(RESULTS, f"e3_alignments_{tier}.txt"), "w") as f:
        f.write("\n".join(lines))


def main(tier):
    net_a, net_b = load_model(f"{tier}_a"), load_model(f"{tier}_b")
    idx, queries = select_queries(tier, net_a)
    print(f"[{tier}] {N_QUERIES} queries, P(bound) median {np.median(predict(net_a, queries)):.3f}")
    tasks = [((m, q), m, queries[q], WINDOW, int(idx[q])) for m in METHODS for q in range(N_QUERIES)]
    out = run_tasks(tasks, tier, f"{tier}_a")

    table, all_records = {}, {}
    cf_store = {}
    for m in METHODS:
        per_query = {q: out[(m, q)] for q in range(N_QUERIES)}
        summary, records = score_counterfactuals(per_query, queries, net_a, net_b, MEME[tier],
                                                 k=K, seed=SEEDS["control"])
        table[m], all_records[m] = summary, records
        cf_store[m] = {str(q): per_query[q][0] for q in range(N_QUERIES)}

    np.savez_compressed(os.path.join(RESULTS, f"e3_cfs_{tier}.npz"), query_idx=idx,
                        queries=queries,
                        **{f"{m}__{q}": v for m in METHODS for q, v in cf_store[m].items()})
    save_json({"table": table, "records": all_records, "query_test_indices": idx,
               "window": [int(WINDOW[0]), int(WINDOW[-1])]}, f"e3_{tier}.json")
    write_alignments(tier)
    print_table(tier, table)


def print_table(tier, table):
    rows = [
        ("% valid CFs", lambda s: f"{s['pct_valid']:.0f}"),
        ("sparsity, median edits (IQR)", lambda s: fmt_iqr(s["sparsity_edits"], 0)),
        ("fraction of 41 bp window rewritten", lambda s: f"{100 * s['fraction_of_window_rewritten']['median']:.0f}%"),
        ("proximity 1 - dH/L", lambda s: f"{s['proximity']['median']:.3f}"),
        ("delta GC, median", lambda s: f"{s['delta_gc']['median']:+.3f}"),
        ("diversity, mean pairwise Hamming", lambda s: f"{s['diversity_mean_pairwise_hamming']['median']:.1f}"),
        ("motif creation rate", lambda s: f"{100 * s['motif_creation_rate']:.0f}%"),
        ("  random-edit control", lambda s: f"{100 * s['motif_creation_rate_random_edit_control']:.0f}%"),
        ("best-hit -log10 p drop, median", lambda s: f"{s['best_hit_log10p_drop']['median']:.2f}"),
        ("transferability", lambda s: f"{100 * s['transferability']:.0f}%"),
        ("seconds per query", lambda s: f"{s['seconds_per_query']['median']:.2f}"),
    ]
    print(f"== E3 {tier} ==")
    print(f"{'metric':38s}" + "".join(f"{m:>18s}" for m in table))
    for name, f in rows:
        print(f"{name:38s}" + "".join(f"{f(s):>18s}" for s in table.values()))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--alignments-only":
        for t in args[1:] or ["tier0", "tier1"]:
            write_alignments(t)
    else:
        for t in args or ["tier0", "tier1"]:
            main(t)
