import numpy as np
from scipy.spatial.distance import pdist

from .common import L, WINDOW, gc_content, iqr_summary
from .model import predict
from .motifs import best_pvalue, created_hits


def valid_unique(net, cfs, threshold=0.5):
    if len(cfs) == 0:
        return cfs
    cfs = np.unique(cfs, axis=0)
    return cfs[predict(net, cfs) >= threshold]


def random_edit_control(orig, n_edits, rng, positions=WINDOW):
    s = orig.copy()
    pos = rng.choice(positions, size=min(n_edits, len(positions)), replace=False)
    for p in pos:
        s[p] = rng.choice([b for b in range(4) if b != s[p]])
    return s


def score_counterfactuals(per_query, queries, net_a, net_b, meme, k=4, seed=0):
    rng = np.random.default_rng(seed)
    records, n_valid_per_query, diversity, seconds = [], [], [], []
    origs, cfs_all, controls, qids = [], [], [], []
    for q, (cfs, secs) in sorted(per_query.items()):
        orig = queries[q]
        v = valid_unique(net_a, cfs)[:k]
        n_valid_per_query.append(len(v))
        seconds.append(secs)
        if len(v) >= 2:
            diversity.append(pdist(v, "hamming").mean() * v.shape[1])
        for c in v:
            origs.append(orig)
            cfs_all.append(c)
            controls.append(random_edit_control(orig, int((c != orig).sum()), rng))
            qids.append(q)

    if not cfs_all:
        return {"n_queries": len(per_query), "pct_valid": 0.0}, []
    origs, cfs_all, controls = np.stack(origs), np.stack(cfs_all), np.stack(controls)
    d_h = (origs != cfs_all).sum(1)
    in_window = (origs != cfs_all)[:, WINDOW].sum(1)
    p_a = predict(net_a, cfs_all)
    p_a0 = predict(net_a, origs)
    p_b = predict(net_b, cfs_all)
    created = created_hits(meme, origs, cfs_all)
    created_ctrl = created_hits(meme, origs, controls)
    bp_orig, bp_cf = best_pvalue(meme, origs), best_pvalue(meme, cfs_all)
    log_drop = np.log10(bp_orig) - np.log10(bp_cf)
    dgc = gc_content(cfs_all) - gc_content(origs)

    for i in range(len(cfs_all)):
        records.append({
            "query": int(qids[i]), "edits": int(d_h[i]),
            "edited_positions": np.flatnonzero(origs[i] != cfs_all[i]).tolist(),
            "p_orig": float(p_a0[i]), "p_cf": float(p_a[i]), "p_second_model": float(p_b[i]),
            "created_hits": [[s, st, p] for (s, st), p in created[i].items()],
            "best_p_orig": float(bp_orig[i]), "best_p_cf": float(bp_cf[i]),
            "delta_gc": float(dgc[i])})

    motif_created = np.array([len(c) > 0 for c in created])
    ctrl_created = np.array([len(c) > 0 for c in created_ctrl])
    n_queries = len(per_query)
    summary = {
        "n_queries": n_queries, "k": k, "n_valid_cfs": int(len(cfs_all)),
        "pct_valid": 100.0 * sum(n_valid_per_query) / (k * n_queries),
        "pct_queries_with_valid_cf": 100.0 * np.mean(np.array(n_valid_per_query) > 0),
        "sparsity_edits": iqr_summary(d_h),
        "sparsity_normalized_dH_over_L": iqr_summary(d_h / L),
        "fraction_of_window_rewritten": iqr_summary(in_window / len(WINDOW)),
        "proximity": iqr_summary(1 - d_h / L),
        "delta_gc": iqr_summary(dgc),
        "diversity_mean_pairwise_hamming": iqr_summary(diversity),
        "motif_creation_rate": float(motif_created.mean()),
        "motif_creation_rate_random_edit_control": float(ctrl_created.mean()),
        "pct_queries_with_created_motif": 100.0 * np.mean(
            [motif_created[np.array(qids) == q].any() for q in sorted(set(qids))]),
        "best_hit_log10p_drop": iqr_summary(log_drop),
        "transferability": float((p_b >= 0.5).mean()),
        "p_cf_model_a": iqr_summary(p_a),
        "p_cf_second_model": iqr_summary(p_b),
        "seconds_per_query": iqr_summary(seconds),
    }
    return summary, records
