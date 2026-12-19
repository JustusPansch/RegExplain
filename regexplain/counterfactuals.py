import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .common import ALPHABET, L, WINDOW
from .model import predict

COLS = [f"p{i:03d}" for i in range(L)]
OUTCOME = "bound"

MAX_INIT_TRIES = 2000
RANDOM_INIT_CAPPED = {"count": 0}


def _bounded_random_init(self, num_inits, features_to_vary, query_instance, desired_class, desired_range):
    remaining_cfs = np.zeros((num_inits, self.data_interface.number_of_features))
    kx, tries = 0, 0
    precisions = self.data_interface.get_decimal_precisions()
    while kx < num_inits:
        one_init = np.zeros(self.data_interface.number_of_features)
        for jx, feature in enumerate(self.data_interface.feature_names):
            if feature in features_to_vary:
                if feature in self.data_interface.continuous_feature_names:
                    one_init[jx] = np.round(np.random.uniform(
                        self.feature_range[feature][0], self.feature_range[feature][1]), precisions[jx])
                else:
                    one_init[jx] = np.random.choice(self.feature_range[feature])
            else:
                one_init[jx] = query_instance[jx]
        tries += 1
        if self.is_cf_valid(self.predict_fn_scores(one_init)) or tries >= MAX_INIT_TRIES:
            if tries >= MAX_INIT_TRIES:
                RANDOM_INIT_CAPPED["count"] += 1
            remaining_cfs[kx] = one_init
            kx += 1
            tries = 0
    return remaining_cfs


def _patch_dice():
    from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic
    DiceGenetic.do_random_init = _bounded_random_init


def seqs_to_df(seqs):
    return pd.DataFrame([[ALPHABET[b] for b in s] for s in seqs], columns=COLS)


def df_to_seqs(df):
    return np.array([[ALPHABET.index(c) for c in row] for row in df[COLS].values], dtype=np.int8)


def position_names(positions):
    return [COLS[i] for i in positions]


class FlatWrapper(nn.Module):
    def __init__(self, cnn, enc):
        super().__init__()
        self.cnn = cnn
        idx = {}
        for j, c in enumerate(enc):
            pos, base = c.rsplit("_", 1)
            idx[(int(pos[1:]), ALPHABET.index(base))] = j
        perm = np.array([[idx[(p, b)] for p in range(L)] for b in range(4)])
        self.register_buffer("perm", torch.tensor(perm.ravel()))

    def forward(self, x):
        x = x.float()
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        z = x[:, self.perm].reshape(-1, 4, L)
        out = torch.sigmoid(self.cnn(z)).reshape(-1, 1)
        return out[0] if squeeze else out


class SklearnWrapper:
    def __init__(self, cnn):
        self.cnn = cnn

    def predict_proba(self, df):
        p = predict(self.cnn, df_to_seqs(df))
        return np.stack([1 - p, p], axis=1)

    def predict(self, df):
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)


class DiceExplainers:
    def __init__(self, cnn, train_seqs, train_y):
        import dice_ml
        from dice_ml.utils.helpers import DataTransfomer
        _patch_dice()

        df = seqs_to_df(train_seqs)
        df[OUTCOME] = train_y.astype(int)
        self.d = dice_ml.Data(dataframe=df, continuous_features=[], outcome_name=OUTCOME)
        t = DataTransfomer("ohe-min-max")
        t.feed_data_params(self.d)
        t.initialize_transform_func()
        self.enc = [c for c in t.transform(df.iloc[[0]]).columns if c != OUTCOME]
        assert len(self.enc) == 4 * L, f"expected {4 * L} one-hot columns, got {len(self.enc)}"
        m_pt = dice_ml.Model(model=FlatWrapper(cnn, self.enc), backend="PYT", func="ohe-min-max")
        m_sk = dice_ml.Model(model=SklearnWrapper(cnn), backend="sklearn")
        self.gradient = dice_ml.Dice(self.d, m_pt, method="gradient")
        self.genetic = dice_ml.Dice(self.d, m_sk, method="genetic")


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dice_gradient(explainers, seq, k=4, positions=WINDOW, seed=0, **kw):
    _seed_all(seed)
    cfs = explainers.gradient.generate_counterfactuals(
        seqs_to_df(seq[None]), total_CFs=k, desired_class=1,
        features_to_vary=position_names(positions), verbose=False, **kw)
    return _collect(cfs)


def dice_genetic(explainers, seq, k=4, positions=WINDOW, seed=0, **kw):
    _seed_all(seed)
    cfs = explainers.genetic.generate_counterfactuals(
        seqs_to_df(seq[None]), total_CFs=k, desired_class=1,
        features_to_vary=position_names(positions), proximity_weight=0.0,
        verbose=False, **kw)
    return _collect(cfs)


def _collect(cfs):
    out = cfs.cf_examples_list[0].final_cfs_df
    if out is None or len(out) == 0:
        return np.zeros((0, L), dtype=np.int8)
    return df_to_seqs(out)


def greedy(net, seq, k=4, positions=WINDOW, threshold=0.5, max_edits=None):
    positions = np.asarray(positions)
    max_edits = max_edits or len(positions)

    def all_single_mutants(s):
        muts, moves = [], []
        for p in positions:
            for b in range(4):
                if b != s[p]:
                    m = s.copy()
                    m[p] = b
                    muts.append(m)
                    moves.append((p, b))
        return np.stack(muts), moves

    muts, moves = all_single_mutants(seq)
    out = []
    for j in np.argsort(-predict(net, muts)):
        if len(out) == k:
            break
        cur = muts[j]
        p_cur = predict(net, cur[None])[0]
        n_edits = 1
        while p_cur < threshold and n_edits < max_edits:
            m, _ = all_single_mutants(cur)
            pm = predict(net, m)
            i = int(np.argmax(pm))
            cur, p_cur = m[i], pm[i]
            n_edits += 1
        if p_cur >= threshold and not any((cur == o).all() for o in out):
            out.append(cur)
    return np.stack(out) if out else np.zeros((0, L), dtype=np.int8)


def ledidi(net, seq, k=4, positions=WINDOW, seed=0, target_logit=3.0, l=0.1,
           batch_size=16, max_iter=1000):
    from ledidi import Ledidi
    from .common import onehot
    for p in net.parameters():
        p.requires_grad_(False)
    x = torch.from_numpy(onehot(seq[None]))
    mask = torch.ones(L, dtype=torch.bool)
    mask[np.asarray(positions)] = False
    out = []
    for j in range(k):
        designer = Ledidi(net, shape=(4, L), l=l, input_mask=mask, batch_size=batch_size,
                          max_iter=max_iter, verbose=False, random_state=seed * 100 + j)
        designs = designer.fit_transform(x, torch.tensor([[target_logit]])).argmax(1).numpy()
        designs = designs.astype(np.int8)
        p = predict(net, designs)
        ok = np.flatnonzero(p >= 0.5)
        if len(ok) == 0:
            continue
        edits = (designs[ok] != seq).sum(1)
        best = ok[np.lexsort((-p[ok], edits))[0]]
        if not any((designs[best] == o).all() for o in out):
            out.append(designs[best])
    return np.stack(out) if out else np.zeros((0, L), dtype=np.int8)


def run_method(method, net, explainers, seq, k=4, positions=WINDOW, seed=0):
    t0 = time.process_time()
    if len(positions) == 0:
        return np.zeros((0, L), dtype=np.int8), 0.0
    try:
        if method == "dice_gradient":
            cfs = dice_gradient(explainers, seq, k, positions, seed)
        elif method == "dice_genetic":
            cfs = dice_genetic(explainers, seq, k, positions, seed)
        elif method == "greedy":
            cfs = greedy(net, seq, k, positions)
        elif method.startswith("ledidi"):
            target = float(method.split("@")[1]) if "@" in method else 3.0
            cfs = ledidi(net, seq, k, positions, seed, target_logit=target)
        else:
            raise ValueError(method)
    except Exception as e:
        print(f"  [{method}] no counterfactuals: {type(e).__name__}: {str(e)[:120]}")
        cfs = np.zeros((0, L), dtype=np.int8)
    return cfs, time.process_time() - t0
