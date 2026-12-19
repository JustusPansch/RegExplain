import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import regexplain.counterfactuals as cfm
from regexplain.common import L, WINDOW, save_json
from regexplain.data import load_tier0
from regexplain.model import load_model, predict

N_ITER = 300


def probe(cols):
    import dice_ml
    from dice_ml.explainer_interfaces.dice_pytorch import DicePyTorch
    from dice_ml.utils.helpers import DataTransfomer

    cfm.COLS = cols
    tr, _, te, _ = load_tier0("a")
    net = load_model("tier0_a")
    rng = np.random.default_rng(0)
    sub = rng.choice(len(tr[1]), 2000, replace=False)
    df = cfm.seqs_to_df(tr[0][sub])
    df[cfm.OUTCOME] = tr[1][sub].astype(int)
    d = dice_ml.Data(dataframe=df, continuous_features=[], outcome_name=cfm.OUTCOME)
    t = DataTransfomer("ohe-min-max")
    t.feed_data_params(d)
    t.initialize_transform_func()
    enc = [c for c in t.transform(df.iloc[[0]]).columns if c != cfm.OUTCOME]

    log = []
    orig = DicePyTorch.compute_loss

    def instrumented(self):
        out = orig(self)
        log.append((float(self.loss), float(self.yloss), float(self.regularization_loss)))
        return out
    DicePyTorch.compute_loss = instrumented
    try:
        m = dice_ml.Model(model=cfm.FlatWrapper(net, enc), backend="PYT", func="ohe-min-max")
        exp = dice_ml.Dice(d, m, method="gradient")
        p = predict(net, te[0])
        q = te[0][np.flatnonzero((te[1] == 0) & (p < 0.5))[0]]
        torch.manual_seed(0)
        try:
            exp.generate_counterfactuals(cfm.seqs_to_df(q[None]), total_CFs=4, desired_class=1,
                                         features_to_vary=[cols[i] for i in WINDOW],
                                         min_iter=N_ITER, max_iter=N_ITER, verbose=False)
            status = "returned"
        except Exception as e:
            status = f"{type(e).__name__}: {str(e)[:150]}"
    except Exception as e:
        status = f"setup failed: {type(e).__name__}: {str(e)[:150]}"
    finally:
        DicePyTorch.compute_loss = orig
    log = np.array(log) if log else np.zeros((0, 3))
    groups = {}
    for c in enc:
        groups.setdefault(c.rsplit("_", 1)[0], 0)
        groups[c.rsplit("_", 1)[0]] += 1
    return {"n_encoded_columns": len(enc), "status": status,
            "first_iter": log[0].tolist() if len(log) else None,
            "last_iter": log[-1].tolist() if len(log) else None,
            "loss_changed": bool(len(log) > 1 and np.ptp(log[:, 0]) > 1e-6),
            "iterations_logged": int(len(log))}


def main():
    res = {"padded": probe([f"p{i:03d}" for i in range(L)]),
           "unpadded": probe([f"p{i}" for i in range(L)])}
    for k, v in res.items():
        print(k, v)
    save_json(res, "dice_loss_probe.json")


if __name__ == "__main__":
    main()
