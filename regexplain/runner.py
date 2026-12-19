import os

import numpy as np
from joblib import Memory, Parallel, delayed

from .common import RESULTS

CACHE = os.path.join(RESULTS, "cache")
memory = Memory(CACHE, verbose=0)
_W = {}


def _worker(tier, model_name, n_dice_train, dice_seed):
    key = (tier, model_name, n_dice_train, dice_seed)
    if _W.get("key") != key:
        import torch
        torch.set_num_threads(1)
        from .counterfactuals import DiceExplainers
        from .data import load_tier
        from .model import load_model
        net = load_model(model_name)
        (Xtr, ytr), _, _ = load_tier(tier)
        sub = np.random.default_rng(dice_seed).choice(len(ytr), n_dice_train, replace=False)
        _W.update(key=key, net=net, E=DiceExplainers(net, Xtr[sub], ytr[sub]))
    return _W["net"], _W["E"]


@memory.cache
def _run(method, seq, positions, seed, tier, model_name, n_dice_train, dice_seed):
    import contextlib
    import io
    from . import counterfactuals as cfm
    net, explainers = _worker(tier, model_name, n_dice_train, dice_seed)
    before = cfm.RANDOM_INIT_CAPPED["count"]
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        cfs, secs = cfm.run_method(method, net, explainers, seq, positions=positions, seed=seed)
    return cfs, secs, cfm.RANDOM_INIT_CAPPED["count"] - before


def run_tasks(tasks, tier, model_name, n_dice_train=2000, seed=0, workers=None):
    args = {k: (m, s, np.asarray(p), sd, tier, model_name, n_dice_train, seed)
            for k, m, s, p, sd in tasks}
    todo = [a for a in args.values() if not _run.check_call_in_cache(*a)]
    print(f"    {len(args) - len(todo)}/{len(args)} tasks loaded from cache", flush=True)
    if todo:
        todo.sort(key=lambda a: a[0] != "dice_gradient")
        Parallel(n_jobs=workers or os.cpu_count(), verbose=10)(delayed(_run)(*a) for a in todo)
    out, capped = {}, 0
    for key, a in args.items():
        cfs, secs, c = _run(*a)
        out[key] = (cfs, secs)
        capped += c
    print(f"    genetic random inits that hit the cap: {capped}", flush=True)
    return out
