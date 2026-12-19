import os

import numpy as np

from tier1_loader import load_tier1

from .common import DATA, TIER1_NPZ


def tier0_path(which):
    return os.path.join(DATA, f"tier0_{which}.npz")


def load_tier0(which="a"):
    d = np.load(tier0_path(which))
    out = []
    for s in ("train", "val", "test"):
        m = d["split"] == s
        out.append((d["seqs"][m], d["y"][m]))
    m = d["split"] == "test"
    extras = {"test_mask": d["mask"][m], "test_starts": d["starts"][m]}
    return out[0], out[1], out[2], extras


def load_tier(tier):
    if tier == "tier0":
        return load_tier0("a")[:3]
    return load_tier1(TIER1_NPZ)
