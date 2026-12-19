import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from regexplain.common import BACKGROUND, GATA1_PFM, SEEDS, TIER0_MEME, save_json
from regexplain.data import tier0_path
from regexplain.simulate import (ceiling_auroc, information_content, simulate,
                                 split_indices, write_meme)

N = 10_000


def main():
    ic = information_content(GATA1_PFM)
    ic_uniform = information_content(GATA1_PFM, np.full(4, 0.25))
    print(f"GATA1 information content: {ic:.2f} bits vs the 0.3/0.2/0.2/0.3 background "
          f"({ic_uniform:.2f} bits vs uniform)")
    assert ic >= 8.0, "motif must carry at least 8 bits"

    out = {"information_content_bits": ic, "information_content_uniform_bits": ic_uniform,
           "n_per_simulation": N, "seeds": {}, "ceiling_auroc": {}}
    for which in ("a", "b"):
        seed = SEEDS[f"tier0_data_{which}"]
        seqs, y, mask, starts = simulate(N, seed)
        split = split_indices(N, seed)
        np.savez_compressed(tier0_path(which), seqs=seqs, y=y, mask=mask,
                            starts=starts, split=split)
        ceil = ceiling_auroc(seqs, y)
        ceil_test = ceiling_auroc(seqs[split == "test"], y[split == "test"])
        n_inst = (starts >= 0).sum(1)[y == 1]
        print(f"simulation {which} (seed {seed}): n={N}, positives={int(y.sum())}, "
              f"instances per positive {np.bincount(n_inst)[1:].tolist()}, "
              f"PWM-scan ceiling AUROC {ceil:.3f} (test split {ceil_test:.3f})")
        assert ceil >= 0.9, "ceiling below 0.9: fix the matrix, not the model"
        out["seeds"][which] = seed
        out["ceiling_auroc"][which] = {"all": ceil, "test": ceil_test}
        out[f"split_sizes_{which}"] = {s: int((split == s).sum()) for s in ("train", "val", "test")}
        out[f"mask_fraction_{which}"] = float(mask[y == 1].mean())

    write_meme(GATA1_PFM, "GATA1", TIER0_MEME)
    out["background"] = BACKGROUND.tolist()
    save_json(out, "tier0_simulation.json")


if __name__ == "__main__":
    main()
