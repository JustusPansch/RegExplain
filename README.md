# RegExplain: attributions and counterfactuals for a TF-binding CNN

My COMP 565 (Fall 2026, McGill) course project. The assignment is in
`COMP565_Fall2026_Course_Project_RegExplain.pdf`.

I train a small CNN to predict transcription-factor binding from 101 bp of DNA,
then try to explain it two ways:

- **attributions** (ISM, DeepLIFT) — which bases mattered;
- **counterfactuals** (DiCE gradient, DiCE genetic, a greedy baseline, and
  Ledidi as an extension) — what to change to flip the prediction.

The idea behind both is that DNA gives me an answer key not visable for the model.
If a counterfactual is correct because of the right reason, its edits should spell out
the TF's actual motif, and FIMO can check that against JASPAR. My main finding
is that the sparsest method is not nessacarily the best or most correct one.

## Running it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

That takes about 1.5 hours on a 10-core laptop, most of it E4. Each step only
reads what earlier steps wrote, so I can rerun any one on its own. Scripts 03
and 04 take `tier0` or `tier1` as an argument.

| Step | Script | Produces |
|---|---|---|
| Tier 0 simulation + checks | `01_simulate_tier0.py` | `data/tier0_{a,b}.npz`, `data/tier0_GATA1.meme`, `results/tier0_simulation.json` |
| E1 train + characterize | `02_e1_train.py` | `models/*.pt`, `results/e1_models.json`, `figures/e1_*.png` |
| E2 ISM vs DeepLIFT | `03_e2_attributions.py` | `results/e2_{tier0,tier1}.json`, `figures/e2_*.png` |
| E3 counterfactuals | `04_e3_counterfactuals.py` | `results/e3_*.json`, `results/e3_alignments_*.txt` |
| E4 overlap + necessity | `05_e4_overlap.py` | `results/e4_tier0.json`, `figures/e4_necessity_sufficiency.png` |
| Summary tables | `06_summary.py` | `results/SUMMARY.md`, `figures/e3_sparsity_vs_motif.png` |
| DiCE loss probe | `07_dice_loss_probe.py` | `results/dice_loss_probe.json` |
| Counterfactual provenance | `08_cf_provenance.py` | `results/e3_provenance.json` |
| Extension: Ledidi | `09_ext_ledidi.py` | `results/ext_ledidi.json` |

## Layout

```
regexplain/          the library
  common.py          constants, seeds, one-hot, dinucleotide shuffle, IO
  simulate.py        Tier 0 simulation, information content, PWM-scan ceiling
  data.py            Tier 0 / Tier 1 loaders
  model.py           the CNN, training, prediction
  attributions.py    ISM, DeepLIFT, motif AUPRC, deletion curves
  counterfactuals.py DiCE gradient / genetic, greedy, Ledidi
  runner.py          parallel + cached counterfactual queries (joblib)
  metrics.py         the Section 7.2 metrics
  motifs.py          FIMO via memelite
  plotting.py        sequence logos, filter PFMs
scripts/             one script per experiment
```

Every seed lives in `SEEDS` in `regexplain/common.py`; each DiCE query is
seeded with its own test-set index.

## Choices worth knowing about

- Counterfactuals may only edit the central 41 bp (positions 30–70), since the
  motif in a summit-centred window sits there. Each method returns k = 4.
- Global max pooling is a fixed-size `MaxPool1d`, not adaptive pooling, because
  Captum's DeepLift has no rule for the adaptive kind.
- DiCE genetic runs with `proximity_weight=0.0`; its proximity term is
  undefined without continuous features.
- FIMO is memelite at p < 1e-4, no q-values. A motif counts as "created" if the
  hit is in the counterfactual and not the original. I also report the same
  number of *random* edits in the same window as a control, so a method that
  rewrites 25 positions gets no credit for motifs it created by luck.
- The two Tier 0 models are trained on two independent simulations. Tier 1 only
  has one dataset, so its second model differs by seed alone — a weaker
  transferability test, and I say so in the report.


## Notes

- Tier 1: 40,000 sequences of 101 bp — 20,000 summit-centred windows on the top
  IDR-thresholded CTCF peaks in K562 (ENCODE `ENCFF042WXA`, GRCh38) and one
  dinucleotide shuffle of each. GC is identical between classes (0.574395), so
  the only thing separating them is motif syntax. Details in
  `tier1_CTCF_K562.json`.
- `build_tier1.py` built that file and doesn't need rerunning — but don't delete
  it, `common.py` imports its `dinuc_shuffle` so my DeepLIFT references and
  deletion curves use the same shuffle that made the negatives.
- The versions in `requirements.txt` are pinned deliberately. dice-ml's
  behaviour changes between releases.
