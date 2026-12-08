# AlphaHelixSPURS | Adapting a pretrained ML model with α-helix biochemistry

**Kota Suzuki · Stanford · December 2026**

CS 279 Comp Bio: Struct. of Biomolecules · Instructor: Prof. Ron Dror

**If a lab can test only twenty amino acid substitutions per protein, can a model help choose a better twenty?** In Prof. Ron Dror’s computational structural biology course at Stanford, I tested whether injecting biochemical knowledge into **SPURS**, a pretrained machine learning model for protein stability, could improve its mutation rankings. I focused on proteins containing α-helices and chose five biochemical properties of those helices from the literature. I kept SPURS frozen and trained a linear model to adjust its predictions using those properties. [SPURS paper](https://doi.org/10.1038/s41467-025-67609-4) · [Biochemical sources](SOURCES.md#scientific-sources)

Across 22 test proteins, my linear model changed **3 of 440 recommendations**. According to published MegaScale measurements, one replacement was more stable than the edit it displaced and two were less stable. The overall stabilizing hit rate was 79.45% for SPURS alone and 79.22% with the correction. SPURS may already have learned some of these biochemical patterns from MegaScale, the same dataset I used to train my linear model.

For example, one feature flags substitutions that favor helix formation at a solvent-exposed site in the middle of a helix. The other four describe helix starts, buried side-chain packing, possible charge pairs and glycine at helix exits. Each substitution competes with candidates across the whole protein. [Pace and Scholtz’s experimental helix propensity scale](https://pmc.ncbi.nlm.nih.gov/articles/PMC1299714/)

[Read the portfolio report](report/alphahelix-spurs.pdf) · [Inspect the five features and fitting code](analysis/model.py) · [Browse the measured results](results/summary.csv)

![Paired differences in hit rate and stability gain for the 22 test proteins. Both confidence intervals cross zero.](figures/figure-1-paired-test-results.png)

## What changed in the top 20?

| Test outcome | SPURS | SPURS + rules | Paired difference (95% bootstrap interval) |
| --- | ---: | ---: | ---: |
| Stabilizing hit rate | 79.45% | 79.22% | −0.23 percentage points (−0.96 to +0.49) |
| Mean measured stability gain | +0.3691 kcal/mol | +0.3684 kcal/mol | −0.00077 kcal/mol (−0.00969 to +0.00763) |
| Recommendations with a measurement | 412/440 | 412/440 | |

Hit rate and mean gain weight each protein equally. Coverage pools all recommendations. Each method ranked all possible single substitutions before looking up measurements. Missing measurements were excluded from the outcome metrics, with no replacement picks.

## Experiment

1. Start from 298 parent structures in the published split. Retain the 237 with at least four consecutive residues assigned to an α-helix by eight-state DSSP. This gives 194 training, 21 validation and 22 test proteins.
2. Run the pretrained SPURS neural network on 226,404 possible single substitutions across the cohort. Reverse the sign of its raw score so higher means more stabilizing.
3. Calculate five features from the parent structure: N-capping, buried packing, a potential opposite-charge pair, glycine at helix exit, and exposed helix-interior propensity. Fit a parent-balanced ridge correction on training residuals. Keep the SPURS coefficient fixed and select the ridge penalty on validation proteins.
4. Freeze each method’s top 20 edits per test protein. Compare the measured outcomes and resample proteins in pairs 10,000 times. See the [shortlists](results/test-picks.csv), [per-protein results](results/per-parent.csv), [weights](results/weights.csv), and [confidence intervals](results/paired.csv).

**Interpretation.** The two models selected the same twenty edits for 19 of 22 proteins. Of the 194 proteins used to train the linear correction, 180 also appeared in SPURS’s supervised training set. The overlap makes the shared-data explanation plausible. A small linear correction could also leave most rankings intact. Earlier project iterations examined the test cohort, so a fresh experimental panel would provide a stronger test of transfer. [Training-only diagnostic](figures/figure-2-training-helix-propensity.png) · [14-protein sensitivity fit](results/paired.csv)

## Reproduce the results

From the repository root, the quick path uses the included reference SPURS predictions, refits the five weights, selects the penalty and regenerates the evaluation. It needs Python 3.9+ and the standard library. No network or GPU is required.

```bash
python3 run.py --offline
```

Outputs appear in `runs/offline/`. To check them against the saved benchmark and exercise the handling of missing measurements:

```bash
python3 -m unittest discover -s tests -v
```

To rebuild the features and run the published neural network on the structures:

```bash
python3 run.py
```

The full workflow downloads the pinned 2.68 GB checkpoint on first use, verifies its SHA-256, runs inference on CPU, and writes to `runs/full/`. The launcher uses a Python 3.12 environment and installs the [pinned dependencies](requirements.txt) if needed. Allow several GB of free space. The measured values, split information and structures used by the analysis are included. The model checkpoint stays outside Git.

## Credits and scope

The [SPURS authors](https://doi.org/10.1038/s41467-025-67609-4) supplied the trained neural network. [Tsuboyama et al.](https://doi.org/10.1038/s41586-023-06328-6) supplied the experimental measurements and structures. The project contribution is the five-feature correction and the fixed-budget, protein-level evaluation. [SOURCES.md](SOURCES.md) records data attribution, upstream code and license, the two import changes, and AI assistance.

Links shared under the repository’s [former name](https://github.com/KOTA-Suzuki7/Designing-antibodies-with-that-better-bind-to-tau-proteins) redirect here. The completed study concerns protein folding stability. Antibody–tau binding affinity was outside the scope of this benchmark.

The [figure script](scripts/plot_results.py) uses the reference CSVs in `results/`; run it with Python, NumPy and Matplotlib to redraw the two figures in `figures/`.
