# AlphaHelixSPURS | Adapting a protein stability predictor with α-helix biochemistry

**Kota Suzuki · Stanford · December 2026**

CS 279 Comp Bio: Struct. of Biomolecules · Instructor: Prof. Ron Dror

I adapted **SPURS**, a pretrained machine learning model for protein stability, to rank single-amino-acid substitutions in proteins that contain α-helices. I translated [published findings on helix biochemistry](SOURCES.md#scientific-sources) into five structural features and trained a ridge regression model to correct SPURS’s predictions. I kept the original neural network frozen and learned how much weight to give each feature from experimental stability measurements on 194 training proteins.

For example, one feature uses [Pace and Scholtz’s experimental helix propensity scale](https://pmc.ncbi.nlm.nih.gov/articles/PMC1299714/) to flag substitutions that favor helix formation at a solvent-exposed site in the middle of a helix. The other four features describe helix starts, buried side-chain packing, possible charge pairs and glycine at helix exits. The model still ranks substitutions across the whole protein, so an edit at a helix can compete with an edit elsewhere.

**Did the adaptation change which mutations I would send to the lab?** With a budget of 20 picks per protein, the correction changed **3 of 440 recommendations** across 22 test proteins. Against published MegaScale measurements, it showed **no measurable improvement** in the fraction of picks that stabilized the protein.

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
2. Run frozen SPURS for 226,404 possible single substitutions across the cohort. Reverse the sign of its raw score so higher means more stabilizing.
3. Calculate five features from the parent structure: N-capping, buried packing, a potential opposite-charge pair, glycine at helix exit, and exposed helix-interior propensity. Fit a parent-balanced ridge correction on training residuals. Keep the SPURS coefficient fixed and select the ridge penalty on validation proteins.
4. Freeze each method’s top 20 edits per test protein. Compare the measured outcomes and resample proteins in pairs 10,000 times. See the [shortlists](results/test-picks.csv), [per-protein results](results/per-parent.csv), [weights](results/weights.csv), and [confidence intervals](results/paired.csv).

**Interpretation.** Nineteen of 22 proteins had identical shortlist membership. These data do not establish that SPURS learned all five biochemical rules. The correction may also have been too small or too simple to change the ranking. The experiment used an existing assay dataset, and earlier project iterations examined the test cohort. Of 194 correction-training proteins, 180 were retained in the SPURS supervised training roster. See the [training-only diagnostic](figures/figure-2-training-helix-propensity.png) and [14-protein sensitivity fit](results/paired.csv). A fresh experimental panel would be a stronger test of transfer.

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
