# Learning under Label Noise: Exact ERM over Finite Rule Classes

CSE 5103 (WashU) final project. This is a theory-guided empirical study of how the following affect learning:

- representation (realizability),
- finite samples, and
- random classification noise.

The study uses exact empirical risk minimization over two explicitly defined, nested Boolean rule classes. The full design is in [`CSE5103_Project_Handoff_for_Claude_Codex.md`](CSE5103_Project_Handoff_for_Claude_Codex.md), and measured results are in [`findings.md`](findings.md).

> Status: complete. All experiments below have been run. The final report is [`report/report.pdf`](report/report.pdf) and the presentation slides are [`Presentation_Learning_under_Label_Noise.pdf`](Presentation_Learning_under_Label_Noise.pdf).

## Setup

Use a fresh environment. The author's base Anaconda (numpy 2.x with matplotlib 3.7.1) is incompatible: plotting crashed because of it.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Development used Python 3.11.5, numpy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, scipy 1.17.1 and pytest 9.2.0.

## Reproduce

```powershell
.\.venv\Scripts\python -m pytest -q                                   # 96 correctness tests
.\.venv\Scripts\python -m src.experiments --smoke-test               # tiny grid -> results/smoke/
.\.venv\Scripts\python -m src.experiments --seed 2026 --repeats 20   # full grid -> results/
.\.venv\Scripts\python -m src.analysis                               # tables + figures
.\.venv\Scripts\python -m src.extensions --seed 2026 --repeats 20    # optional extensions -> results/extensions/
.\.venv\Scripts\python -m src.ext_h3 --seed 2026 --repeats 20        # extension E4 (H3) -> results/extensions/h3/
.\.venv\Scripts\python -m src.ext_ccn --seed 2026 --repeats 20       # extension E5 (class-conditional noise) -> results/extensions/ccn/
.\.venv\Scripts\python -m src.ext_cart --seed 2026 --repeats 20      # extension E6 (CART vs exact depth-2 trees) -> results/extensions/cart/
```

**Optional extensions** (`src/extensions.py`, not pre-registered):

- **E1:** original Car labels binarized as `class != unacc`.
- **E2:** the documented MONK-3 concept, verified against `monks-3.test`.

Both run on the same grid with RCN, using seed keys offset by 100 so they never share random streams with the main study.

- **E3:** one deterministic exact-ERM run on the official `monks-3.train`. That file contains 122 points, 6 of which are labeled inconsistently with the concept. The run is compared with the same inputs relabeled by the true concept.

- **E4** (`src/ext_h3.py`, added 2026-12-12): a larger class H3 = H2 + 3-atom conjunctions (|H3| = 577 MONK, 1,053 Car) on the six main tasks, using the main study's seeds so that H3 sees exactly the same samples and noisy labels as H1/H2 (checked per trial). Outputs: `results/extensions/h3/`, `figures/extensions/ext_h3_excess.png`.
- **E5** (`src/ext_ccn.py`, added 2026-12-12): class-conditional noise (y=1 flipped with ρ+, y=0 with ρ−; five settings with mean rate 0.2) on the six main tasks, H1/H2, full grid. Random streams use task-key offset 200. Also writes the exact noisy-population minimizers and their bias (`population_minimizers.csv`).
- **E6** (`src/ext_cart.py`, added 2026-12-12): exact ERM over depth-≤2 decision trees vs. scikit-learn CART (depth 2 and unlimited) on the main study's exact samples and noisy labels. Requires scikit-learn.

Outputs go to `results/extensions/` and `figures/extensions/ext_excess.png`. Adding the extensions did not change the main `results/trials.csv`; this was verified by file hash.

Re-running with the same seed produces a byte-identical `results/trials.csv`. This was checked by running the grid twice and comparing file hashes.

## Data provenance

Both datasets were downloaded on 2026-12-11 from the UCI Machine Learning Repository as the official zip archives, and are stored under `data/raw/`.

| Domain | Source | File used | Archive URL |
|---|---|---|---|
| MONK | https://archive.ics.uci.edu/dataset/70/monk+s+problems (DOI 10.24432/C5R30R) | `data/raw/monk/monks-1.test` | `https://archive.ics.uci.edu/static/public/70/monk+s+problems.zip` |
| Car | https://archive.ics.uci.edu/dataset/19/car+evaluation (DOI 10.24432/C5JP48) | `data/raw/car/car.data` | `https://archive.ics.uci.edu/static/public/19/car+evaluation.zip` |

**Transformations.** The loader checks that the file contains exactly the Cartesian product of the documented attribute values:

- MONK: 432 points.
- Car: 1,728 points.

It then reorders the points into canonical Cartesian order. Instance IDs are dropped. All values stay categorical strings: Car's `doors = 5more` and similar values are not converted to numbers.

Original UCI class labels are kept only as metadata and are never used as features or targets. The one exception is a test confirming that the MONK-1 concept reproduces the official labels. If a file is missing or does not match the documented schema, loading raises `DatasetError`; no data is ever fabricated.

## Design summary

- **Distribution.** Uniform over the full domain. Training points are drawn i.i.d. with replacement. Population risk is computed **exactly** by enumerating the domain, not estimated on a held-out set.
- **Target concepts.** Six concepts, defined in `src/concepts.py`: for each domain, one simple concept (realizable in H1 and H2), one conjunction (realizable in H2 only), and one disjunction (realizable in neither). M-complex is the original MONK-1 concept.
- **Hypothesis classes.** Defined in `src/hypotheses.py`.
  - H1: constants, plus rules of the form `a_j = v`.
  - H2: H1, plus `(a_j = v) AND (a_k = w)` for j ≠ k.
  - Only positive equality atoms are used. Class sizes are MONK 19 / 138 and Car 23 / 206, with no semantic duplicates.
- **Learner.** Exhaustive exact ERM over the 0-1 loss on the noisy labels (`src/exact_erm.py`). Ties go to the rule with fewer conditions, then to the lexicographically smaller canonical rule string. The result is a guaranteed *empirical* optimum within H. There is no guarantee about true risk.
- **Noise.** Symmetric random classification noise: `y_tilde = y XOR Z`, with `Z ~ Bernoulli(p)` drawn independently for every sampled occurrence. The grid is p ∈ {0, .05, .1, .2, .3}.
- **Grid.** m ∈ {50, 100, 200, 400} × p × 6 tasks × 20 replicates × {H1, H2}, giving 4,800 ERM runs.
  - For each (task, m, replicate), the inputs are sampled once.
  - Noise is drawn independently for each p.
  - H1 and H2 always see identical data.
- **Seeds.** `numpy.random.SeedSequence(entropy=2026, spawn_key=(task_index, m, replicate, stream))`. Stream 0 is the input sample, and stream 1 + p_index is the noise.

## Outputs

| File | Content |
|---|---|
| `results/best_in_class.csv` | Exact R\*_H per task and class (as a decimal and a fraction), plus all minimizing rules |
| `results/trials.csv` | One row per (task, H, m, p, replicate): noisy and clean training risk, clean and noisy population risk, R\*_H, excess risk, learned rule, complexity, tie count, realized flip rate |
| `results/aggregates.csv` | Mean, SD and 95% t-interval across replicates; fraction of trials with zero excess; tie fraction; finite-class bound |
| `results/paired_differences.csv` | H2 − H1 on identical trials |
| `results/bounds.csv` | `sqrt(2 ln(2|H|/δ)/m) / (1−2p)` with δ = 0.05 and natural log |
| `results/decomposition_table.md` | R\*_H vs. observed excess at the corners of the (m, p) grid |
| `results/run_info.json` | Seed, grid, runtime, package versions, data sources |
| `figures/fig1_excess_vs_noise.png` | Excess risk vs. p, H1 vs. H2, m = 100. Versions for all m are in `figures/supplementary/` |
| `figures/fig2_excess_vs_m.png` | Excess risk vs. m for p ∈ {0, 10%, 30%} |
| `figures/fig3_risk_decomposition.png` | Clean population risk, with R\*_H drawn as a floor |
| `figures/fig4_train_vs_population.png` | Noisy training error vs. clean population risk (H2) |

## Theoretical caveats

- **Exact ERM guarantees optimization, not generalization.** It is optimal for the *empirical* objective within H. Generalization comes only from the finite-class bound, which is conservative: in this study it is vacuous for some configurations and loose by a factor of 6 or more everywhere.
- **Noise and the population optimum.** Under symmetric noise, `R_p(h) = p + (1−2p) R_clean(h)`, so for p < 1/2 the noisy and clean population optima in H coincide. Noise still increases finite-sample excess risk.
- **What "realizable" means here.** It refers to the clean target relative to H. Once p > 0, zero noisy risk is not attainable.
- **What the full-domain evaluation is.** It is an exact risk computation under the chosen uniform distribution, not an independent test set.

## Deviations from the handoff

- **Directory layout.** The repository root is the project folder itself rather than a `cse5103-label-noise/` subfolder.
- **Extra outputs.** Two outputs not required by the handoff were added: `paired_differences.csv` and `noisy_population_risk` (computed analytically).
- **Error bars.** These are 95% t-intervals across replicates. Because excess risk is skewed and bounded at 0, the intervals sometimes extend below 0 (see `findings.md`).
- **Extension E4 (H3).** The handoff defines only H1 and H2. A third class H3 (3-atom conjunctions) was added afterwards as a clearly labeled, non-pre-registered extension; `enumerate_rules` now also accepts 3 conditions, and `run_grid`/`best_in_class_table` take an optional list of class names. With the defaults, the main study's output is byte-identical (verified by hash).
- **Extensions E5 and E6.** Not in the handoff; added on request after the main study and labeled as not pre-registered. E6 adds a dependency on scikit-learn (listed in `requirements.txt`), used only by `src/ext_cart.py` and `tests/test_cart.py`.
