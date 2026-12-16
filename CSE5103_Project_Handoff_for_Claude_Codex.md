# CSE 5103 Final Project — Implementation & Research Handoff

> **For Claude Code / OpenAI Codex / a coding research assistant**
>
> **Primary instruction:** Read this entire file before making changes. Implement the project described here as a reproducible, theoretically grounded empirical study. Start with the minimum viable experiment, run validation tests, and then produce actual results, figures, and a concise English report draft. **Never invent results, numerical findings, citations, or experimental runs.** If any design choice is unclear, state the assumption explicitly and choose the smallest scientifically defensible implementation.
>
> **Project status:** The study design and revised proposal are specified below. The experiments have **not** been run, and the professor has **not** yet approved this revision. Do not claim otherwise.

## 1. Project identification and objective

- **Course:** Washington University in St. Louis, CSE 5103, *Theory of Artificial Intelligence and Machine Learning*.
- **Project title:** *Learning under Label Noise: An Empirical Comparison of Realizable and Agnostic Learning Settings*.
- **Type:** Individual empirical evaluation / theory-guided computational experiment.
- **Final deliverables:** Five-page English written report, 10-minute live presentation, live Q&A, and reproducible code/figures.
- **Theory covered:** Knowledge representations and hypothesis classes (Chapter 3); PAC learnability (Chapter 4); agnostic learning and exception tolerance (Chapter 6); optionally finite-class generalization/concentration bounds (Appendix A).
- **Research goal:** Isolate the effects of (i) approximation/representation limitations, (ii) finite-sample estimation, and (iii) independent random classification noise. Use a learning procedure guaranteed to be **empirical-risk optimal within explicitly defined finite hypothesis classes**. Demonstrate patterns across more than one target concept and dataset.

### Professor feedback that must be addressed

Professor Brendan Juba indicated that label-noise tolerance is a reasonable topic, but ordinary decision-tree training methods do **not** generally guarantee optimality or generalization, so conclusions about *hypothesis-class capacity* from the resulting trees would be weak. He suggested methods with appropriate learning guarantees (e.g., minimum-size consistent trees) **or different representation families for which guarantees can actually be obtained**. He also objected to using only one dataset and one target concept, because the observed effects might be task-specific.

**Design response:** Do not make greedy CART/random forest/logistic regression the main evidence. Use **Exact Empirical Risk Minimization (ERM) by exhaustive enumeration** over two small, explicitly defined nested Boolean rule classes. Test **three target concepts in each of two UCI feature domains**. Quantify exactly the best achievable population risk in each class, and separately measure the excess risk of the learned rule.

## 2. Core research questions

1. **RQ1 — Noise:** How does independent random classification noise affect the *clean excess risk* of Exact ERM as training sample size changes?
2. **RQ2 — Representation / realizability:** How do the size of the hypothesis class and the question of whether the true concept belongs to that class affect approximation risk and learning performance?
3. **RQ3 — Generality:** Do the theoretically expected trends recur across different target concepts and across the MONK and Car Evaluation feature domains?

**Important terminology:** A *realizable* clean-label task means there exists an `h in H` with zero clean population risk. Agnostic learning permits a positive best-in-class risk; this can arise from representation mismatch or from noisy labels. **Do not equate “p = 0” with realizability**, and **do not call an individual classifier “an agnostic algorithm” merely because it was trained on noisy data**.

## 3. Data sources and explicit scope

Obtain the following publicly available datasets from **UCI Machine Learning Repository**; document exact source URLs, download dates, schema, and transformations:

1. **MONK's Problems**, UCI dataset 70: https://archive.ics.uci.edu/dataset/70/monk+s+problems
   - Six categorical attributes, full feature domain of **432 distinct combinations**.
   - Attribute values: `a1 ∈ {1,2,3}`, `a2 ∈ {1,2,3}`, `a3 ∈ {1,2}`, `a4 ∈ {1,2,3}`, `a5 ∈ {1,2,3,4}`, `a6 ∈ {1,2}`.
   - The MONK-1 true concept is `(a1 == a2) OR (a5 == 1)`.
   - Prefer the official full `monks-1.test` universe (after verifying all 432 unique feature combinations); alternatively, explicitly reconstruct the full Cartesian feature domain from documented UCI attribute values and cross-check against the official dataset. Do **not** use the instance ID as a feature.

2. **Car Evaluation**, UCI dataset 19: https://archive.ics.uci.edu/dataset/19/car+evaluation
   - Six categorical attributes, **1,728 distinct combinations** in the published feature domain.
   - `buying ∈ {vhigh,high,med,low}`; `maint ∈ {vhigh,high,med,low}`; `doors ∈ {2,3,4,5more}`; `persons ∈ {2,4,more}`; `lug_boot ∈ {small,med,big}`; `safety ∈ {low,med,high}`.
   - Treat all categorical values as categories/strings. Do not treat numeric-looking car categories as continuous numbers.

**What we are doing with UCI:** These are **feature domains**, not ordinary train/test benchmarks for the primary controlled experiment. For the main study, generate binary labels from **specified synthetic Boolean concepts** over UCI attributes. Preserve the original UCI class label only as dataset metadata and do not describe the generated labels as UCI-provided ground truth. The original MONK-1 target concept is reused as one of the controlled concepts. A different study could use original Car labels, but that is outside the main scope.

**Distribution:** Define `D` to be **uniform over all distinct feature combinations** in each full domain. Draw each training example independently **with replacement** from `D`. Duplicated input vectors in a sampled training set are allowed; each *sample occurrence* receives its own independent label flip. The learning algorithm may only use sampled training examples, while an evaluation routine can enumerate the entire domain to compute **exact population risk**. The full-domain evaluation is not a conventional independent test set; describe it accurately as exact risk calculation under the chosen finite uniform distribution.

## 4. Precisely specified hypothesis classes

For a dataset with categorical attributes `a_j` and finite value sets `V_j`, define an **atomic condition** `a_j = v` for each `v ∈ V_j`.

- **H1 (one-condition rules):** the two constant classifiers (always 0 / always 1) and all classifiers predicting 1 iff a **single** atomic condition holds.
- **H2 (up-to-two-condition conjunctions):** everything in H1, plus all classifiers predicting 1 iff **two distinct attributes** each satisfy one selected equality condition; i.e., `(a_j = v) AND (a_k = w)`, `j != k`.
- Use only **positive equality atoms**, AND, and the two constant classifiers. Do not silently add negated atoms, arbitrary disjunctions, interactions, decision trees, or conjunctions with multiple conditions on the same attribute. `H1 ⊂ H2`.
- Canonically enumerate all candidates, remove duplicate semantic predictors if any, and adopt a deterministic tie-break rule for equal empirical risk: **fewer equality conditions first, then lexicographic order of the canonical rule string**.

Expected **syntactic candidate counts** to validate: MONK: `|H1| = 19`, `|H2| = 138`; Car: `|H1| = 23`, `|H2| = 206`. Reconfirm after parsing the data; test the counts.

**Learner:** Exhaustively evaluate every candidate hypothesis on the observed noisy training labels and return an exact minimizer of empirical 0–1 loss:

`h_hat = argmin_{h∈H} (1/m) * sum_i 1[h(x_i) != y_noisy_i]`.

This **guarantees global empirical optimality within H1 or H2** (including when labels are noisy). It does **not** guarantee globally optimal true risk for a finite sample, and does **not** imply tractable ERM for arbitrary concept families.

## 5. Target concepts: three per dataset

Implement the following **pre-registered binary target rules**. They are study design choices except MONK's original MONK-1 concept.

| Dataset | Task ID | Label-generating target concept | Expected relation to classes |
|---|---|---|---|
| MONK | M-simple | `a5 == 1` | Realizable in both H1 and H2 |
| MONK | M-conj | `(a3 == 1) AND (a6 == 1)` | Realizable in H2; not H1 |
| MONK | M-complex | `(a1 == a2) OR (a5 == 1)` (MONK-1 concept) | Not exactly representable in H1/H2 |
| Car | C-simple | `safety == high` | Realizable in both H1 and H2 |
| Car | C-conj | `(safety == high) AND (persons == more)` | Realizable in H2; not H1 |
| Car | C-complex | `(safety == high) OR (persons == more)` | Not exactly representable in H1/H2 |

**Do not simply assume the “expected relation” column is true.** Verify by **exhaustive truth-table comparison** and compute the exact best-in-class clean risks for every task/class pair *before the experiment*. Add assertions: simple task `R*_H1 = R*_H2 = 0`, conjunction task `R*_H2 = 0` and `R*_H1 > 0`, complex task `R*_H1 > 0` and `R*_H2 > 0`. If an assertion fails, diagnose and document, rather than silently changing the target.

**Independent sanity-check (uniform complete feature domains, with the exact classes defined above):** expected `R*_H1, R*_H2` are M-simple `(0, 0)`, M-conj `(1/4, 0)`, M-complex `(1/4, 1/4)`, C-simple `(0, 0)`, C-conj `(1/9, 0)`, and C-complex `(2/9, 2/9)`. Recompute from parsed data rather than trusting these numbers; any discrepancy is a debugging signal. Note that the nested classes have the same best-in-class risk for these two selected complex concepts, despite different sizes.

For fair analysis, keep the target concept fixed while changing the class, sample size, and noise rate.

## 6. Label-noise model

Use **independent symmetric binary random classification noise (RCN)**:

- True label: `y_i = f(x_i) ∈ {0,1}`.
- For every sampled training *occurrence* independently, draw `Z_i ~ Bernoulli(p)`.
- Observed training label: `y_tilde_i = y_i XOR Z_i`.
- Rates `p ∈ {0, 0.05, 0.10, 0.20, 0.30}` (all less than 0.5).
- Noise is independent across occurrences and independent of the inputs and true labels.
- The realized flip fraction need not equal exactly `p`; record the actual realized fraction.
- All models/classes compared in the same trial must use **identical sampled inputs and identical noisy training labels**.

The *population* risk relationship under this model is:

`R_p(h) = p + (1 - 2p) R_clean(h)`.

Therefore, for `p < 1/2`, an optimal hypothesis within a fixed H for noisy population risk is also optimal for clean population risk. **Finite-sample excess risk may increase with p**, and the distinction is essential to this project.

## 7. Experimental grid, randomization, and evaluation

Main planned grid:

- Datasets: `MONK`, `Car`.
- Target concepts: **3 per dataset** (6 tasks total).
- Hypothesis classes: `H1`, `H2`.
- Training sample size: `m ∈ {50, 100, 200, 400}`.
- Noise rate: `p ∈ {0, .05, .10, .20, .30}`.
- Replicates: **20 independently seeded replicates** for each dataset × task × m × p. Compare H1 and H2 on the **same trials**.
- Use a documented global seed (e.g., `2026`). Derive stable, deterministic sub-seeds from tuple indices (not Python's nondeterministic built-in `hash`).
- For each `(dataset, task, m, replicate)`, sample the input occurrences once, then generate noise for each `p`. Reuse that exact data for both classes. No original UCI labels are used for these tasks.
- Be ready to **downscope explicitly**, with reasons, if runtime is unexpectedly high. An exact enumerated study should be feasible on CPU.

For each run compute, without relying on a randomly selected held-out subset:

- `train_noisy_risk` = fraction of errors on sampled corrupted labels (ERM objective).
- `train_clean_risk` = fraction of errors on the sampled original labels (diagnostic only).
- `clean_population_risk` = exact average of `1[h(x) != f(x)]` over all 432 or 1,728 domain points.
- `best_in_class_risk` = exact minimum of clean population risk over all h in that H.
- `excess_risk = clean_population_risk - best_in_class_risk` (must be ≥ 0 up to numeric tolerance).
- `realized_flip_rate`, `dataset`, `task_id`, `H`, `m`, `p`, `seed`, `learned_rule`, and `learned_rule_complexity`.

Aggregate means, standard deviations, and optional confidence intervals **across independent replicates**, not across the 432/1,728 full-domain evaluation points (those are a fixed population). Report exact class cardinalities and `best_in_class_risk` by task.

### Primary plots and tables

1. **Excess risk versus label-noise rate**, with H1/H2 as separate lines, conditioned on dataset / target / sample size (use selected readable panels rather than a giant unreadable chart).
2. **Excess risk versus training sample size** for selected `p` values, showing whether larger samples mitigate noise.
3. **Approximation versus estimation decomposition table** for all six tasks and both classes: `R*` and observed `excess risk`.
4. Optional: training noisy error versus clean population risk, to illustrate why fitting noisy observations is not identical to recovering the target.

Use Matplotlib or a clear equivalent. Label units, axes, noise percentages, n, seeds; no fabricated error bars. Ensure figures are ready for a five-page report and ten-minute presentation.

## 8. Mathematical guarantees and honest interpretation

For a fixed finite hypothesis class H, with independent samples drawn from the noisy distribution and Exact ERM, a standard Hoeffding/union-bound analysis yields, with probability ≥ `1-δ`:

`R_p(h_hat) - min_{h∈H} R_p(h) <= sqrt(2 * ln(2|H|/δ) / m)`.

Combining with symmetric classification noise for `p < 0.5`:

`R_clean(h_hat) - min_{h∈H} R_clean(h) <= sqrt(2 * ln(2|H|/δ) / m) / (1 - 2p)`.

Use natural logarithms. This is a **conservative sufficient upper bound** and may be numerically vacuous; it is not a tight prediction for measured error. Document the choice `δ = 0.05` if displaying it. Derive or verify the inequalities before using them in a report. Do not claim empirical confirmation of a worst-case PAC theorem from a single finite suite.

Interpret the exact decomposition:

`R_clean(h_hat) = R*_H + [R_clean(h_hat) - R*_H]`.

- `R*_H`: **approximation / representation error** fixed by target concept, H, and D.
- Bracketed term: **clean excess risk** caused by having a finite sample and learning against noisy observations, even though empirical optimization is exact.
- With H1 ⊂ H2, `R*_(H2) <= R*_(H1)`, but the observed learned risk of H2 can be worse at finite m. Theoretical and empirical comparisons must distinguish these statements.
- For `p>0`, **zero risk against the noisy training-label distribution is generally not realizable** even if the true target concept lies in H. State carefully when using “realizable” and “agnostic”.

A single minimum of empirical risk may not be unique; use the specified deterministic tie-breaking policy. Consider reporting tie counts or frequency if ambiguity affects conclusions.

## 9. Required code organization (suggested)

```text
cse5103-label-noise/
  CSE5103_Project_Handoff_for_Claude_Codex.md
  README.md
  requirements.txt
  src/
    __init__.py
    datasets.py       # obtain, parse, validate both UCI feature universes
    concepts.py       # six target concepts; clean labels
    hypotheses.py     # H1, H2 enumeration and deterministic rule evaluator
    exact_erm.py      # exhaustive global empirical 0-1 risk minimization
    experiments.py    # seeded sample/noise/trial grid, save tidy CSV
    analysis.py       # population risks, aggregation, plots and tables
  tests/
    test_datasets.py
    test_hypotheses.py
    test_erm.py
    test_noise.py
    test_theory.py
  data/
    raw/             # original UCI files (tracked or with download instructions)
  results/
    trials.csv
    aggregates.csv
    best_in_class.csv
  figures/
  report/
    report_outline.md
    presentation_outline.md
```

Recommended dependencies: Python 3.10+, NumPy, Pandas, Matplotlib, pytest; optional `ucimlrepo` to fetch official UCI files. Avoid unnecessary frameworks, GPUs, or neural networks.

### CLI expectation

Provide reproducible commands in `README.md`, e.g.:

```bash
python -m src.experiments --seed 2026 --repeats 20
python -m src.analysis
pytest -q
```

The exact CLI can differ if documented. Implement a quick `--smoke-test` / `--max-trials` option before launching the full study.

## 10. Minimum acceptance / correctness checks

All tests must pass before reporting findings:

1. MONK domain has **432 unique** six-attribute combinations; Car domain has **1,728 unique** six-attribute combinations; no instance ID or original target label enters the predictor.
2. Exact H1/H2 candidate counts: MONK `19/138`, Car `23/206` (unless semantic deduplication intentionally alters counts, in which case explain carefully).
3. Verify class inclusions and realizability by exhaustive evaluation for all six task/class pairs.
4. For `p=0`, generated noisy labels match clean labels exactly. For `p>0`, flip indicators are independent Bernoulli draws in the implementation; run simulation checks for approximate flip rates over many trials rather than enforcing exact fractions.
5. Exact ERM's returned training risk equals the independently computed minimum over **all** candidate hypotheses for small test fixtures and randomized examples; stable tie-breaks.
6. Check `R*_(H2) <= R*_(H1)` for every task; `excess_risk >= -1e-12` for all trials.
7. For randomly chosen hypotheses, verify by exhaustive domain enumeration the population formula `R_p(h)=p+(1-2p)R_clean(h)` up to numerical tolerance; compute R_p analytically rather than as random simulation for this test.
8. Confirm the result figures are generated from actual saved CSVs, and all plot captions specify dataset, task, n, and p appropriately.
9. Re-running with the same seed reproduces identical trial CSV contents (stable ordering).
10. Fail loudly and explain if official dataset download/parsing is unsuccessful; **never silently substitute fabricated UCI data**. A documented reconstruction of a full Cartesian feature domain is permitted only when verified against official UCI metadata and clearly labeled.

## 11. Deliverables: what the coding agent should actually produce

### First deliverable: working implementation and evidence

- A reproducible code repository matching the above or an equivalent clear structure.
- A short `README.md` explaining setup, data provenance, commands, experimental design, and core theoretical caveats.
- Tested exact class enumeration, exact ERM, RCN injection, and full-domain evaluation.
- Tidy per-trial CSV, summary CSV, best-in-class risks, and 2–3 publication-quality charts.
- A concise `findings.md` based **only on actual measured results**, with a table of the most important effects and any negative/unexpected findings.

### Second deliverable: course artifacts

- A **five-page English final report** outline, covering motivation, definitions, datasets/concepts, exact optimization guarantee, experimental protocol, results, theory interpretation, limitations, and references. When asked to finalize, write the report to meet the actual five-page limit.
- A **10-minute presentation** outline (approximately 6–8 content slides), plus probable Q&A covering optimization-vs-generalization, realizability, noise assumptions, distribution and evaluation choice, model class size, and limitations.
- A concise **revised proposal**, if requested, presenting the design as a theory-guided empirical evaluation rather than a heuristic classifier comparison.

**Never imply that a file or paper is final/submitted until it is actually created/checked.** Do not claim instructor approval without evidence.

## 12. Suggested implementation sequence

1. Inspect UCI dataset metadata and files; create deterministic loaders; test unique full domains.
2. Implement target concept generators and exhaustive truth-table checks.
3. Enumerate H1/H2; verify counts, inclusion, and exact optimal clean risks for each task.
4. Implement exact ERM with clear deterministic tie-breaking; test on hand-constructed mini examples.
5. Implement independent RCN, sampling with replacement, and clean/noisy risk metrics.
6. Run one smoke test per dataset/task; inspect outputs manually.
7. Execute the experiment grid; save raw data and report actual runtime.
8. Make figures/tables, evaluate the theoretical bound (if useful), and write evidence-based conclusions.
9. Draft the five-page report and presentation only after numerical results have been checked.

## 13. Citations / source links to retain

- **UCI MONK's Problems:** https://archive.ics.uci.edu/dataset/70/monk+s+problems ; DOI: https://doi.org/10.24432/C5R30R
- **UCI Car Evaluation:** https://archive.ics.uci.edu/dataset/19/car+evaluation ; DOI: https://doi.org/10.24432/C5JP48
- **Valiant, 1984:** *A Theory of the Learnable*, *Communications of the ACM*, 27(11), 1134–1142. https://doi.org/10.1145/1968.1972
- **Angluin & Laird, 1988:** *Learning from Noisy Examples*, *Machine Learning*, 2, 343–370. https://doi.org/10.1007/BF00116829
- **Thrun et al., 1991:** *The MONK's Problems: A Performance Comparison of Different Learning Algorithms*, CMU-CS-91-197.
- **Course textbook:** Chapters 3, 4, 6 and optionally Appendix A, if separately provided to the agent. Do not fabricate page or theorem numbers without checking the PDFs.

## 14. Agent kickoff request

> Implement the above CSE 5103 project in the current working directory. Begin by creating the data loaders, target concepts, finite hypothesis classes, exact ERM learner, and correctness tests. Verify the UCI domain sizes and the best-in-class risks before running the full experiment. Then run the controlled experiments (or a clearly flagged smoke test if constrained), export results and plots, and draft the evidence-based findings. Make all assumptions and limitations explicit, especially the difference between empirical optimality and PAC generalization. Do not change the experimental grid, hypothesis definitions, or theoretical claims silently; record any adjustments in README.
