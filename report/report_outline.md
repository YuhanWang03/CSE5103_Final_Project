# Final Report Outline (5 pages)

**Working title:** Learning under Label Noise: An Empirical Comparison of Realizable and Agnostic Learning Settings
**Author:** Yuhan Wang — CSE 5103, Washington University in St. Louis

**Sources for every number:**

- `results/*.csv` and `findings.md`, from the run on 2026-12-11 (seed 2026, 20 replicates per cell).
- The figure files in `figures/`.

Do not introduce numbers that are not in those files.

**Page budget:**

| Section | Pages |
|---|---|
| 1. Introduction | 0.5 |
| 2. Setting & definitions | 0.75 |
| 3. Experimental design | 0.75 |
| 4. Results | 2.0 (including 2 figures and 1 table; §4.5 on extensions ≈ 0.3) |
| 5. Discussion | 0.5 |
| 6. Limitations | 0.25 |
| 7. Conclusion | 0.25 |
| References | — |

Format: two figures at most, at roughly 0.4 page each, plus one compact table. Put supplementary figures in an appendix only if the course allows it.

---

## 1. Introduction (≈0.5 page)

- **Motivation.** A learned classifier's error mixes three sources:
  1. representation limits,
  2. finite samples,
  3. label noise.
  With heuristic learners such as greedy decision trees, **optimization error** is also mixed in. That leaves conclusions about "capacity of the class" weak. This is the instructor's critique of the original proposal; acknowledge it in one sentence.
- **Approach.** Remove optimization error by construction:
  - Use exact ERM by exhaustive enumeration over two small nested rule classes.
  - Compute population risk exactly on finite domains.
  - Repeat across 6 target concepts in 2 UCI feature domains.
- **Contributions,** stated as three bullets that match RQ1–RQ3:
  1. An exact approximation/excess decomposition.
  2. Measured effects of p and m on excess risk.
  3. A check of whether the trends recur across tasks and domains, including one negative result, and on two label sets this study did not design: the original Car labels and MONK-3.

## 2. Setting and Definitions (≈0.75 page)

- **Domain and distribution.** Domain X with distribution D uniform over all feature combinations (|X| = 432 for MONK, 1,728 for Car). Clean target f: X → {0,1}.
- **Risks.**
  - R(h) = Pr_D[h(x) ≠ f(x)].
  - R\*_H = min_{h∈H} R(h).
- **Realizable vs. agnostic** (relate to Chapters 4 and 6):
  - The task is *realizable* in H iff R\*_H = 0.
  - Otherwise the setting is agnostic.
  - Clarify that "p = 0" is not the same as realizable, and that once p > 0 zero noisy risk is never attainable.
- **RCN.** ỹ = y ⊕ Z, with Z ~ Bernoulli(p) i.i.d. and p < 1/2.
  - **Lemma** (derive it in two lines): R_p(h) = p + (1−2p) R(h). Hence argmin_H R_p = argmin_H R.
  - The *population* optimum is therefore unchanged by noise, and only finite-sample identification gets harder. This is the conceptual core of the report.
- **Hypothesis classes** (relate to Chapter 3, knowledge representations):
  - H1: constants and single equality atoms.
  - H2: H1 plus two-attribute conjunctions of equality atoms.
  - H1 ⊂ H2, so R\*_H2 ≤ R\*_H1.
  - Class sizes: 19/138 for MONK and 23/206 for Car.
- **Exact ERM.** Define ĥ = argmin empirical 0-1 loss on the noisy labels, with the deterministic tie-break. Then state clearly:
  - **What is guaranteed:** a global empirical optimum within H.
  - **What is not:** minimal true risk at finite m, and tractability for general classes.
- **Finite-class bound** (Appendix A / Chapter 6). With probability ≥ 1 − δ:

  R(ĥ) − R\*_H ≤ (1/(1−2p)) · sqrt(2 ln(2|H|/δ) / m).

  Sketch: Hoeffding plus a union bound on the noisy distribution, then the lemma above. Use δ = 0.05 and the natural log. Present it as a conservative sufficient bound, not a prediction.
- **Decomposition** (the equation used throughout the results):

  R(ĥ) = R\*_H (approximation) + [R(ĥ) − R\*_H] (excess).

## 3. Experimental Design (≈0.75 page)

- **Data provenance.** Two sentences: UCI MONK (dataset 70, the `monks-1.test` universe) and Car Evaluation (dataset 19), downloaded 2026-12-11. Both domains were verified to be the full Cartesian products. The UCI data serve only as *feature domains*; labels come from the specified concepts.
- **Table 1: tasks and exact R\*.** Copy it from `results/best_in_class.csv`.

  | Task | Concept | R\*_H1 | R\*_H2 |
  |---|---|---|---|
  | M-simple | a5=1 | 0 | 0 |
  | M-conj | a3=1 ∧ a6=1 | 1/4 | 0 |
  | M-complex | (a1=a2) ∨ (a5=1) | 1/4 | 1/4 |
  | C-simple | safety=high | 0 | 0 |
  | C-conj | safety=high ∧ persons=more | 1/9 | 0 |
  | C-complex | safety=high ∨ persons=more | 2/9 | 2/9 |

  Add a note that M-conj/H1 has 3 tied minimizers and C-complex has 2 in each class.
- **Design logic in one paragraph.**
  - The conj tasks test the benefit of representation.
  - The complex tasks, where R\*_H1 = R\*_H2, isolate the estimation cost of the larger class.
  - The simple tasks are realizable controls.
- **Grid:**
  - m ∈ {50, 100, 200, 400}
  - p ∈ {0, .05, .1, .2, .3}
  - 20 replicates
  - 4,800 ERM runs in total; CPU runtime 0.55 s
- **Data sharing.** H1 and H2 see identical samples and noisy labels.
- **Seeding.** SeedSequence keys derived from (task, m, replicate, stream).
- **Statistics.** Means across replicates with 95% t-intervals. Note the skewness caveat, and that `frac_excess_zero` is reported.
- **Extensions (not pre-registered).** One sentence:
  - E1 uses the original Car labels (class ≠ unacc).
  - E2 uses the MONK-3 concept.
  - Both run on the same grid, with random streams disjoint from the main study.
  - E3 is a single ERM run on the official MONK-3 training set.
- **Validation.** One sentence: 96 automated tests cover domain sizes, class counts, R\*, ERM against brute force, noise rates, the R_p identity, and byte-identical reruns.

## 4. Results (≈2 pages)

### 4.1 Noise and sample size (RQ1). Figure: `fig2_excess_vs_m.png`, or `fig1` if space allows only one

- Mean excess, averaged over tasks, classes, and m, by noise rate:

  | p | 0 | .05 | .10 | .20 | .30 |
  |---|---|---|---|---|---|
  | mean excess | 0.002 | 0.002 | 0.004 | 0.015 | 0.052 |

  The effect is negligible up to p = 0.1 and steep after that.
- Mean excess by sample size:

  | m | 50 | 100 | 200 | 400 |
  |---|---|---|---|---|
  | mean excess | 0.040 | 0.015 | 0.004 | 0.001 |

  At m = 400, only 4 of 60 cells are non-zero, all at p = 0.3, with a maximum of 0.025.
- Even at p = 0, exact ERM is not exact recovery when m ≤ 100. Example: M-complex/H2 at m = 50 has excess 0.039 ± 0.039.
- **Connection to the theory:** the direction of these effects matches the 1/(1−2p) and 1/√m factors in the bound.

### 4.2 Representation vs. estimation (RQ2). Figure: `fig3_risk_decomposition.png`. Table 2: from `results/decomposition_table.md`

- **Conj tasks.** H2's total risk is lower in every (m, p) cell. The mean paired difference ranges from −0.065 to −0.260.
- **The key contrast.** M-conj, m = 100, p = 0.3:

  | | H1 | H2 |
  |---|---|---|
  | excess | 0.050 ± 0.033 | 0.172 ± 0.070 |
  | total risk | 0.300 | 0.172 |

  H2 has the larger estimation cost but the smaller total risk. This illustrates that R\*_H2 ≤ R\*_H1 does not imply smaller excess for H2.
- **Complex tasks.** There is no consistent H2 penalty. The paired excess differences lie between −0.017 and +0.025, every CI includes 0, and the sign flips between m = 50 and m = 100.
- **Explanation from the data:** on these tasks H2 almost always learns a single atom (mean learned complexity 1.05 on M-complex and 0.99 on C-complex).
- **Present this as a negative result.** The planned hypothesis was not supported at this class-size gap and this replicate count.

### 4.3 Generality across tasks and domains (RQ3)

- Patterns that recur in both domains:
  - excess risk rises sharply at p = 0.3;
  - excess risk decays with m;
  - H2's advantage on the conj tasks persists.
- Domain-specific differences:
  - C-conj shows H1 excess at lower p, from p = 0.10 at m = 100.
  - M-conj's H1 excess is damped by its three tied minimizers.
- Keep this subsection to a single paragraph.

### 4.4 Beyond designed concepts: optional extensions (≈0.3 page). Source: `results/extensions/`; figure `figures/extensions/ext_excess.png` goes in an appendix, or is omitted if space is short

- **Label it clearly as not pre-registered.** R\* for these tasks was computed only after the main study.
- **E1: original Car labels** (positive rate 518/1,728).
  - R\*_H1 = 31/108 ≈ 0.287 and R\*_H2 = 199/864 ≈ 0.230, so the labels are realizable in neither class.
  - **The one place a class-size penalty is measurable.** H2's paired excess is higher at p = 0.3 for m = 50, 100, 200: +0.033 ± 0.021, +0.023 ± 0.020, +0.025 ± 0.021.
  - **H2 still has lower total risk in all 20 cells,** with differences from −0.024 to −0.068 and every CI excluding 0. This is the same lesson as the conj tasks, now on labels the study did not choose.
  - **Why H2 shows a penalty here and not on the complex tasks:** H2 actually uses its conjunctions on E1 (mean learned complexity 1.83, vs. about 1.0 on the complex tasks).
- **Near-tie effect.** H1's best and second-best rules on E1 differ by only 0.013 (`safety=high` 0.287 vs. `CONST_0` 0.300).
  - Excess therefore persists at m = 400, p = 0 (0.011).
  - ERM picked `CONST_0` in 81 of 400 trials.
  - A small gap between best and next-best rule is a source of excess separate from p and |H|. Tie this to the "margin" intuition in §5.
- **E2: MONK-3 concept.** R\*_H1 = R\*_H2 = 13/36. The complex-task pattern recurs: no consistent H2 penalty, with only 2 of 20 cells having CIs that barely exclude 0.
- **E3: official MONK-3 training set** (6 of 122 labels, or 4.9%, are wrong).
- **E4: larger class H3** (H2 + 3-atom conjunctions; 577 / 1,053 rules; same R\*): learned H2's rule in 99.1% of paired trials, no measurable penalty. Appendix E, `results/extensions/h3/`.
- **E5: class-conditional noise.** Lemma 2: noisy risk = c + (1−2ρ+)FN + (1−2ρ−)FP. Realizable targets unbiased; agnostic targets biased when ρ− ≥ 0.35 (complex tasks converge to CONST_1, excess 0.25 / 0.222 at m = 400). Appendix F, `results/extensions/ccn/`.
- **E6: CART vs. exact depth-2 ERM.** CART-d2 misses the empirical optimum in 33.8% of trials; clean-risk differences have either sign; fully grown CART has clean risk ≈ p. Appendix G, `results/extensions/cart/`.
  - Exact ERM learns `a2=2` with both the noisy and the corrected labels; excess is 0.
  - The real noise did not change the learned rule on this sample.
  - Report it as n = 1, an anecdote with no CI.

### 4.5 Bound and training error (short)

- **The bound.** It is never violated (0 of 4,800 trials), but it is loose:
  - the largest ratio of mean excess to bound is 0.17;
  - the bound is vacuous in 7 of 80 configurations;
  - at m = 400, p = 0, it equals 0.18–0.21, while the observed mean excess is 0.
- **Training error vs. clean risk** (`fig4`, one sentence or an appendix): noisy training error tracks p + (1−2p)R\*, while clean risk stays at R\*. On the complex tasks, the training error is optimistically below the noisy optimum. Example: C-complex/H2 at m = 100, p = 0.3, 0.358 vs. 0.389.

## 5. Discussion (≈0.5 page)

- **Noise moves the identification difficulty, not the target.** By the lemma, noise leaves the best hypothesis unchanged and only shrinks the effective margin by a factor of (1−2p). That explains a flat region followed by a sharp rise.
- **"Bigger class" claims must separate approximation from estimation.** On the conj tasks and on the original Car labels (E1), a smaller approximation error outweighed a larger excess. On the complex tasks and on the MONK-3 concept, neither class had an advantage.
- **|H| alone does not predict excess risk.** Two further factors appeared:
  1. Whether the extra rules are actually competitive: H2 picks conjunctions on E1, but almost never on the complex tasks.
  2. How close the runner-up rule is: the near-ties on E1/H1 and M-conj/H1.
  The finite-class bound depends only on ln|H|, m, and p, which is one reason it is loose.
- **Answering the instructor's critique.** Because optimization is exact, the observed differences can be attributed to H, m, and p, not to the fitting heuristic.
- **Do not overclaim.** These finite experiments illustrate a PAC bound; they do not confirm one.

## 6. Limitations (≈0.25 page)

- Synthetic concepts and a uniform distribution. The concept types are parallel across the two domains.
- Small classes: the conclusions concern H1 and H2, not trees or richer families.
- With 20 replicates, effects of about 0.02 or less cannot be resolved. Noise is drawn independently for each p.
- t-intervals on skewed, zero-inflated data are approximate.
- Only symmetric, input-independent noise is studied.
- The extensions (E1–E6) were not pre-registered, and E3 is a single sample.
- **Possible future work:** non-uniform distributions, larger k-conjunction classes, more replicates to resolve effects of about 0.02, and coupled noise across p.

## 7. Conclusion (≈0.25 page)

Three sentences, one per research question, restating only measured effects. The RQ3 sentence should mention that the trends also hold on the original Car labels. End with the main takeaway: noisy data alone cannot explain poor generalization, and the representation floor R\*_H must be accounted for separately.

## References

- Valiant (1984), *CACM* 27(11). doi:10.1145/1968.1972
- Angluin & Laird (1988), *Machine Learning* 2. doi:10.1007/BF00116829
- Thrun et al. (1991), CMU-CS-91-197
- UCI MONK's Problems, doi:10.24432/C5R30R
- UCI Car Evaluation, doi:10.24432/C5JP48
- Course textbook, Chapters 3, 4, 6 and Appendix A. Check exact theorem and page numbers against the PDF before citing them.

---

## Checklist before finalizing

- [ ] Every number appears in `results/*.csv`, `results/extensions/*.csv`, or `findings.md` at the same rounding.
- [ ] Extension results are labeled "not pre-registered", and E3 is labeled n = 1.
- [ ] Figure captions state the dataset, task, m, p, n = 20, seed 2026, and what the error bars mean.
- [ ] "Realizable" refers only to the clean target relative to H.
- [ ] The bound is labeled as conservative and sometimes vacuous.
- [ ] The report does not claim the instructor approved the revision unless that is true.
- [ ] Textbook citations have been checked against the PDF.
- [ ] The report fits in 5 pages with the course's required template and font size.
