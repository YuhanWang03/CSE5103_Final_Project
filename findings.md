# Findings (from the actual run of 2026-12-11)

Every number below comes from `results/*.csv`, produced by:

```
python -m src.experiments --seed 2026 --repeats 20
python -m src.analysis
```

The run comprised 4,800 exact-ERM trials:

- 6 tasks × 2 classes
- m ∈ {50, 100, 200, 400}
- p ∈ {0, .05, .10, .20, .30}
- 20 replicates per cell

Grid runtime was 0.55 s on CPU. Unless stated otherwise:

- "±" is a 95% t-interval of the replicate mean (n = 20).
- Excess risk is the clean excess risk R(ĥ) − R\*_H, computed exactly over the full domain under the uniform distribution.

## 0. Pre-experiment verification (exhaustive, no sampling)

| Task | Target | \|H1\| / \|H2\| | R\*_H1 | R\*_H2 | # minimizers (H1 / H2) |
|---|---|---|---|---|---|
| M-simple | a5=1 | 19 / 138 | 0 | 0 | 1 / 1 |
| M-conj | a3=1 ∧ a6=1 | 19 / 138 | 1/4 | 0 | **3** / 1 |
| M-complex | (a1=a2) ∨ (a5=1) | 19 / 138 | 1/4 | 1/4 | 1 / 1 |
| C-simple | safety=high | 23 / 206 | 0 | 0 | 1 / 1 |
| C-conj | safety=high ∧ persons=more | 23 / 206 | 1/9 | 0 | 1 / 1 |
| C-complex | safety=high ∨ persons=more | 23 / 206 | 2/9 | 2/9 | 2 / 2 |

All values match the analytic predictions in the handoff, and all realizability assertions hold. Other checks:

- **Domains:** the MONK domain has 432 unique points and the Car domain has 1,728.
- **Duplicates:** neither class contains semantically duplicate rules.
- **MONK-1 concept:** it reproduces the official `monks-1.test` labels on all 432 points.
- **Noise rates:** realized flip rates averaged 0.050, 0.098, 0.203, and 0.299 for p = .05, .10, .20, and .30.

## 1. Main effects

| Effect | Measurement | Source |
|---|---|---|
| **Noise raises excess risk, mostly at high p** | Mean excess (averaged over all tasks, classes, and m) was 0.002, 0.002, 0.004, 0.015, and 0.052 for p = 0, .05, .10, .20, and .30 | `aggregates.csv`, Fig. 1 |
| **Larger samples remove most of it** | Mean excess (averaged over tasks, classes, and p) was 0.040, 0.015, 0.004, and 0.001 for m = 50, 100, 200, and 400. At m = 400, only 4 of the 60 (task, H, p) cells have non-zero mean excess, all at p = 0.3, and the largest is 0.025 | Fig. 2 |
| **Exact ERM is not exact recovery at p = 0** | With noise-free labels, mean excess is non-zero only when m ≤ 100 (largest: M-complex/H2, m = 50: 0.039 ± 0.039). For the realizable tasks it is 0 except C-conj/H2 at m = 50 (0.006). This is a pure finite-sample effect | `decomposition_table.md` |
| **Representation dominates on the conj tasks** | H2's clean population risk is lower than H1's on average in **every** (m, p) cell of M-conj and C-conj. The mean paired difference ranges from −0.065 to −0.260 | `paired_differences.csv`, Fig. 3 |
| **The larger class pays more estimation cost at high noise, but still wins overall** | M-conj, m = 100, p = 0.3: excess is 0.172 ± 0.070 for H2 and 0.050 ± 0.033 for H1. Total clean risk is still 0.172 for H2 vs. 0.300 for H1 | `aggregates.csv` |
| **The finite-class bound holds but is loose** | 0 of 4,800 trials exceeded the δ = 0.05 Hoeffding/union bound. The largest ratio of mean excess to bound over all cells is 0.17. The bound is > 1 (vacuous) in 7 of 80 (dataset, H, m, p) configurations; at m = 400, p = 0 it is 0.18–0.21 | `bounds.csv` |
| **Fitting noisy labels ≠ recovering the target** | H2, m = 100, simple and conj tasks: noisy training error tracks p (e.g. M-conj at p = 0.2 is 0.208 vs. p = 0.2), while clean population risk stays at 0 up to p = 0.2 on M-simple, M-conj, and C-simple | Fig. 4 |

## 2. Unexpected or negative findings

1. **No consistent class-size penalty on the complex tasks (R\*_H1 = R\*_H2).** The revised proposal hypothesized that H2 might show higher excess than H1 at small m and large p on these tasks. The paired differences in excess (H2 − H1) at p ≥ 0.2 lie between −0.017 and +0.025, every 95% interval includes 0, and the sign is not consistent (M-complex at m = 50: H2 lower; at m = 100: H2 higher).
   - **A likely reason, read from the data:** H2's learned rules are almost always single atoms on these tasks (mean learned complexity 1.05 on M-complex and 0.99 on C-complex). The 2-condition rules in H2 rarely achieve the minimum empirical error, so H2 usually returns the same rule as H1.
   - **Implication:** the gap between |H1| and |H2| (19 vs. 138; 23 vs. 206) is too small, or the extra rules too poorly matched to the target, to show a measurable estimation penalty at this replicate count. This is not evidence that class size is irrelevant.
2. **The H2 penalty appears mainly on the realizable tasks at p = 0.3.** On M-simple, H2's mean excess exceeded H1's by 0.028–0.033 at (m = 50, p = 0.2), (m = 50, p = 0.3), and (m = 100, p = 0.3), but the intervals (±0.038–0.042) include 0. At (m = 100, p = 0.2) the difference was exactly 0. The clearest excess gap is the M-conj case above, where the two classes also have different R\*.
3. **Optimistic training error under misspecification.** On the complex tasks, ERM's noisy training error is *below* the best achievable noisy population risk p + (1−2p)R\*.
   - C-complex, H2, m = 100: 0.190 vs. 0.222 at p = 0, and 0.358 vs. 0.389 at p = 0.3.
   - This is the usual optimistic bias of the minimized empirical risk. It shows that training error is not an estimate of R\*.
4. **Ties matter for H1 on M-conj.** Three H1 rules attain R\* = 1/4 (CONST_0, a3=1, a6=1). Over 400 M-conj/H1 trials, ERM returned CONST_0 133 times, a3=1 130 times, and a6=1 113 times.
   - H1's low excess on M-conj therefore partly reflects three equally good targets to land on.
   - Overall, 4.9% of trials had more than one empirical minimizer, rising from 1.1% at p = 0 to 12.4% at p = 0.3.
5. **Error bars that dip below 0.** Excess risk is non-negative and highly skewed (most trials are exactly 0), so symmetric t-intervals sometimes cross 0. Treat them as approximate. The per-cell fraction of trials with zero excess is in `aggregates.csv` (`frac_excess_zero`).

## 3. Interpretation, within what the evidence supports

- The decomposition R(ĥ) = R\*_H + excess separates two things. **Approximation error** is fixed and computed exactly. **Excess risk** is what noise and a finite sample add.
  - On the conj tasks, approximation error (1/4 on MONK, 1/9 on Car) outweighs every excess difference we observed, so the larger class is better.
  - On the complex tasks, both classes share the same approximation floor, and the measured excess is essentially the same.
- Excess grows steeply between p = 0.2 and p = 0.3 and shrinks quickly with m. That matches the *direction* of the 1/(1−2p) and 1/√m factors in the finite-class bound. The bound is far from tight, though, and these results do not empirically confirm a worst-case PAC theorem.
- At p > 0, no hypothesis reaches zero noisy risk, even on the realizable tasks: the minimum is p + (1−2p)·0 = p. "Realizable" in this report always refers to the *clean* target relative to H.

## 4. Optional extensions (run 2026-12-11; not pre-registered)

These were produced by `python -m src.extensions --seed 2026 --repeats 20` and saved to `results/extensions/` and `figures/extensions/ext_excess.png`.

**Common setup.**

- D is still uniform over the full domain, and risks are computed exactly.
- E1 and E2 use the same grid and RCN as the main study: 1,600 trials, with random streams disjoint from the main study (task keys 100 and 101).
- Their target concepts were **not** chosen by this study. Their best-in-class risks were computed only after the main study had been run.

### E1. Original UCI Car labels (acceptable = class ≠ unacc; positive rate 518/1,728)

**Representation.** The labels are not representable in either class:

| Class | R\* | Best rule |
|---|---|---|
| H1 | 31/108 ≈ 0.287 | `safety=high` |
| H2 | 199/864 ≈ 0.230 | `persons=4 AND safety=high` |

**Estimation.** This is the first task where the larger class shows a measurable estimation penalty. H2's paired excess exceeds H1's, with the 95% CI excluding 0, at p = 0.3 for m = 50, 100, and 200:

| m (p = 0.3) | H2 − H1 excess |
|---|---|
| 50 | +0.033 ± 0.021 |
| 100 | +0.023 ± 0.020 |
| 200 | +0.025 ± 0.021 |

**Net effect.** H2's total clean risk is still lower than H1's in **all 20** (m, p) cells. The mean paired difference ranges from −0.024 to −0.068, and every CI excludes 0. As on the conj tasks, the approximation gain (0.287 → 0.230) outweighs the estimation cost.

**Slow convergence near ties.** H1's excess decays slowly in m. At m = 400 and p = 0 it is still 0.011, and at m = 400, p = 0.1 H1's excess is *larger* than H2's (paired −0.011 ± 0.009).

- H1's best two rules are only 0.013 apart in clean risk: `safety=high` 0.287 vs. `CONST_0` 0.300.
- ERM returned `CONST_0` in 81 of 400 H1 trials.
- A small gap between the best and next-best rule makes the best rule harder to identify, independently of |H|.

### E2. MONK-3 concept as a synthetic task

The concept (a5=3 ∧ a4=1) ∨ (a5≠4 ∧ a2≠3) reproduces all 432 official `monks-3.test` labels.

**Representation.** R\*_H1 = R\*_H2 = 13/36 ≈ 0.361, with two minimizers (`a2=1` and `a2=2`). The best representable rule is therefore poor: the positive rate is 19/36. The larger class gives no approximation gain, so E2 is another "complex"-type task.

**Estimation.** As in the main study:

- Excess rises with p and falls with m.
- At m = 50 and m = 400, excess at p = 0.3 is 0.091 → 0.011 for H1 and 0.100 → 0.015 for H2.
- H2's learned rules are almost always single atoms (mean complexity 1.03).

**H2 − H1 differences.** Paired excess differences are between 0 and +0.017. Only 2 of 20 cells have CIs that exclude 0, and both just barely: m = 100, p = 0.2 (0.017 ± 0.016) and m = 200, p = 0.3 (0.017 ± 0.016). This is weak evidence at most, consistent with the main study's null result on complex tasks.

### E3. Official MONK-3 training set (real, built-in label noise; n = 1 fixed sample)

**Data.** The file has 122 distinct points. **6 labels (4.9%)** disagree with the true concept, matching the documented "5% class noise".

**Result.** Exact ERM selects `a2=2` in both classes, with either the official noisy labels or the true-concept labels:

| | Official (noisy) labels | True-concept labels |
|---|---|---|
| Training risk | 0.328 | 0.295 |
| Clean population risk | 0.361 = R\* | 0.361 = R\* |
| Excess | 0 | 0 |

**Interpretation.** On this one sample, the real noise did not change the learned rule. The error is entirely approximation error. With a single fixed sample this is an anecdote, not an estimate: there is no variance or CI.

### E4. A larger class H3 = H2 + 3-atom conjunctions (run 2026-12-12; added after the main study)

**Why.** On the complex tasks H2 showed no measurable estimation penalty over H1. One explanation is that |H2| is only 7–9× |H1|. H3 is larger again and still small enough for exact ERM.

**Setup.** |H3| = 577 (MONK) and 1,053 (Car), with no semantic duplicates. It was run on the six main tasks with the main study's seed and task keys, so H3 saw **exactly the same inputs and noisy labels** as H1 and H2. This was checked trial by trial against `results/trials.csv` for all 2,400 trials. Main-study files were not rewritten (hash unchanged). Code: `src/ext_h3.py`; outputs: `results/extensions/h3/`, `figures/extensions/ext_h3_excess.png`.

**Representation.** R\*_H3 = R\*_H2 on all six tasks. So H3 adds capacity only, with no approximation gain: a clean test of the estimation cost of a 4–5× larger class.

**Result: no measurable penalty.**
- H3 learned **the same rule as H2 in 99.1% of paired trials** (100% on M-simple, C-simple and C-complex; lowest 96.8% on C-conj).
- Paired H3 − H2 excess: 0 of 120 (task, m, p) cells has a CI above 0. One cell has a CI below 0, just barely: M-conj, m = 100, p = 0.3 (−0.021 ± 0.021). With 120 cells, one such cell is consistent with chance.
- Mean excess by p (all tasks and m), H1 / H2 / H3 at p = 0.3: 0.045 / 0.060 / 0.059. By m at m = 50: 0.037 / 0.043 / 0.043.
- Only 0.9% of H3's learned rules use 3 conditions (15 of 480 trials at p = 0.3).
- Bound: 0 of 2,400 H3 trials exceed it; the largest ratio of mean excess to bound is 0.135.

**Interpretation (an inference, not a test).** The new 3-atom rules each predict 1 on only 2.8–8.3% (MONK) or 1.6–3.7% (Car) of the domain, so their risk is far from the best rule's. ERM therefore almost never confuses them with the best rule. For example, the number of rules within 0.05 of R\* is the same in H2 and H3 on every task. Estimation cost seems to be driven by how many rules are *near-optimal*, not by |H| itself. The finite-class bound charges ln|H| for every rule equally, which is one reason it is loose. This turns the main study's null result into a sharper statement, but it holds for these classes and tasks only.

### E5. Class-conditional noise (run 2026-12-12; added after the main study)

**Model.** A clean y = 1 is flipped with probability ρ+ and y = 0 with ρ−. Five settings, all with mean rate 0.2: (0.2, 0.2), (0.35, 0.05), (0.05, 0.35), (0.4, 0), (0, 0.4). Six main tasks, H1 and H2, full m grid, 20 replicates: 4,800 runs. Random streams use task-key offset 200. Code: `src/ext_ccn.py`; outputs: `results/extensions/ccn/`, `figures/extensions/ext_ccn_excess.png`. (0.1, 0.3) was avoided: it is an exact tie between the clean optimum and CONST_1 on both complex tasks.

**Theory (Lemma 2, exact).** R̃(h) = πρ+ + (1−π)ρ− + (1−2ρ+)·FN(h) + (1−2ρ−)·FP(h). CCN turns 0-1 loss into a cost-sensitive loss. If R\*_H = 0, the noisy minimizers are exactly the clean-risk-0 rules; if R\*_H > 0 the minimizer can move, and ERM then has a bias that no m removes. Verified against a point-by-point expectation in tests.

**Exact biases (from `population_minimizers.csv`).** Positive only when negatives are flipped more (ρ− ≥ 0.35):

| Task / class | Setting | Noisy minimizer | Bias | Mean excess at m = 400 |
|---|---|---|---|---|
| M-complex / H1, H2 | (0.05, 0.35) | CONST_1 | 1/4 | 0.225 ± 0.036 |
| M-complex / H1, H2 | (0, 0.4) | CONST_1 | 1/4 | 0.250 |
| C-complex / H1, H2 | (0.05, 0.35) | CONST_1 | 2/9 | 0.211 ± 0.023 |
| C-complex / H1, H2 | (0, 0.4) | CONST_1 | 2/9 | 0.222 |
| C-conj / H1 | (0.05, 0.35) | persons=more; safety=high (tied) | 1/9 | 0.100 ± 0.016 |
| C-conj / H1 | (0, 0.4) | same | 1/9 | 0.111 |

Under symmetric (0.2, 0.2) noise these same cells have excess 0.000 at m = 400.

**Other observations.**
- At m = 400 on the complex tasks, ERM learned CONST_1 in 90–100% of trials when ρ− ≥ 0.35.
- Realizable pairs: no bias; mean excess at m = 400 is at most 0.057 (C-simple/H2 at (0.4, 0)) and decreasing in m. Asymmetric noise there only shrinks the noisy gap to the runner-up (0.044 in that case), which slows identification.
- Realized per-class flip rates are within 0.006 of nominal.

**Interpretation.** Under symmetric noise, realizable and agnostic targets differ only in the rate at which excess vanishes. Under asymmetric noise the difference becomes qualitative: agnostic targets can converge to the wrong rule. This is the clearest realizable-vs-agnostic contrast in the project.

### E6. Greedy CART vs. exact ERM (run 2026-12-12; added after the main study)

**Setup.** One binary feature per atom (17 MONK, 21 Car). T2 = decision trees of depth ≤ 2 over these tests (≤ 83,302 / 155,318 syntactic trees). Exact ERM over T2 by enumeration (root test, then each side independently picks a leaf or one more test; checked against explicit enumeration of every tree in tests). Learners, on the main study's exact samples and RCN labels (paired, checked for all 2,400): ERM-T2, CART-d2 (scikit-learn 1.9.1, Gini, max_depth=2, random_state=0; same class T2), CART-full (no depth limit), and ERM-H2 from the main study. Code: `src/ext_cart.py`; outputs: `results/extensions/cart/`, `figures/extensions/ext_cart_risk.png`.

**R\*_T2** is 0 on every task except M-complex (2/9): T2 contains disjunctions and negated tests, so it represents C-complex, which H2 cannot.

**Optimization gap (CART-d2 training error minus exact minimum over T2).**
- Positive in 33.8% of all trials; 16.7% at p = 0 (all on M-complex) rising to 67.1% at p = 0.3.
- M-complex: positive in 99.2% of trials, including every noise-free one. At m = 400, p = 0, CART-d2's clean risk is 0.250 vs. 0.222 for ERM-T2 (+0.028 in every replicate): a persistent optimization error on the XOR-like MONK-1 concept.
- Mean gap when positive: 0.026 (max cell mean 0.084).

**Clean risk, CART-d2 − ERM-T2 (paired).** 16 of 120 cells significantly positive (all M-complex), 8 significantly negative (e.g. C-simple m = 400, p = 0.3: −0.067 ± 0.025; M-simple m = 100, p = 0.2: −0.078 ± 0.034). Failing to fit noisy labels exactly sometimes acts like regularization.

**CART-full** nearly interpolates the noisy sample (96 leaves on average at m = 400). Its clean risk at m = 400 is 0.006, 0.062, 0.111, 0.206, 0.305 for p = 0, .05, .1, .2, .3, roughly p.

**T2 vs. H2.** C-complex, m = 400, p = 0.3: ERM-T2 0.008 vs. ERM-H2 0.222 (approximation gain). C-simple, same cell: ERM-T2 0.073 vs. 0.000 (estimation cost of a much larger class that, unlike H3, contains many rules near the target).

**Interpretation.** Greedy CART's differences from exact ERM are not properties of the class: they combine optimization error (always ≥ 0 on training error) with effects on clean risk of either sign. This quantifies the instructor's original critique and is why the main study uses exact ERM.

### What the extensions add

- **Trends.** The main trends recur on labels the study did not design: excess grows with p and shrinks with m, and a smaller R\* outweighs a larger estimation cost.
- **Class-size penalty.** The penalty for the larger class became measurable only on E1 at p = 0.3. On E1, H2 actually uses its extra rules: mean learned complexity was 1.83, compared with about 1.0 on the complex tasks.
- **Raw class size.** Growing the class 4–5× without lowering R\* (E4, H3) changed almost nothing: H3 picked H2's rule in 99.1% of trials.
- **Asymmetric noise (E5).** Class-conditional noise biases ERM on agnostic targets (up to the full 1/4 or 2/9) but not on realizable ones.
- **Greedy optimization (E6).** CART-d2 misses the empirical optimum in 34% of trials; its clean-risk differences from exact ERM have either sign.
- **Ties.** Near-ties among the best rules (E1/H1, and also M-conj/H1 in the main study) are a second source of excess risk alongside noise and |H|.

## 5. Limitations

- **Synthetic setting.** Labels come from synthetic concepts, the distribution is uniform, and the three concept types are parallel across the two domains.
- **Small classes.** The classes are deliberately small, so the conclusions are about H1, H2 and (E4) H3, not about decision trees or much larger classes.
- **Replicate count.** With 20 replicates, effects of about 0.02 or less are generally not resolvable. Noise is drawn independently for each p, which adds variance to comparisons across p. Input-dependent noise is not studied; class-conditional noise only in E5.
