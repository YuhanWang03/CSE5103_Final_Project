# 10-Minute Presentation Outline

**Plan:** 9 slides, about 9:45 of talking plus a 15-second buffer, followed by live Q&A. (Updated 2026-12-12 for extensions E4–E6; timings below are the new ones.)

**Sources:** every number comes from `findings.md`, `results/*.csv`, and `results/extensions/*.csv` (run of 2026-12-11, seed 2026, n = 20 replicates per cell).

---

### Slide 1 — Title (0:20)

- **Title:** Learning under Label Noise: Realizable vs. Agnostic Settings with Exact ERM
- **Subtitle:** Yuhan Wang, CSE 5103
- **Say this:** "I'll separate three sources of error: representation, finite samples, and label noise."

### Slide 2 — Problem and what changed since the proposal (0:55)

- A learned model's error mixes:
  - representation (approximation),
  - estimation (finite samples),
  - label noise,
  - and, with greedy trees, optimization.
- **Original proposal:** CART trees and logistic regression on MONK-1.
- **Instructor's critique:**
  - These methods have no optimality guarantee, so the results say little about the class itself.
  - One dataset and one concept are too few.
- **Fix:**
  - Exact ERM over finite rule classes, which gives a guaranteed empirical optimum.
  - 6 concepts in 2 domains.
- **Visual:** a two-column "before → after" table.
- **E6 line (new):** on the same samples, depth-2 CART misses the training-error optimum over depth-2 trees in 34% of trials (every noise-free M-complex trial). This answers the critique with data.

### Slide 3 — Setting (1:05)

- **Domain.** Uniform distribution D over the full domain: MONK has 432 points, Car has 1,728. Because the domain is finite, risk is computed exactly by enumeration.
- **Classes:**
  - H1: constants and single atoms `a_j = v` (19 / 23 rules).
  - H2: H1 plus conjunctions of two atoms (138 / 206 rules).
- **Noise.** RCN: ỹ = y ⊕ Bernoulli(p).
- **Key identity:** R_p(h) = p + (1−2p) R(h). Noise does **not** change which h is best; it only makes that h harder to find from samples.
- **Visual:** the identity in a box, plus a tiny diagram of H1 ⊂ H2.

### Slide 4 — Design: six tasks with exact R\* (1:05)

- Show Table 1 (task, concept, R\*_H1, R\*_H2).
- What each task type is for:
  - **simple** tasks are realizable controls;
  - **conjunction** tasks (M-conj, C-conj) test whether representation helps;
  - **complex** tasks have R\*_H1 = R\*_H2, so they isolate the cost of a larger class.
- **Grid:** m ∈ {50…400} × p ∈ {0…0.3} × 20 replicates, giving 4,800 ERM runs. H1 and H2 always see the same data.
- **Validation in one line:** 96 tests, and reruns are byte-identical.
- **Extensions:** "I also ran two label sets I didn't design; those come on slide 7."

### Slide 5 — Result 1: noise and sample size (1:30)

- **Figure:** `fig2_excess_vs_m.png`. Point to one panel, for example M-conj.
- Mean excess by p (0 → 0.3): 0.002, 0.002, 0.004, 0.015, 0.052. It stays flat, then rises steeply.
- Mean excess by m (50 → 400): 0.040, 0.015, 0.004, 0.001. More data largely removes the noise effect.
- **Takeaway:** noise acts through finite-sample identification. The direction matches the 1/(1−2p) and 1/√m factors in the bound.

### Slide 6 — Result 2: representation vs. estimation (1:35)

- **Figure:** `fig3_risk_decomposition.png`. The dotted line is R\*_H; the gap above it is the excess risk.
- **Conj tasks.** H2 has lower total risk in every (m, p) cell; the mean paired gap is between −0.065 and −0.260.
- **The punchline case** (M-conj, m = 100, p = 0.3):

  | | H1 | H2 |
  |---|---|---|
  | excess | 0.050 | 0.172 |
  | total risk | 0.300 | 0.172 |

  H2 pays more for estimation but still wins on total risk.
- **Lesson:** "a bigger class is better or worse" is meaningless until approximation and estimation are separated.

### Slide 7 — Result 3: generality, including labels I didn't design (1:35)

- **What recurs across MONK and Car:** the sharp rise at p = 0.3, decay with m, and H2's win on the conj tasks.
- **Negative result:** on the complex tasks there is **no** measurable penalty for H2's larger size. All paired CIs include 0, and the sign is inconsistent.
  - **Why:** H2 almost always picks a single atom anyway (mean complexity about 1.0).
  - **E4 confirms it (+15 s):** H3 = H2 + 3-atom conjunctions (577 / 1,053 rules, same R\* on every task) learned H2's rule in 99.1% of paired trials; no cell shows a penalty. What matters is the number of near-optimal rules, not raw |H|.
- **Original Car labels (E1; not pre-registered):**
  - R\* is 0.287 for H1 and 0.230 for H2.
  - **This is the only place the class-size penalty becomes measurable:** at p = 0.3, H2's excess is higher by 0.023–0.033 for m ≤ 200, with CIs excluding 0.
  - **H2 still wins on total risk in all 20 cells.** This is the same lesson as slide 6, now on labels I didn't choose.
- **MONK-3 (E2, E3):** removed from the slide to save time; answer prepared as Q5.
- **Visual:** `figures/extensions/ext_excess.png`, top row only (Car-orig).

### Slide 8 — Extension E5: asymmetric noise biases agnostic targets (1:05)

- **Identity (Lemma 2):** R̃(h) = c + (1−2ρ+)·FN(h) + (1−2ρ−)·FP(h). CCN reweights false negatives vs. false positives.
- **Realizable:** best rule unchanged (both error types are 0). **Agnostic:** the best noisy rule can be a different rule.
- **Table (ρ+ = 0, ρ− = 0.4, m = 400):** M-complex → constant 1, excess 0.250 (= bias 1/4); C-complex → constant 1, 0.222 (= 2/9); C-conj/H1 → a worse single atom, 0.111 (= 1/9). Symmetric noise with the same mean rate: 0.000 in all three. Realizable pairs: ≤ 0.033 and still falling.
- **Say this:** "Under asymmetric noise, realizable vs. agnostic decides whether ERM is consistent at all."

### Slide 9 — Bound, conclusions, and limitations (0:55)

- **Bound (one line):** 0 of 4,800 violations, but the observed mean excess is at most 17% of the bound, and the bound is above 1 (uninformative) in 7 of 80 configurations. It illustrates the theory; the data do not confirm it.

- **RQ1:** label noise increases clean excess risk mainly when p ≥ 0.2, and larger samples undo most of that increase.
- **RQ2:** R\*_H, the representation floor, dominated the H1 vs. H2 comparison. The estimation cost of a larger class was visible on M-conj but not on the complex tasks.
- **RQ3:** the main trends hold in both domains, and on the original Car labels. Asymmetric noise (E5) biases agnostic targets, never realizable ones.
- **Limitations:** synthetic concepts and a uniform D; small classes; 20 replicates.
- **Closing line:** "Poor generalization can't be blamed on noisy data alone. Measure the representation floor first."

**Total:** 0:20 + 0:55 + 1:05 + 1:05 + 1:30 + 1:35 + 1:35 + 1:05 + 0:55 = 9:45, leaving about 0:15 of buffer.

**If you run long:** shorten slide 4 to the table and one sentence; the grid details are in the report.

---

## Likely Q&A (prepared answers)

**Q1. Exact ERM is optimal. Why is its risk not zero on the realizable tasks?**
ERM is optimal for the *empirical* objective. With a finite sample, several rules can fit the noisy sample as well as or better than the target does. Example: M-conj/H2, m = 100, p = 0.3 has mean excess 0.172. Optimization is guaranteed; generalization is not. Generalization comes only from the finite-class bound.

**Q2. Is this setting realizable or agnostic?**
That depends on the clean target relative to H: realizable iff R\*_H = 0. M-conj is realizable in H2 but agnostic in H1. With p > 0, the *noisy* distribution is never realizable, because the minimum noisy risk is p. Training on noisy data does not by itself make an algorithm "agnostic".

**Q3. Why not minimum-size consistent decision trees, as the instructor suggested?**
Under label noise a consistent hypothesis may not exist: the same x can be sampled twice with different labels. When one does exist, consistency forces the learner to fit the noise. Agnostic ERM over a finite class is the guaranteed alternative in the noisy setting, and it also lets R\*_H be computed exactly.

**Q4. Why a uniform distribution over the full domain instead of a train/test split?**
Because the domain is finite, the population risk under D can be computed *exactly*, so there is no test-set sampling error. This is exact risk under the chosen D, not an independent test set. The choice of D is a modeling assumption; Limitations covers it.

**Q5. Aren't the labels synthetic? Does this generalize to real data?**
The main labels are synthetic by design: that is what makes R\*_H known. I also ran label sets I did not design:

- **Original Car labels (E1).** The same trends hold. H2's total risk is lower in all 20 cells, even though H2 pays a measurable estimation cost at p = 0.3.
- **MONK-3 concept (E2).** It behaves like the complex tasks.
- **Official MONK-3 training set (E3).** It has 4.9% real label noise. ERM learns `a2=2` with or without the noise, with excess 0. That is a single sample, so I treat it as an anecdote.

The distribution is still uniform over the domain, so the result is not "real-world" in every sense.

**Q6. Why didn't the larger class hurt on the complex tasks?**
ERM in H2 nearly always selected single-atom rules, the same ones H1 can express, because the extra conjunctions rarely minimized empirical error. The ln|H| term in the bound grows slowly: ln 138 ≈ 4.9 vs. ln 19 ≈ 2.9. At 20 replicates, effects of about 0.02 cannot be resolved. I tested this further with E4: H3 adds all 3-atom conjunctions (577 / 1,053 rules) with the same R\*, and on identical samples it learned H2's rule in 99.1% of trials. The new rules each cover only 1.6–8.3% of the domain, so they are never close to optimal, and the number of rules within 0.05 of R\* is the same in H2 and H3. Estimation cost seems to track near-optimal competitors, not |H|; the bound's ln|H| ignores this. Still a result for these classes only.

**Q7. How tight is the bound, and why show it?**
It is not tight. Observed mean excess is at most 17% of the bound, and the bound exceeds 1 in 7 of 80 configurations. It is shown to explain the *direction* of the effects (larger p and |H| hurt, larger m helps), not to predict values.

**Q8. Why does noise matter so little until p = 0.2?**
By the identity R_p(h) = p + (1−2p)R(h), the noisy-risk gap between the best rule and any worse rule is (1−2p) times the clean gap. For small p that gap barely shrinks, so a sample of size m still identifies the best rule. At p = 0.3 the gap shrinks to 0.4× the clean gap, and identification errors appear.

**Q9. How did you handle ties?**
Ties are broken deterministically: fewer conditions first, then the lexicographically smaller canonical rule string. 4.9% of trials had more than one empirical minimizer, rising to 12.4% at p = 0.3. For M-conj/H1, three rules attain R\* = 1/4, so any of them gives zero excess. The report flags this.

**Q10. Is the code reproducible and checked?**
Yes. There are 96 automated tests: domain sizes, class counts, exact R\* values, ERM against a brute-force reference, flip rates, the R_p identity, and identical CSVs on rerun with seed 2026.

**Q11. Is noise generated independently for each p? Does that matter?**
Yes, it is drawn independently for each p. Comparisons across p therefore carry extra variance, but comparisons between H1 and H2 within a cell are exactly paired. Coupled noise would be a variance-reduction option.

**Q12. On the original Car labels, H1 still has excess risk at m = 400 with no noise. Why?**
H1's best rule (`safety=high`, 0.287) and its runner-up (`CONST_0`, 0.300) are only 0.013 apart, so a sample often cannot tell them apart. ERM picked `CONST_0` in 81 of 400 trials. A small gap between the best and next-best rule slows identification independently of p and |H|. The finite-class bound ignores this gap, which is one reason it is loose.

**Q13. Were the extensions planned in advance?**
No. They were run after the main study and are labeled as not pre-registered. They use the same grid with random streams kept separate from the main study's, and they did not change any main-study result (verified by file hash).

**Q14. Does exact ERM scale?**
Not in general. Enumeration works here because |H| ≤ 206. ERM is computationally hard for many richer classes. That is why the study is restricted to small classes, and why its conclusions are about H1 and H2.

**Q15. Why does class-conditional noise bias ERM, when symmetric noise does not?** (E5)
By Lemma 2 the noisy risk is a constant plus (1−2ρ+)·FN + (1−2ρ−)·FP. With ρ+ = ρ− the weights are equal, so the ranking of rules is the clean ranking (Lemma 1). With ρ− > ρ+, false positives become cheaper, and on an agnostic task a rule that predicts 1 more often can win. If R\* = 0 the target has FN = FP = 0 and still wins. At (ρ+, ρ−) = (0, 0.4), ERM converges to the constant 1 on both complex tasks: excess 0.250 and 0.222 at m = 400, exactly the population bias. Correcting this needs known noise rates (e.g. loss reweighting), which is outside this study.

**Q16. You dropped CART. How much does greedy optimization actually matter?** (E6)
On the main study's exact samples, I compared depth-2 CART with exact ERM over all depth-≤2 trees (same class). CART missed the minimum training error in 33.8% of trials: 16.7% at p = 0 (all on M-complex, the XOR-like MONK-1 concept) rising to 67.1% at p = 0.3. On M-complex, CART is 0.028 worse in clean risk at m = 400 even without noise. At high noise CART's misfit sometimes *lowers* clean risk (C-simple, m = 400, p = 0.3: −0.067 ± 0.025), acting like regularization. So CART's differences from exact ERM have either sign and are not a property of the class. Fully grown CART interpolates the noise: clean risk ≈ p at m = 400.

**Q17. Did the larger class H3 change anything?** (E4)
No. H3 (577 / 1,053 rules, same R\* as H2) learned H2's rule in 99.1% of paired trials, and no cell showed a penalty. The new 3-atom rules cover only 1.6–8.3% of the domain, so none is near-optimal. Estimation cost seems to depend on how many rules are close to the best one, not on |H|.
