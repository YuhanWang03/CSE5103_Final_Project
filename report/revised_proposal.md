# Learning under Label Noise: An Empirical Comparison of Realizable and Agnostic Learning Settings

**Group Members:** Yuhan Wang
**Project Type:** An empirical evaluation of some of the methods we discussed in class
**Status:** Revised proposal (revision of the original submission in response to instructor feedback)

---

## 0. Summary of Revisions

The original proposal raised two concerns, and this revision answers each one.

1. **The learning method gave no guarantees.** Greedy decision-tree learners (depth-limited and unrestricted CART) and logistic regression are not guaranteed to be optimal, and they do not have generalization guarantees for the hypothesis class we care about. Conclusions drawn from them would describe the fitting algorithm, not the capacity of the hypothesis class. **Revision:** we replace these methods with **exact empirical risk minimization (ERM) by exhaustive enumeration** over two small, explicitly defined, nested classes of Boolean rules. With this choice, (i) the learned hypothesis is provably a global minimizer of the training error within its class, (ii) finite-class PAC/agnostic generalization bounds apply directly, and (iii) the best achievable risk in each class can be computed exactly.
2. **A single dataset and a single target concept.** **Revision:** the study now uses **two UCI feature domains** (MONK's Problems and Car Evaluation) and **three target concepts per domain**, six tasks in total. Within each domain the target concept is fully representable by both classes, by only the larger class, or by neither.

We considered learning minimum-size consistent decision trees, but rejected it for two reasons. Under label noise a consistent hypothesis often does not exist: the same input can be sampled twice with conflicting labels. When one does exist, consistency forces the learner to fit the noise. Agnostic ERM over a finite class is the appropriate guaranteed alternative in the noisy setting.

## 1. Introduction

Learning from labeled examples is a fundamental problem in machine learning. Chapter 4 introduces the Probably Approximately Correct (PAC) framework, which studies generalization from finite samples when the target concept belongs to a specified hypothesis class (the realizable setting). Chapter 6 extends this to agnostic learning, where the best hypothesis in the class may have positive error. Three distinct sources of error affect a learned classifier:

- **Representation (approximation) error:** the hypothesis class may not contain the target concept.
- **Estimation error:** only a finite sample is available.
- **Label noise:** training labels may be corrupted.

With heuristic learners, a fourth source, **optimization error**, is mixed in with the other three. This project removes optimization error by construction: the learner is exact ERM, so every observed effect can be attributed to the representation, the sample size, or the noise. The goal is to measure these effects separately and jointly, and to interpret them using realizable and agnostic PAC theory.

## 2. Research Questions

- **RQ1 (Noise):** For a fixed hypothesis class, how does independent random classification noise affect the clean excess risk of exact ERM as the training sample size grows?
- **RQ2 (Representation / realizability):** How do the size of the hypothesis class, and whether the target concept lies in it, affect approximation error and learning performance?
- **RQ3 (Generality):** Do the trends predicted by theory recur across different target concepts and across the two feature domains?

## 3. Feature Domains, Distribution, and Target Concepts

### 3.1 Feature domains

| Domain | Source | Attributes (values) | Domain size |
|---|---|---|---|
| MONK | UCI MONK's Problems | $a_1,a_2,a_4 \in \{1,2,3\}$; $a_3,a_6 \in \{1,2\}$; $a_5 \in \{1,2,3,4\}$ | 432 |
| Car | UCI Car Evaluation | buying, maint $\in$ {vhigh, high, med, low}; doors $\in$ {2, 3, 4, 5more}; persons $\in$ {2, 4, more}; lug_boot $\in$ {small, med, big}; safety $\in$ {low, med, high} | 1,728 |

All attributes are treated as categorical. Instance IDs and the original UCI class labels are never used as features. In the main study the UCI data serve as **feature domains**. Binary labels are generated from pre-specified Boolean target concepts and are not presented as UCI ground truth. The full domain will be loaded from the official UCI files and checked for 432 and 1,728 unique combinations.

### 3.2 Distribution and sampling

$D$ is the **uniform distribution over all distinct feature combinations** of a domain. Training examples are drawn i.i.d. **with replacement** from $D$. Because the domain is finite and fully known, the **exact population risk** of any hypothesis can be computed by enumerating the whole domain. This replaces the original 124/308 train/test split and removes test-set sampling error.

### 3.3 Target concepts

| Domain | Task | Target concept $f$ | Expected relation to classes |
|---|---|---|---|
| MONK | M-simple | $a_5 = 1$ | Realizable in $H_1$ and $H_2$ |
| MONK | M-conj | $(a_3 = 1) \land (a_6 = 1)$ | Realizable in $H_2$ only |
| MONK | M-complex | $(a_1 = a_2) \lor (a_5 = 1)$ (original MONK-1 concept) | Not representable in $H_1$ or $H_2$ |
| Car | C-simple | safety = high | Realizable in $H_1$ and $H_2$ |
| Car | C-conj | (safety = high) $\land$ (persons = more) | Realizable in $H_2$ only |
| Car | C-complex | (safety = high) $\lor$ (persons = more) | Not representable in $H_1$ or $H_2$ |

Under $D$, analytic calculation gives the following best-in-class clean risks $(R^*_{H_1}, R^*_{H_2})$:

- M-simple: $(0, 0)$
- M-conj: $(1/4, 0)$
- M-complex: $(1/4, 1/4)$
- C-simple: $(0, 0)$
- C-conj: $(1/9, 0)$
- C-complex: $(2/9, 2/9)$

These values will be **re-verified by exhaustive enumeration** before any experiment is run. For the two complex concepts, the larger class gives no reduction in approximation error. Comparing $H_1$ and $H_2$ on these tasks therefore isolates the estimation cost of a larger class.

## 4. Hypothesis Classes and Learning Algorithm

### 4.1 Hypothesis classes

An atomic condition has the form $a_j = v$ for some value $v$ of attribute $a_j$.

- **$H_1$ (one-condition rules):** the two constant classifiers, plus all classifiers that predict 1 if and only if a single atomic condition holds.
- **$H_2$ (up to two-condition conjunctions):** $H_1$, plus all rules $(a_j = v) \land (a_k = w)$ with $j \neq k$.

Only positive equality atoms, conjunction, and constants are used, so $H_1 \subset H_2$. The class sizes are:

| Domain | $\lvert H_1 \rvert$ | $\lvert H_2 \rvert$ |
|---|---|---|
| MONK | 19 | 138 |
| Car | 23 | 206 |

These counts will be verified in code.

### 4.2 Learner: exact ERM

For each training sample, every hypothesis in the class is evaluated, and the learner returns

$$\hat h = \arg\min_{h \in H} \frac{1}{m} \sum_{i=1}^{m} \mathbf{1}[h(x_i) \neq \tilde y_i].$$

Ties are broken deterministically: fewer conditions first, then lexicographic order of the canonical rule string. Because the search is exhaustive, $\hat h$ is guaranteed to be a **global minimizer of the empirical 0-1 loss** within $H$, even under noisy labels. This guarantees optimality of the empirical objective only. It does not guarantee minimal true risk on a finite sample, and it does not imply that ERM is tractable for arbitrary classes.

## 5. Label Noise Model

We use symmetric random classification noise (RCN). For each sampled training occurrence $i$, the true label is $y_i = f(x_i)$, and the observed label is

$$\tilde y_i = y_i \oplus Z_i, \qquad Z_i \sim \text{Bernoulli}(p),$$

where the $Z_i$ are drawn independently of each other and of the inputs. The noise rates are $p \in \{0, 0.05, 0.10, 0.20, 0.30\}$. Noise is applied only to training labels, and the realized flip fraction is recorded for each trial.

Under this model, every hypothesis satisfies

$$R_p(h) = p + (1-2p)\, R_{\text{clean}}(h).$$

For $p < 1/2$, the hypothesis with the best noisy population risk in $H$ is therefore also the one with the best clean population risk. Noise does not change *which* hypothesis is best. It makes that hypothesis harder to identify from a finite sample. Also, once $p > 0$, zero noisy risk is not attainable even when $f \in H$.

## 6. Experimental Procedure

**Stage 1: Exact class analysis (no sampling).**

1. Load and validate both feature domains.
2. Enumerate $H_1$ and $H_2$, and verify their sizes.
3. For each of the 6 tasks, compute $R^*_{H_1}$ and $R^*_{H_2}$ by exhaustive enumeration.
4. Assert the expected realizability relations. Any discrepancy will be diagnosed and reported, and the target concept will not be silently changed.

**Stage 2: Controlled learning experiments.**

The experimental grid is:

- 6 tasks
- training size $m \in \{50, 100, 200, 400\}$
- noise rate $p \in \{0, 0.05, 0.10, 0.20, 0.30\}$
- 20 independently seeded replicates (global seed 2026; deterministic sub-seeds)
- both classes $H_1$ and $H_2$

For each (task, $m$, replicate), the inputs are sampled once and noise is generated for each $p$. **$H_1$ and $H_2$ are trained on identical inputs and identical noisy labels.** This gives 4,800 exact-ERM runs in total, which is easily feasible on a CPU.

**Validation.** Before results are reported, automated tests will check:

- domain sizes and class counts;
- that ERM matches a brute-force minimum on small fixtures;
- that labels are unchanged when $p = 0$;
- the identity $R_p = p + (1-2p) R_{\text{clean}}$, by exact enumeration;
- that $R^*_{H_2} \le R^*_{H_1}$ and that excess risk is never negative;
- that repeated runs with the same seed are reproducible.

## 7. Evaluation Metrics

- **Noisy training error:** the ERM objective on the corrupted labels.
- **Clean training error:** error on the sampled examples against their true labels (diagnostic only).
- **Clean population risk** $R_{\text{clean}}(\hat h)$: exact error over the full domain under $D$.
- **Best-in-class risk** $R^*_H = \min_{h \in H} R_{\text{clean}}(h)$: the approximation error.
- **Excess risk** $R_{\text{clean}}(\hat h) - R^*_H$: the estimation error, caused by finite samples and noisy labels.
- **Rule complexity:** the number of conditions in $\hat h$, together with tie frequency.

The exact decomposition used in the analysis is

$$R_{\text{clean}}(\hat h) = \underbrace{R^*_H}_{\text{approximation}} + \underbrace{\big[R_{\text{clean}}(\hat h) - R^*_H\big]}_{\text{excess (estimation + noise)}}.$$

Means and standard deviations are taken across the 20 replicates, not across domain points.

**Planned figures:**

1. Excess risk vs. noise rate, with $H_1$ and $H_2$ as separate lines, per task.
2. Excess risk vs. sample size for selected values of $p$.
3. A table of $R^*_H$ and mean excess risk for every task and class.

## 8. Theoretical Framework and Expected Behavior

For a finite class with exact ERM, Hoeffding's inequality and the union bound give, with probability at least $1-\delta$,

$$R_{\text{clean}}(\hat h) - R^*_H \le \frac{1}{1-2p}\sqrt{\frac{2\ln(2|H|/\delta)}{m}}.$$

This bound grows with $\ln |H|$ and with $1/(1-2p)$, and shrinks as $1/\sqrt{m}$. For the sample sizes used here it is expected to be numerically loose or even vacuous. It will therefore be used only as a **qualitative guide**, not as a quantitative prediction, and the study does not claim to empirically confirm a worst-case theorem.

The following are hypotheses to be tested, not results:

1. Excess risk increases with $p$ and decreases with $m$.
2. On conj tasks, $H_2$ removes approximation error that $H_1$ cannot avoid.
3. On complex tasks, where $R^*_{H_1} = R^*_{H_2}$, $H_2$ may show equal or higher excess risk at small $m$ and large $p$, because it is larger.
4. These patterns are similar in the MONK and Car domains.

Any result that contradicts these expectations will be reported as found.

## 9. Scope and Limitations

- The labels are generated from synthetic concepts, and $D$ is uniform. The two domains vary the attribute structure, but not the real-world label distribution.
- The three concept types (single atom, conjunction, disjunction) are structurally parallel across the two domains.
- $H_1$ and $H_2$ are deliberately small, so that exhaustive ERM and exact risk computation are possible. The conclusions concern these classes, not decision trees in general.
- Only symmetric, input-independent noise is studied.

**Optional extensions, if time permits:**

- Repeat the analysis using the original binarized Car labels, as a non-synthetic task.
- Run the analysis on the MONK-3 training set, which contains real label noise. MONK-3's concept is not in $H_2$, so it would be interpreted as an agnostic task.

## 10. Timeline

- **Week 1:** Implement the data loaders, target concepts, and hypothesis enumeration. Complete Stage 1, the exact $R^*_H$ verification, and the unit tests.
- **Week 2:** Implement exact ERM and RCN sampling, run smoke tests, then run the full experimental grid.
- **Week 3:** Aggregate the results, produce figures and tables, compute the theoretical bound, and analyze approximation vs. excess risk.
- **Week 4:** Write the five-page final report and prepare the ten-minute presentation.

## 11. Expected Contribution

This project connects three parts of the course: hypothesis classes as knowledge representations (Chapter 3), PAC learnability (Chapter 4), and agnostic learning (Chapter 6). Because the optimizer is exact and the population risk is computed exactly, the observed behavior can be attributed cleanly to three causes:

- representation limits, through $R^*_H$;
- finite samples and label noise, through excess risk;
- the size of the class, through the $H_1$ vs. $H_2$ comparison when $R^*_{H_1} = R^*_{H_2}$.

The study is meant to illustrate why poor generalization cannot be blamed on noisy data alone, and why a larger hypothesis class is not automatically better at finite sample sizes.

## 12. References

1. Valiant, L. G. (1984). A Theory of the Learnable. *Communications of the ACM*, 27(11), 1134–1142. https://doi.org/10.1145/1968.1972
2. Angluin, D., & Laird, P. (1988). Learning from Noisy Examples. *Machine Learning*, 2, 343–370. https://doi.org/10.1007/BF00116829
3. Thrun, S., et al. (1991). *The MONK's Problems: A Performance Comparison of Different Learning Algorithms*. Carnegie Mellon University, Technical Report CMU-CS-91-197.
4. UCI Machine Learning Repository. MONK's Problems. https://archive.ics.uci.edu/dataset/70/monk+s+problems (https://doi.org/10.24432/C5R30R)
5. UCI Machine Learning Repository. Car Evaluation. https://archive.ics.uci.edu/dataset/19/car+evaluation (https://doi.org/10.24432/C5JP48)
