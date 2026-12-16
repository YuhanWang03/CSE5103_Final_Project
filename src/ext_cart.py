"""Extension E6 (not pre-registered): greedy CART vs. exact ERM over depth-2 trees.

Purpose. The original proposal used CART. The instructor's critique was that greedy tree
induction gives no optimality guarantee. This extension measures that directly.

Features. One binary feature per atom a_j = v (one-hot encoding); MONK has 17, Car 21.

T2 = all decision trees of depth <= 2 whose internal nodes test one atom and whose leaves
predict 0 or 1. Exact ERM over T2 is computed by enumeration: for a root test f, the two
subtrees are independent, so each side takes its best of {leaf, one more test g with two leaves}.
Tie-break: fewer leaves first (a leaf before a split), then the lower atom index; a leaf with
equal counts (or no points) predicts 0.

Learners, all on identical samples and noisy labels:
* ERM-T2   : exact empirical risk minimizer over T2 (optimization error 0 by construction);
* CART-d2  : scikit-learn DecisionTreeClassifier(max_depth=2, criterion="gini", random_state=0),
             i.e. greedy Gini splits over the same feature set and the same class T2;
* CART-full: the same with no depth limit (fully grown, the practitioner default);
* H2 ERM   : read from the main study (results/trials.csv).

Optimization gap = training error of CART-d2 minus training error of ERM-T2 (always >= 0).
Samples and RCN noise use the main study's seed and task keys, so all learners are paired with
the H1/H2 trials of the main study (checked through n_distinct_inputs and realized_flip_rate).

Usage:
    python -m src.ext_cart --seed 2026 --repeats 20
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import TASK_ORDER, _ci, _setup_mpl
from .concepts import TASKS
from .datasets import Domain, load_all
from .experiments import DEFAULT_REPEATS, DEFAULT_SEED, M_GRID, P_GRID, add_rcn_noise, make_rng, sample_indices

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "results" / "trials.csv"
OUT = ROOT / "results" / "extensions" / "cart"
FIG = ROOT / "figures" / "extensions"


def one_hot(d: Domain) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for j, attr in enumerate(d.attributes):
        for v, val in enumerate(d.values[j]):
            cols.append(d.X[:, j] == v)
            names.append(f"{attr}={val}")
    return np.column_stack(cols), names


@dataclass(frozen=True)
class Tree2:
    """Depth <= 2 tree. root None = single leaf. A side is (leaf label,) or (g, label_if_false, label_if_true)."""
    root: int | None
    leaf: int  # used only when root is None
    sides: tuple[tuple, tuple]  # (side where atom is False, side where atom is True)

    def predict(self, A: np.ndarray) -> np.ndarray:
        A = np.asarray(A).astype(bool)
        if self.root is None:
            return np.full(A.shape[0], bool(self.leaf))
        out = np.zeros(A.shape[0], dtype=bool)
        f = A[:, self.root]
        for branch, side in ((~f, self.sides[0]), (f, self.sides[1])):
            if len(side) == 1:
                out[branch] = bool(side[0])
            else:
                g, l0, l1 = side
                out[branch & ~A[:, g]] = bool(l0)
                out[branch & A[:, g]] = bool(l1)
        return out

    def describe(self, names: list[str]) -> str:
        if self.root is None:
            return f"leaf {self.leaf}"
        def s(side):
            return f"{side[0]}" if len(side) == 1 else f"[{names[side[0]]} ? {side[2]} : {side[1]}]"
        return f"{names[self.root]} ? {s(self.sides[1])} : {s(self.sides[0])}"


def _leaf(pos: float, neg: float) -> tuple[float, int]:
    return (neg, 1) if pos > neg else (pos, 0)


def _best_side(A: np.ndarray, y: np.ndarray, w: np.ndarray, mask: np.ndarray) -> tuple[float, tuple]:
    """Best leaf-or-split on the points in mask; weights w (counts of occurrences)."""
    wp, wn = w * (mask & y), w * (mask & ~y)
    best_cost, lab = _leaf(wp.sum(), wn.sum())
    best = (lab,)
    p1, n1 = A.T @ wp, A.T @ wn  # per atom g: weight with g true
    p0, n0 = wp.sum() - p1, wn.sum() - n1
    cost = np.minimum(p1, n1) + np.minimum(p0, n0)
    g = int(np.argmin(cost))
    if cost[g] < best_cost - 1e-12:
        best_cost = float(cost[g])
        best = (g, _leaf(p0[g], n0[g])[1], _leaf(p1[g], n1[g])[1])
    return best_cost, best


def exact_tree2(A: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[Tree2, float]:
    """Exact minimizer of weighted 0-1 error over depth <= 2 trees. Returns (tree, error / total weight)."""
    y = np.asarray(y, dtype=bool)
    Ab = np.asarray(A).astype(bool)
    Af = Ab.astype(float)
    w = np.ones(y.shape[0]) if w is None else np.asarray(w, dtype=float)
    total = w.sum()
    best_cost, lab = _leaf((w * y).sum(), (w * ~y).sum())
    best, best_leaves = Tree2(None, lab, ((), ())), 1
    allm = np.ones(y.shape[0], dtype=bool)
    for f in range(A.shape[1]):
        c0, s0 = _best_side(Af, y, w, allm & ~Ab[:, f])
        c1, s1 = _best_side(Af, y, w, allm & Ab[:, f])
        leaves = (1 if len(s0) == 1 else 2) + (1 if len(s1) == 1 else 2)
        c = c0 + c1
        if c < best_cost - 1e-9 or (abs(c - best_cost) <= 1e-9 and leaves < best_leaves):
            best_cost, best, best_leaves = c, Tree2(f, 0, (s0, s1)), leaves
    return best, float(best_cost / total)


def all_trees2(k: int):
    """Every depth <= 2 tree over k atoms (explicit enumeration; used only in tests)."""
    sides = [(0,), (1,)] + [(g, a, b) for g in range(k) for a in (0, 1) for b in (0, 1)]
    yield Tree2(None, 0, ((), ()))
    yield Tree2(None, 1, ((), ()))
    for f in range(k):
        for s0 in sides:
            for s1 in sides:
                yield Tree2(f, 0, (s0, s1))


def brute_force_tree2(A: np.ndarray, y: np.ndarray) -> float:
    """Reference for tests: minimum training error over all depth <= 2 trees, by explicit enumeration."""
    y = np.asarray(y, dtype=bool)
    return min(float((t.predict(A) != y).mean()) for t in all_trees2(A.shape[1]))


def run(seed: int, repeats: int, domains) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.tree import DecisionTreeClassifier

    rows, rstar_rows = [], []
    for t_idx, t in enumerate(TASKS):
        d = domains[t.dataset]
        A, names = one_hot(d)
        Af = A.astype(float)
        y_dom = t.labels(d)
        tree_star, r_star = exact_tree2(Af, y_dom)
        rstar_rows.append({"task_id": t.task_id, "R_star_T2": r_star, "best_tree": tree_star.describe(names)})
        for m in M_GRID:
            for rep in range(repeats):
                idx = sample_indices(d.size, m, make_rng(seed, (t_idx, m, rep, 0)))
                y_clean = y_dom[idx]
                n_distinct = int(np.unique(idx).size)
                for p_idx, p in enumerate(P_GRID):
                    y_noisy, z = add_rcn_noise(y_clean, p, make_rng(seed, (t_idx, m, rep, 1 + p_idx)))
                    base = {"task_id": t.task_id, "m": m, "p": p, "replicate": rep, "global_seed": seed,
                            "n_distinct_inputs": n_distinct, "realized_flip_rate": float(z.mean())}
                    tree, tr = exact_tree2(Af[idx], y_noisy)
                    pred = tree.predict(A)
                    erm_pop = float((pred != y_dom).mean())
                    rows.append({**base, "learner": "ERM-T2", "train_noisy_risk": tr,
                                 "clean_population_risk": erm_pop, "excess_vs_T2": erm_pop - r_star,
                                 "n_leaves": None, "depth": None, "model": tree.describe(names)})
                    for name, depth in (("CART-d2", 2), ("CART-full", None)):
                        clf = DecisionTreeClassifier(max_depth=depth, criterion="gini", random_state=0)
                        clf.fit(Af[idx], y_noisy)
                        tr_c = float((clf.predict(Af[idx]) != y_noisy).mean())
                        pop_c = float((clf.predict(Af) != y_dom).mean())
                        rows.append({**base, "learner": name, "train_noisy_risk": tr_c,
                                     "clean_population_risk": pop_c, "excess_vs_T2": pop_c - r_star,
                                     "n_leaves": int(clf.get_n_leaves()), "depth": int(clf.get_depth()),
                                     "model": ""})
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=["task_id", "m", "p", "replicate"], columns="learner", values="train_noisy_risk")
    if (w["CART-d2"] < w["ERM-T2"] - 1e-12).any():
        raise AssertionError("CART-d2 beat exact ERM over T2 on training error: bug")
    return df, pd.DataFrame(rstar_rows)


def check_pairing(df: pd.DataFrame, main: pd.DataFrame) -> int:
    key = ["task_id", "m", "p", "replicate"]
    a = df[df.learner == "ERM-T2"].set_index(key)[["n_distinct_inputs", "realized_flip_rate"]].sort_index()
    b = main[main.H == "H2"].set_index(key)[["n_distinct_inputs", "realized_flip_rate"]].sort_index()
    if not (a.index.equals(b.index) and np.allclose(a.values, b.values)):
        raise AssertionError("E6 trials are not paired with the main study")
    return len(a)


def combine(df: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    h = main[main.H.isin(["H1", "H2"])].rename(columns={"H": "learner"})
    h = h.assign(learner="ERM-" + h.learner)[["task_id", "m", "p", "replicate", "learner",
                                               "train_noisy_risk", "clean_population_risk"]]
    return pd.concat([df[["task_id", "m", "p", "replicate", "learner", "train_noisy_risk",
                          "clean_population_risk", "n_leaves"]], h], ignore_index=True)


def summarize(allt: pd.DataFrame) -> pd.DataFrame:
    g = allt.groupby(["task_id", "learner", "m", "p"], sort=False)
    return pd.DataFrame({
        "n_replicates": g.size(),
        "train_noisy_risk_mean": g["train_noisy_risk"].mean(),
        "clean_risk_mean": g["clean_population_risk"].mean(),
        "clean_risk_ci95": g["clean_population_risk"].apply(_ci),
        "n_leaves_mean": g["n_leaves"].mean(),
    }).reset_index()


def opt_gap_table(df: pd.DataFrame) -> pd.DataFrame:
    w = df.pivot_table(index=["task_id", "m", "p", "replicate"], columns="learner",
                       values=["train_noisy_risk", "clean_population_risk"])
    gap = w[("train_noisy_risk", "CART-d2")] - w[("train_noisy_risk", "ERM-T2")]
    dclean = w[("clean_population_risk", "CART-d2")] - w[("clean_population_risk", "ERM-T2")]
    d = pd.DataFrame({"opt_gap": gap, "diff_clean": dclean}).reset_index()
    g = d.groupby(["task_id", "m", "p"], sort=False)
    return pd.DataFrame({
        "n_replicates": g.size(),
        "frac_opt_gap_positive": g["opt_gap"].apply(lambda s: float((s > 1e-12).mean())),
        "mean_opt_gap": g["opt_gap"].mean(),
        "mean_diff_clean_CARTd2_minus_ERMT2": g["diff_clean"].mean(),
        "ci95_diff_clean": g["diff_clean"].apply(_ci),
    }).reset_index()


def fig_cart(summ: pd.DataFrame, path: Path, n: int, seed: int, m_main: int = 100) -> None:
    plt = _setup_mpl()
    style = {"ERM-H2": dict(color="#d62728", marker="s", ls="-"),
             "ERM-T2": dict(color="#2a9d4b", marker="^", ls="-"),
             "CART-d2": dict(color="#9467bd", marker="v", ls="--"),
             "CART-full": dict(color="0.35", marker="x", ls=":")}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, task in zip(axes.flat, TASK_ORDER):
        for lr, st in style.items():
            s = summ[(summ.task_id == task) & (summ.learner == lr) & (summ.m == m_main)].sort_values("p")
            ax.errorbar(s.p * 100, s.clean_risk_mean, yerr=s.clean_risk_ci95, lw=1.2, ms=4, capsize=2,
                        label=lr, **st)
        ax.set_title(task)
        ax.set_xlabel("label-noise rate p (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("clean population risk")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"E6: exact ERM vs. greedy CART on identical samples (m = {m_main}; mean ± 95% CI, "
                 f"n = {n}, seed {seed})", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    domains = load_all()
    t0 = time.perf_counter()
    df, rstar = run(args.seed, args.repeats, domains)
    runtime = time.perf_counter() - t0
    df.to_csv(OUT / "trials.csv", index=False)
    rstar.to_csv(OUT / "best_in_T2.csv", index=False)
    main_trials = pd.read_csv(MAIN)
    n_checked = check_pairing(df, main_trials) if args.repeats == int(main_trials.replicate.max()) + 1 else 0
    summ = summarize(combine(df, main_trials))
    summ.to_csv(OUT / "summary.csv", index=False)
    gaps = opt_gap_table(df)
    gaps.to_csv(OUT / "optimization_gap.csv", index=False)
    fig_cart(summ, FIG / "ext_cart_risk.png", int(summ.n_replicates.min()), args.seed)
    import sklearn
    (OUT / "run_info.json").write_text(json.dumps({
        "run_date": date.today().isoformat(), "global_seed": args.seed, "repeats": args.repeats,
        "task_key_offset": 0, "m_grid": list(M_GRID), "p_grid": list(P_GRID),
        "scikit_learn": sklearn.__version__, "n_trial_rows": len(df), "paired_trials_checked": n_checked,
        "runtime_seconds": round(runtime, 3),
    }, indent=2))
    pd.set_option("display.width", 220)
    print(rstar.to_string(index=False))
    print(f"\n{len(df)} rows (runtime {runtime:.1f}s); pairing checked on {n_checked} -> {OUT}")


if __name__ == "__main__":
    main()
