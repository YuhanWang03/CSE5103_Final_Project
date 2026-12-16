"""Extension E5 (not pre-registered): class-conditional label noise (CCN).

Noise model. A clean label y = 1 is flipped with probability rho_pos, a clean label y = 0 with
probability rho_neg, independently for each sampled occurrence. RCN is the case rho_pos = rho_neg.

Exact noisy risk (Lemma 2 in the report). With FN(h) = P(h(x)=0, y=1) and FP(h) = P(h(x)=1, y=0)
under the clean labels and pi = P(y = 1),

    R_noisy(h) = pi*rho_pos + (1-pi)*rho_neg + (1-2*rho_pos) FN(h) + (1-2*rho_neg) FP(h).

So CCN turns the 0-1 loss into a cost-sensitive loss. If R*_H = 0 the noisy minimizers are still
exactly the clean-risk-0 rules (for rho_pos, rho_neg < 1/2). If R*_H > 0 the noisy minimizer can
be a different rule, and then ERM has a bias that no sample size removes:

    bias = R(h_noisy*) - R*_H,  h_noisy* = argmin_H R_noisy.

Grid. The six main tasks, H1 and H2, m in {50, 100, 200, 400}, 20 replicates, and five noise
settings that all have mean rate 0.2 (one symmetric reference and four asymmetric ones).
Random streams use task keys offset by 200 (disjoint from every other run).

Usage:
    python -m src.ext_ccn --seed 2026 --repeats 20
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import TASK_ORDER, _ci, _setup_mpl
from .concepts import TASKS
from .datasets import load_all
from .exact_erm import exact_erm
from .experiments import CLASSES, DEFAULT_REPEATS, DEFAULT_SEED, M_GRID, make_rng, sample_indices
from .hypotheses import HypothesisClass, build_class

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions" / "ccn"
FIG = ROOT / "figures" / "extensions"
TASK_KEY_OFFSET = 200
# (rho_pos, rho_neg); every setting has mean flip rate 0.2. (0.1, 0.3) is avoided on purpose:
# it is an exact tie between the clean optimum and CONST_1 on both complex tasks.
SETTINGS = ((0.2, 0.2), (0.35, 0.05), (0.05, 0.35), (0.4, 0.0), (0.0, 0.4))


def add_ccn_noise(y: np.ndarray, rho_pos: float, rho_neg: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Flip y=1 with prob. rho_pos and y=0 with prob. rho_neg, independently per occurrence."""
    if not (0 <= rho_pos < 0.5 and 0 <= rho_neg < 0.5):
        raise ValueError("noise rates must lie in [0, 0.5)")
    y = np.asarray(y, dtype=bool)
    u = rng.random(y.shape[0])
    z = np.where(y, u < rho_pos, u < rho_neg)
    return np.logical_xor(y, z), z


def fn_fp(hc: HypothesisClass, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact FN and FP rates of every rule under the uniform distribution on the domain."""
    return (~hc.P & y[None, :]).mean(axis=1), (hc.P & ~y[None, :]).mean(axis=1)


def noisy_risks(hc: HypothesisClass, y: np.ndarray, rho_pos: float, rho_neg: float) -> np.ndarray:
    """Lemma 2: exact noisy-label risk of every rule."""
    fn, fp = fn_fp(hc, y)
    pi = float(y.mean())
    return pi * rho_pos + (1 - pi) * rho_neg + (1 - 2 * rho_pos) * fn + (1 - 2 * rho_neg) * fp


def noisy_risks_direct(hc: HypothesisClass, y: np.ndarray, rho_pos: float, rho_neg: float) -> np.ndarray:
    """Reference implementation used in tests: average of P(h(x) != y_tilde) point by point."""
    flip = np.where(y, rho_pos, rho_neg)[None, :]
    return np.where(hc.P == y[None, :], flip, 1 - flip).mean(axis=1)


def population_table(domains, classes) -> pd.DataFrame:
    rows = []
    for t in TASKS:
        y = t.labels(domains[t.dataset])
        for h in CLASSES:
            hc = classes[t.dataset][h]
            clean = hc.population_risks(y)
            r_star = float(clean.min())
            for rp, rn in SETTINGS:
                nr = noisy_risks(hc, y, rp, rn)
                mins = np.flatnonzero(np.isclose(nr, nr.min(), rtol=0, atol=1e-12))
                rows.append({
                    "task_id": t.task_id, "H": h, "rho_pos": rp, "rho_neg": rn,
                    "clean_best_in_class_risk": r_star,
                    "noisy_minimizers": " | ".join(hc.rules[i].text for i in mins),
                    "n_noisy_minimizers": len(mins),
                    "bias_min": float(clean[mins].min() - r_star),
                    "bias_max": float(clean[mins].max() - r_star),
                    "noisy_gap_to_runner_up": float(np.sort(np.unique(np.round(nr, 12)))[1] - nr.min())
                    if np.unique(np.round(nr, 12)).size > 1 else float("nan"),
                })
    return pd.DataFrame(rows)


def run(seed: int, repeats: int, domains, classes) -> pd.DataFrame:
    rows = []
    for pos, t in enumerate(TASKS):
        t_idx = TASK_KEY_OFFSET + pos
        d = domains[t.dataset]
        y_dom = t.labels(d)
        clean = {h: classes[t.dataset][h].population_risks(y_dom) for h in CLASSES}
        for m in M_GRID:
            for rep in range(repeats):
                idx = sample_indices(d.size, m, make_rng(seed, (t_idx, m, rep, 0)))
                y_clean = y_dom[idx]
                for s_idx, (rp, rn) in enumerate(SETTINGS):
                    y_noisy, z = add_ccn_noise(y_clean, rp, rn, make_rng(seed, (t_idx, m, rep, 1 + s_idx)))
                    for h in CLASSES:
                        hc = classes[t.dataset][h]
                        res = exact_erm(hc.P[:, idx], y_noisy)
                        rows.append({
                            "task_id": t.task_id, "H": h, "m": m, "rho_pos": rp, "rho_neg": rn,
                            "replicate": rep, "global_seed": seed,
                            "flip_rate_pos": float(z[y_clean].mean()) if y_clean.any() else float("nan"),
                            "flip_rate_neg": float(z[~y_clean].mean()) if (~y_clean).any() else float("nan"),
                            "train_noisy_risk": res.train_risk,
                            "clean_population_risk": float(clean[h][res.index]),
                            "best_in_class_risk": float(clean[h].min()),
                            "excess_risk": float(clean[h][res.index] - clean[h].min()),
                            "learned_rule": hc.rules[res.index].text,
                            "n_empirical_ties": res.n_ties,
                        })
    return pd.DataFrame(rows)


def aggregate(trials: pd.DataFrame) -> pd.DataFrame:
    g = trials.groupby(["task_id", "H", "rho_pos", "rho_neg", "m"], sort=False)
    return pd.DataFrame({
        "n_replicates": g.size(),
        "excess_risk_mean": g["excess_risk"].mean(),
        "excess_risk_ci95": g["excess_risk"].apply(_ci),
        "clean_population_risk_mean": g["clean_population_risk"].mean(),
        "flip_rate_pos_mean": g["flip_rate_pos"].mean(),
        "flip_rate_neg_mean": g["flip_rate_neg"].mean(),
    }).reset_index()


def fig_ccn(agg: pd.DataFrame, pop: pd.DataFrame, path: Path, n: int, seed: int) -> None:
    plt = _setup_mpl()
    colors = {(0.2, 0.2): "0.35", (0.35, 0.05): "#1f77b4", (0.4, 0.0): "#17becf",
              (0.05, 0.35): "#d62728", (0.0, 0.4): "#ff7f0e"}
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.3))
    for ax, task in zip(axes.flat, TASK_ORDER):
        for (rp, rn), c in colors.items():
            for h, ls in (("H1", "--"), ("H2", "-")):
                s = agg[(agg.task_id == task) & (agg.H == h) & np.isclose(agg.rho_pos, rp)
                        & np.isclose(agg.rho_neg, rn)].sort_values("m")
                ax.errorbar(s.m, s.excess_risk_mean, yerr=s.excess_risk_ci95, color=c, ls=ls, lw=1.1, ms=3,
                            marker="o" if h == "H1" else "s", capsize=2,
                            label=f"{h}, ρ+={rp:g}, ρ−={rn:g}" if task == "M-complex" else None)
        b = pop[(pop.task_id == task)].bias_max.max()
        if b > 0:
            ax.axhline(b, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(M_GRID)
        ax.set_xticklabels([str(v) for v in M_GRID])
        ax.minorticks_off()
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title(task)
        ax.set_xlabel("training sample size m (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("clean excess risk")
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.suptitle(f"E5: class-conditional noise (mean ± 95% CI, n = {n}, seed {seed}; dashed H1, solid H2; "
                 f"dotted = largest asymptotic bias)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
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
    classes = {n: {h: build_class(d, h) for h in CLASSES} for n, d in domains.items()}
    pop = population_table(domains, classes)
    pop.to_csv(OUT / "population_minimizers.csv", index=False)
    t0 = time.perf_counter()
    trials = run(args.seed, args.repeats, domains, classes)
    runtime = time.perf_counter() - t0
    trials.to_csv(OUT / "trials.csv", index=False)
    agg = aggregate(trials)
    agg.to_csv(OUT / "aggregates.csv", index=False)
    fig_ccn(agg, pop, FIG / "ext_ccn_excess.png", int(agg.n_replicates.min()), args.seed)
    (OUT / "run_info.json").write_text(json.dumps({
        "run_date": date.today().isoformat(), "global_seed": args.seed, "repeats": args.repeats,
        "task_key_offset": TASK_KEY_OFFSET, "settings_rho_pos_rho_neg": [list(s) for s in SETTINGS],
        "m_grid": list(M_GRID), "n_trial_rows": len(trials), "grid_runtime_seconds": round(runtime, 3),
    }, indent=2))
    pd.set_option("display.width", 220)
    print(pop.drop(columns=["noisy_minimizers"]).to_string(index=False))
    print(f"\n{len(trials)} CCN trials (runtime {runtime:.2f}s) -> {OUT}")


if __name__ == "__main__":
    main()
