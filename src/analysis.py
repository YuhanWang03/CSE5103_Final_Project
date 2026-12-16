"""Aggregate saved trial CSVs into tables and figures.

Usage:
    python -m src.analysis                    # reads results/trials.csv
    python -m src.analysis --results results/smoke --figures figures/smoke

All statistics are taken across independent replicates (n per cell, read from the data),
never across domain points. Error bars are 95% t-intervals of the replicate mean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KEY = ["dataset", "task_id", "H", "m", "p"]
TASK_ORDER = ["M-simple", "M-conj", "M-complex", "C-simple", "C-conj", "C-complex"]
H_STYLE = {"H1": dict(color="#1f77b4", marker="o"), "H2": dict(color="#d62728", marker="s")}
DELTA = 0.05


def finite_class_bound(h_size: int, m: int, p: float, delta: float = DELTA) -> float:
    """Hoeffding + union bound on clean excess risk of exact ERM over a finite class under RCN.

    With probability >= 1 - delta:
        R_clean(h_hat) - min_H R_clean <= sqrt(2 ln(2|H|/delta) / m) / (1 - 2p).
    Natural log. Conservative and possibly > 1 (vacuous).
    """
    return float(np.sqrt(2.0 * np.log(2.0 * h_size / delta) / m) / (1.0 - 2.0 * p))


def _t975(n: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except ImportError:  # normal approximation fallback
        return 1.96


def _ci(series: pd.Series) -> float:
    n = series.size
    return _t975(n) * series.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")


def aggregate(trials: pd.DataFrame) -> pd.DataFrame:
    metrics = ["excess_risk", "clean_population_risk", "train_noisy_risk", "train_clean_risk",
               "realized_flip_rate", "learned_rule_complexity", "n_empirical_ties"]
    g = trials.groupby(KEY, sort=False)
    out = g[["H_size", "best_in_class_risk"]].first()
    out["n_replicates"] = g.size()
    for col in metrics:
        out[f"{col}_mean"] = g[col].mean()
        out[f"{col}_std"] = g[col].std(ddof=1)
    out["excess_risk_ci95"] = g["excess_risk"].apply(_ci)
    out["clean_population_risk_ci95"] = g["clean_population_risk"].apply(_ci)
    out["frac_excess_zero"] = g["excess_risk"].apply(lambda s: float((s.abs() < 1e-12).mean()))
    out["frac_ties_gt1"] = g["n_empirical_ties"].apply(lambda s: float((s > 1).mean()))
    out["bound_delta_0.05"] = [finite_class_bound(int(hs), int(m), float(p))
                               for hs, (_, _, _, m, p) in zip(out["H_size"], out.index)]
    return out.reset_index()


def paired_differences(trials: pd.DataFrame) -> pd.DataFrame:
    """H2 minus H1 on identical trials (same inputs and noisy labels)."""
    idx = ["dataset", "task_id", "m", "p", "replicate"]
    wide = trials.pivot_table(index=idx, columns="H", values=["clean_population_risk", "excess_risk"])
    d = pd.DataFrame({
        "diff_clean_risk": wide[("clean_population_risk", "H2")] - wide[("clean_population_risk", "H1")],
        "diff_excess": wide[("excess_risk", "H2")] - wide[("excess_risk", "H1")],
    }).reset_index()
    g = d.groupby(["dataset", "task_id", "m", "p"], sort=False)
    out = pd.DataFrame({
        "n_replicates": g.size(),
        "mean_diff_clean_risk_H2_minus_H1": g["diff_clean_risk"].mean(),
        "ci95_diff_clean_risk": g["diff_clean_risk"].apply(_ci),
        "mean_diff_excess_H2_minus_H1": g["diff_excess"].mean(),
        "ci95_diff_excess": g["diff_excess"].apply(_ci),
        "frac_H2_clean_risk_lower": g["diff_clean_risk"].apply(lambda s: float((s < -1e-12).mean())),
        "frac_H2_clean_risk_higher": g["diff_clean_risk"].apply(lambda s: float((s > 1e-12).mean())),
    })
    return out.reset_index()


def bounds_table(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, h), hs in trials.groupby(["dataset", "H"])["H_size"].first().items():
        for m in sorted(trials["m"].unique()):
            for p in sorted(trials["p"].unique()):
                rows.append({"dataset": ds, "H": h, "H_size": int(hs), "m": int(m), "p": float(p),
                             "delta": DELTA, "bound": finite_class_bound(int(hs), int(m), float(p))})
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def decomposition_markdown(agg: pd.DataFrame, bic: pd.DataFrame) -> str:
    """Approximation (R*_H) vs observed excess risk, at the corners of the (m, p) grid."""
    ms, ps = sorted(agg["m"].unique()), sorted(agg["p"].unique())
    corners = [(ms[0], ps[0]), (ms[0], ps[-1]), (ms[-1], ps[0]), (ms[-1], ps[-1])]
    rows = []
    for task in [t for t in TASK_ORDER if t in set(agg["task_id"])]:
        for h in ("H1", "H2"):
            b = bic[(bic.task_id == task) & (bic.H == h)].iloc[0]
            row = {"task": task, "H": h, "|H|": int(b.H_size), "R*_H": b.best_in_class_risk_fraction}
            for m, p in corners:
                a = agg[(agg.task_id == task) & (agg.H == h) & (agg.m == m) & (agg.p == p)].iloc[0]
                row[f"excess m={m},p={p:g}"] = f"{a.excess_risk_mean:.3f} ± {a.excess_risk_ci95:.3f}"
            rows.append(row)
    n = int(agg["n_replicates"].iloc[0])
    return ("Approximation error R*_H (exact) and mean clean excess risk of exact ERM "
            f"(± 95% t-interval, n = {n} replicates per cell).\n\n" + _md_table(pd.DataFrame(rows)) + "\n")


# ---------------------------------------------------------------- figures

def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "figure.dpi": 100})
    return plt


def _panel_grid(plt, tasks):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    return fig, dict(zip(tasks, axes.ravel()))


def _rstar_label(bic, task):
    r = bic[bic.task_id == task].set_index("H")["best_in_class_risk_fraction"]
    return f"R*: H1={r['H1']}, H2={r['H2']}"


def fig_excess_vs_noise(agg, bic, m, path, n, seed):
    plt = _setup_mpl()
    tasks = [t for t in TASK_ORDER if t in set(agg.task_id)]
    fig, ax_of = _panel_grid(plt, tasks)
    for task, ax in ax_of.items():
        for h in ("H1", "H2"):
            s = agg[(agg.task_id == task) & (agg.H == h) & (agg.m == m)].sort_values("p")
            ax.errorbar(s.p * 100, s.excess_risk_mean, yerr=s.excess_risk_ci95, capsize=2.5, lw=1.4,
                        ms=4, label=f"{h} (|H|={int(s.H_size.iloc[0])})", **H_STYLE[h])
        ax.set_title(f"{task}\n{_rstar_label(bic, task)}")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
    for ax in list(ax_of.values())[3:]:
        ax.set_xlabel("label-noise rate p (%)")
    for ax in (list(ax_of.values())[0], list(ax_of.values())[3]):
        ax.set_ylabel("clean excess risk  R(ĥ) − R*_H")
    fig.suptitle(f"Excess risk of exact ERM vs. noise rate (m = {m}; mean ± 95% CI over n = {n} "
                 f"replicates, seed {seed}).\nTop: MONK (432 points); bottom: Car (1,728 points).", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_excess_vs_m(agg, bic, p_values, path, n, seed):
    plt = _setup_mpl()
    tasks = [t for t in TASK_ORDER if t in set(agg.task_id)]
    fig, ax_of = _panel_grid(plt, tasks)
    shades = dict(zip(p_values, ["#2ca02c", "#ff7f0e", "#7f3fbf", "#8c564b"]))
    for task, ax in ax_of.items():
        for p in p_values:
            for h, ls in (("H1", "--"), ("H2", "-")):
                s = agg[(agg.task_id == task) & (agg.H == h) & np.isclose(agg.p, p)].sort_values("m")
                ax.errorbar(s.m, s.excess_risk_mean, yerr=s.excess_risk_ci95, color=shades[p], ls=ls,
                            marker=H_STYLE[h]["marker"], ms=3.5, capsize=2, lw=1.2,
                            label=f"{h}, p={p:.0%}")
        ax.set_xscale("log")
        ax.set_xticks(sorted(agg.m.unique()))
        ax.set_xticklabels([str(v) for v in sorted(agg.m.unique())])
        ax.minorticks_off()
        ax.set_title(f"{task}\n{_rstar_label(bic, task)}")
        ax.axhline(0, color="0.7", lw=0.6)
    list(ax_of.values())[0].legend(frameon=False, fontsize=7, ncol=2)
    for ax in list(ax_of.values())[3:]:
        ax.set_xlabel("training sample size m (log scale)")
    for ax in (list(ax_of.values())[0], list(ax_of.values())[3]):
        ax.set_ylabel("clean excess risk  R(ĥ) − R*_H")
    fig.suptitle(f"Excess risk vs. sample size (dashed: H1, solid: H2; mean ± 95% CI over n = {n} "
                 f"replicates, seed {seed}). Top: MONK; bottom: Car.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_risk_decomposition(agg, bic, m, path, n, seed):
    """Clean population risk of the learned rule, with R*_H drawn as a floor."""
    plt = _setup_mpl()
    tasks = [t for t in TASK_ORDER if t in set(agg.task_id)]
    fig, ax_of = _panel_grid(plt, tasks)
    for task, ax in ax_of.items():
        for h in ("H1", "H2"):
            s = agg[(agg.task_id == task) & (agg.H == h) & (agg.m == m)].sort_values("p")
            ax.errorbar(s.p * 100, s.clean_population_risk_mean, yerr=s.clean_population_risk_ci95,
                        capsize=2.5, lw=1.4, ms=4, label=f"{h}: R(ĥ)", **H_STYLE[h])
            ax.axhline(s.best_in_class_risk.iloc[0], color=H_STYLE[h]["color"], ls=":", lw=1.2,
                       label=f"{h}: R*_H")
        ax.set_title(task)
        ax.set_ylim(bottom=-0.01)
        ax.legend(frameon=False, fontsize=7)
    for ax in list(ax_of.values())[3:]:
        ax.set_xlabel("label-noise rate p (%)")
    for ax in (list(ax_of.values())[0], list(ax_of.values())[3]):
        ax.set_ylabel("clean population risk")
    fig.suptitle(f"Clean risk = approximation R*_H (dotted) + excess (gap); m = {m}, "
                 f"mean ± 95% CI over n = {n} replicates, seed {seed}.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_train_vs_population(agg, m, h, path, n, seed):
    plt = _setup_mpl()
    tasks = [t for t in TASK_ORDER if t in set(agg.task_id)]
    fig, ax_of = _panel_grid(plt, tasks)
    for task, ax in ax_of.items():
        s = agg[(agg.task_id == task) & (agg.H == h) & (agg.m == m)].sort_values("p")
        x = s.p * 100
        ax.plot(x, s.train_noisy_risk_mean, "o-", color="#ff7f0e", ms=3.5, label="train error (noisy labels)")
        ax.plot(x, s.train_clean_risk_mean, "^-", color="#9467bd", ms=3.5, label="train error (clean labels)")
        ax.plot(x, s.clean_population_risk_mean, "s-", color="#d62728", ms=3.5, label="clean population risk")
        r = s.best_in_class_risk.iloc[0]
        ax.plot(x, s.p + (1 - 2 * s.p) * r, ":", color="0.3", label="min noisy pop. risk p+(1−2p)R*")
        ax.set_title(task)
    list(ax_of.values())[0].legend(frameon=False, fontsize=7)
    for ax in list(ax_of.values())[3:]:
        ax.set_xlabel("label-noise rate p (%)")
    for ax in (list(ax_of.values())[0], list(ax_of.values())[3]):
        ax.set_ylabel("risk")
    fig.suptitle(f"Fitting noisy labels vs. recovering the target ({h}, m = {m}; means over n = {n} "
                 f"replicates, seed {seed}).", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--figures", type=Path, default=ROOT / "figures")
    ap.add_argument("--main-m", type=int, default=100, help="sample size used for the per-noise figures")
    args = ap.parse_args(argv)

    trials = pd.read_csv(args.results / "trials.csv")
    bic = pd.read_csv(args.results / "best_in_class.csv")
    info = json.loads((args.results / "run_info.json").read_text())
    seed = info["global_seed"]

    agg = aggregate(trials)
    agg.to_csv(args.results / "aggregates.csv", index=False)
    paired = paired_differences(trials)
    paired.to_csv(args.results / "paired_differences.csv", index=False)
    bounds_table(trials).to_csv(args.results / "bounds.csv", index=False)
    (args.results / "decomposition_table.md").write_text(decomposition_markdown(agg, bic), encoding="utf-8")

    n = int(agg["n_replicates"].min())
    ms, ps = sorted(trials.m.unique()), sorted(trials.p.unique())
    main_m = args.main_m if args.main_m in ms else ms[0]
    args.figures.mkdir(parents=True, exist_ok=True)
    (args.figures / "supplementary").mkdir(exist_ok=True)

    fig_excess_vs_noise(agg, bic, main_m, args.figures / "fig1_excess_vs_noise.png", n, seed)
    for m in ms:
        fig_excess_vs_noise(agg, bic, m, args.figures / "supplementary" / f"excess_vs_noise_m{m}.png", n, seed)
    p_sel = [p for p in ps if np.isclose(p, 0) or np.isclose(p, 0.1) or np.isclose(p, 0.3)] or ps
    fig_excess_vs_m(agg, bic, p_sel, args.figures / "fig2_excess_vs_m.png", n, seed)
    fig_risk_decomposition(agg, bic, main_m, args.figures / "fig3_risk_decomposition.png", n, seed)
    fig_train_vs_population(agg, main_m, "H2", args.figures / "fig4_train_vs_population.png", n, seed)
    print(f"wrote aggregates/paired/bounds/decomposition to {args.results} and figures to {args.figures}")


if __name__ == "__main__":
    main()
