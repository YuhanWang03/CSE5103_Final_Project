"""Optional extensions (not part of the pre-registered main study).

E1  Car-orig   : the original UCI Car Evaluation labels, binarized as acceptable = (class != "unacc").
                 These labels come from the dataset (an expert-designed hierarchical model), not
                 from a concept chosen for this study. Same grid and RCN as the main study.
E2  M3-concept : the documented MONK-3 concept (a5=3 AND a4=1) OR (a5!=4 AND a2!=3), checked
                 against the official monks-3.test labels. Same grid and RCN as the main study.
E3  MONK-3 official training set: one deterministic exact-ERM run on the 122 official
                 training points with their built-in (non-synthetic) label noise, compared with
                 the same inputs relabeled by the true concept. n = 1 fixed sample: no replicates.

D stays uniform over the full domain, and population risk is computed exactly, as in the main study.

Usage:
    python -m src.extensions --seed 2026 --repeats 20
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import aggregate, finite_class_bound, paired_differences, _setup_mpl, H_STYLE
from .concepts import Task
from .datasets import Domain, load_all, load_monk_problem_labels, load_monk_problem_train
from .exact_erm import exact_erm
from .experiments import CLASSES, DEFAULT_REPEATS, DEFAULT_SEED, M_GRID, P_GRID, best_in_class_table, run_grid
from .hypotheses import build_class

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions"
FIG = ROOT / "figures" / "extensions"
TASK_KEY_OFFSET = 100  # random streams disjoint from the main study's task keys 0..5


def monk3_concept(d: Domain) -> np.ndarray:
    a = {k: d.column(k) for k in ("a2", "a4", "a5")}
    return ((a["a5"] == "3") & (a["a4"] == "1")) | ((a["a5"] != "4") & (a["a2"] != "3"))


EXT_TASKS: tuple[Task, ...] = (
    Task("Car", "Car-orig", "original UCI label != unacc", "computed, not pre-registered",
         lambda d: d.original_labels != "unacc"),
    Task("MONK", "M3-concept", "(a5 == 3 AND a4 == 1) OR (a5 != 4 AND a2 != 3)  [MONK-3]",
         "computed, not pre-registered", monk3_concept),
)


def monk3_official_run(domains) -> pd.DataFrame:
    d = domains["MONK"]
    y_true = load_monk_problem_labels(d, 3)
    if not np.array_equal(y_true, monk3_concept(d)):
        raise AssertionError("documented MONK-3 concept does not match monks-3.test labels")
    idx, y_file = load_monk_problem_train(d, 3)
    y_clean = y_true[idx]
    rows = []
    for label_source, y in (("official (noisy) labels", y_file), ("true-concept labels", y_clean)):
        for h in CLASSES:
            hc = build_class(d, h)
            pop = hc.population_risks(y_true)
            res = exact_erm(hc.P[:, idx], y)
            rows.append({
                "label_source": label_source,
                "H": h,
                "H_size": hc.size,
                "m": len(idx),
                "n_distinct_inputs": int(np.unique(idx).size),
                "n_label_errors_in_file": int((y_file != y_clean).sum()),
                "label_error_rate_in_file": float((y_file != y_clean).mean()),
                "learned_rule": hc.rules[res.index].text,
                "n_empirical_ties": res.n_ties,
                "train_risk_given_labels": res.train_risk,
                "train_clean_risk": float((hc.P[res.index, idx] != y_clean).mean()),
                "clean_population_risk": float(pop[res.index]),
                "best_in_class_risk": float(pop.min()),
                "excess_risk": float(pop[res.index] - pop.min()),
                "best_rules": " | ".join(hc.rules[i].text for i in np.flatnonzero(pop == pop.min())),
            })
    return pd.DataFrame(rows)


def fig_extensions(agg: pd.DataFrame, bic: pd.DataFrame, path: Path, n: int, seed: int, m_main: int = 100):
    plt = _setup_mpl()
    tasks = [t.task_id for t in EXT_TASKS]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.8))
    shades = {0.0: "#2ca02c", 0.1: "#ff7f0e", 0.3: "#7f3fbf"}
    for row, task in enumerate(tasks):
        r = bic[bic.task_id == task].set_index("H")["best_in_class_risk_fraction"]
        ax = axes[row, 0]
        for h in CLASSES:
            s = agg[(agg.task_id == task) & (agg.H == h) & (agg.m == m_main)].sort_values("p")
            ax.errorbar(s.p * 100, s.excess_risk_mean, yerr=s.excess_risk_ci95, capsize=2.5, lw=1.4, ms=4,
                        label=f"{h} (|H|={int(s.H_size.iloc[0])})", **H_STYLE[h])
        ax.set_title(f"{task}: excess vs. noise (m = {m_main})\nR*: H1={r['H1']}, H2={r['H2']}")
        ax.set_xlabel("label-noise rate p (%)")
        ax.set_ylabel("clean excess risk")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
        ax = axes[row, 1]
        for p, c in shades.items():
            for h, ls in (("H1", "--"), ("H2", "-")):
                s = agg[(agg.task_id == task) & (agg.H == h) & np.isclose(agg.p, p)].sort_values("m")
                ax.errorbar(s.m, s.excess_risk_mean, yerr=s.excess_risk_ci95, color=c, ls=ls, ms=3.5,
                            marker=H_STYLE[h]["marker"], capsize=2, lw=1.2, label=f"{h}, p={p:.0%}")
        ax.set_xscale("log")
        ax.set_xticks(sorted(agg.m.unique()))
        ax.set_xticklabels([str(v) for v in sorted(agg.m.unique())])
        ax.minorticks_off()
        ax.set_title(f"{task}: excess vs. sample size")
        ax.set_xlabel("training sample size m (log scale)")
        ax.axhline(0, color="0.7", lw=0.6)
        if row == 0:
            ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle(f"Optional extensions (mean ± 95% CI over n = {n} replicates, seed {seed}; "
                 f"dashed = H1, solid = H2)", fontsize=9.5)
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
    classes = {n: {h: build_class(d, h) for h in CLASSES} for n, d in domains.items()}
    bic = best_in_class_table(domains, classes, EXT_TASKS)
    bic.to_csv(OUT / "best_in_class.csv", index=False)

    t0 = time.perf_counter()
    trials = run_grid(args.seed, args.repeats, M_GRID, P_GRID, domains, EXT_TASKS, TASK_KEY_OFFSET)
    runtime = time.perf_counter() - t0
    trials.to_csv(OUT / "trials.csv", index=False)
    agg = aggregate(trials)
    agg.to_csv(OUT / "aggregates.csv", index=False)
    paired_differences(trials).to_csv(OUT / "paired_differences.csv", index=False)

    m3 = monk3_official_run(domains)
    m3.to_csv(OUT / "monk3_official_train.csv", index=False)

    n = int(agg.n_replicates.min())
    fig_extensions(agg, bic, FIG / "ext_excess.png", n, args.seed)
    (OUT / "run_info.json").write_text(json.dumps({
        "run_date": date.today().isoformat(), "global_seed": args.seed, "repeats": args.repeats,
        "task_key_offset": TASK_KEY_OFFSET, "tasks": [t.task_id for t in EXT_TASKS],
        "m_grid": list(M_GRID), "p_grid": list(P_GRID), "n_trial_rows": len(trials),
        "grid_runtime_seconds": round(runtime, 3),
    }, indent=2))
    pd.set_option("display.width", 200)
    print(bic[["task_id", "H", "H_size", "positive_rate", "best_in_class_risk_fraction", "n_best_rules",
               "best_rules"]].to_string(index=False))
    print()
    print(m3.drop(columns=["best_rules"]).to_string(index=False))
    print(f"\n{len(trials)} extension trials (grid runtime {runtime:.2f}s) -> {OUT}")


if __name__ == "__main__":
    main()
