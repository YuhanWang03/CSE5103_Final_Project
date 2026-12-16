"""Extension E4 (not pre-registered): a larger class H3 = H2 + 3-atom conjunctions.

Motivation. On the complex tasks the main study found no measurable estimation penalty for
H2 over H1, possibly because |H2| is only ~7-9x |H1|. H3 is larger again (MONK 577, Car 1,053
rules) and is still small enough for exact ERM by enumeration.

Pairing. H3 is run on the six main tasks with the main study's seed and task keys
(task_key_offset = 0). Random streams depend only on (task, m, replicate, p), never on the
class, so H3 sees exactly the same inputs and noisy labels as H1 and H2 did in the main study.
This is checked against results/trials.csv (n_distinct_inputs and realized_flip_rate per trial).
The main study's files are only read, never rewritten.

Usage:
    python -m src.ext_h3 --seed 2026 --repeats 20
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import TASK_ORDER, _ci, _setup_mpl, aggregate
from .concepts import TASKS
from .datasets import load_all
from .experiments import DEFAULT_REPEATS, DEFAULT_SEED, M_GRID, P_GRID, best_in_class_table, run_grid
from .hypotheses import build_class, count_semantic_duplicates

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "results" / "trials.csv"
OUT = ROOT / "results" / "extensions" / "h3"
FIG = ROOT / "figures" / "extensions"
ALL_CLASSES = ("H1", "H2", "H3")
STYLE = {"H1": dict(color="#1f77b4", marker="o"), "H2": dict(color="#d62728", marker="s"),
         "H3": dict(color="#2a9d4b", marker="^")}


def paired(trials: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Class a minus class b on identical trials."""
    idx = ["dataset", "task_id", "m", "p", "replicate"]
    w = trials[trials.H.isin([a, b])].pivot_table(index=idx, columns="H",
                                                   values=["clean_population_risk", "excess_risk"])
    d = pd.DataFrame({"diff_clean_risk": w[("clean_population_risk", a)] - w[("clean_population_risk", b)],
                      "diff_excess": w[("excess_risk", a)] - w[("excess_risk", b)]}).reset_index()
    g = d.groupby(["dataset", "task_id", "m", "p"], sort=False)
    return pd.DataFrame({
        "comparison": f"{a}-{b}",
        "n_replicates": g.size(),
        "mean_diff_excess": g["diff_excess"].mean(),
        "ci95_diff_excess": g["diff_excess"].apply(_ci),
        "mean_diff_clean_risk": g["diff_clean_risk"].mean(),
        "ci95_diff_clean_risk": g["diff_clean_risk"].apply(_ci),
    }).reset_index()


def check_pairing(h3: pd.DataFrame, main: pd.DataFrame) -> int:
    key = ["task_id", "m", "p", "replicate"]
    cols = ["n_distinct_inputs", "realized_flip_rate"]
    a = h3.set_index(key)[cols].sort_index()
    b = main[main.H == "H2"].set_index(key)[cols].sort_index()
    if not (a.index.equals(b.index) and np.allclose(a.values, b.values)):
        raise AssertionError("H3 trials are not paired with the main study's samples")
    return len(a)


def fig_h3(agg: pd.DataFrame, path: Path, n: int, seed: int) -> None:
    plt = _setup_mpl()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, task in zip(axes.flat, TASK_ORDER):
        for h in ALL_CLASSES:
            for p, ls in ((0.1, "--"), (0.3, "-")):
                s = agg[(agg.task_id == task) & (agg.H == h) & np.isclose(agg.p, p)].sort_values("m")
                ax.errorbar(s.m, s.excess_risk_mean, yerr=s.excess_risk_ci95, ls=ls, lw=1.2, ms=3.5, capsize=2,
                            label=f"{h} (|H|={int(s.H_size.iloc[0])}), p={p:.0%}", **STYLE[h])
        ax.set_xscale("log")
        ax.set_xticks(M_GRID)
        ax.set_xticklabels([str(v) for v in M_GRID])
        ax.minorticks_off()
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title(task)
        ax.set_xlabel("training sample size m (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("clean excess risk")
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    axes[1, 0].legend(frameon=False, fontsize=6.5)
    fig.suptitle(f"E4: H1 vs. H2 vs. H3 on identical samples (mean ± 95% CI, n = {n}, seed {seed}; "
                 f"dashed p = 10%, solid p = 30%)", fontsize=9.5)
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
    classes = {n: {h: build_class(d, h) for h in ALL_CLASSES} for n, d in domains.items()}
    dups = {n: count_semantic_duplicates(classes[n]["H3"]) for n in domains}
    bic = best_in_class_table(domains, classes, TASKS, ALL_CLASSES)
    bic.to_csv(OUT / "best_in_class.csv", index=False)

    t0 = time.perf_counter()
    h3 = run_grid(args.seed, args.repeats, M_GRID, P_GRID, domains, TASKS, 0, ("H3",))
    runtime = time.perf_counter() - t0
    h3.to_csv(OUT / "trials_h3.csv", index=False)

    main_trials = pd.read_csv(MAIN)
    n_checked = check_pairing(h3, main_trials) if args.repeats == int(main_trials.replicate.max()) + 1 else 0
    allt = pd.concat([main_trials, h3], ignore_index=True)
    agg = aggregate(allt)
    agg.to_csv(OUT / "aggregates_h1_h2_h3.csv", index=False)
    pd.concat([paired(allt, "H3", "H2"), paired(allt, "H3", "H1")]).to_csv(OUT / "paired_differences.csv",
                                                                            index=False)
    n = int(agg.n_replicates.min())
    fig_h3(agg, FIG / "ext_h3_excess.png", n, args.seed)
    (OUT / "run_info.json").write_text(json.dumps({
        "run_date": date.today().isoformat(), "global_seed": args.seed, "repeats": args.repeats,
        "task_key_offset": 0, "tasks": [t.task_id for t in TASKS], "m_grid": list(M_GRID),
        "p_grid": list(P_GRID), "H3_sizes": {k: v["H3"].size for k, v in classes.items()},
        "H3_semantic_duplicates": dups, "n_trial_rows_h3": len(h3), "paired_trials_checked": n_checked,
        "grid_runtime_seconds": round(runtime, 3),
    }, indent=2))
    pd.set_option("display.width", 200)
    print(bic[["task_id", "H", "H_size", "best_in_class_risk_fraction", "n_best_rules"]].to_string(index=False))
    print(f"\nH3 sizes {[(k, v['H3'].size) for k, v in classes.items()]}, duplicates {dups}")
    print(f"{len(h3)} H3 trials (runtime {runtime:.2f}s); pairing checked on {n_checked} trials -> {OUT}")


if __name__ == "__main__":
    main()
