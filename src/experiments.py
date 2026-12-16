"""Seeded experiment grid: sampling with replacement, RCN label noise, exact ERM, exact risks.

Usage:
    python -m src.experiments --seed 2026 --repeats 20
    python -m src.experiments --smoke-test

Randomness. Every random stream comes from ``numpy.random.SeedSequence(entropy=seed,
spawn_key=key)`` with a key built from integer indices (never Python's ``hash``):

* input sample for (task, m, replicate): key = (task_index, m, replicate, 0)
* noise for (task, m, replicate, p):     key = (task_index, m, replicate, 1 + p_index)

For each (task, m, replicate), the inputs are sampled once. Noise is drawn independently
for each p. H1 and H2 are always trained on identical inputs and identical noisy labels.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .concepts import TASKS, Task
from .datasets import Domain, load_all
from .exact_erm import exact_erm
from .hypotheses import HypothesisClass, build_class

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

M_GRID = (50, 100, 200, 400)
P_GRID = (0.0, 0.05, 0.10, 0.20, 0.30)
CLASSES = ("H1", "H2")
DEFAULT_SEED = 2026
DEFAULT_REPEATS = 20


def make_rng(seed: int, key: tuple[int, ...]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=tuple(int(k) for k in key)))


def sample_indices(n_domain: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """m i.i.d. draws, with replacement, from the uniform distribution over domain points."""
    return rng.integers(0, n_domain, size=m)


def add_rcn_noise(y: np.ndarray, p: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric random classification noise: y_tilde = y XOR Z, Z_i ~ Bernoulli(p) i.i.d.

    Each sampled occurrence gets its own flip, so duplicated inputs are flipped independently.
    Returns (noisy labels, flip indicators).
    """
    if not 0.0 <= p < 0.5:
        raise ValueError("noise rate must satisfy 0 <= p < 0.5")
    z = rng.random(y.shape[0]) < p
    return np.logical_xor(np.asarray(y, dtype=bool), z), z


def best_in_class_table(domains: dict[str, Domain], classes: dict,
                        tasks: tuple[Task, ...] = TASKS, class_names=CLASSES) -> pd.DataFrame:
    """Exact best-in-class clean risk R*_H for every task and class (no sampling)."""
    rows = []
    for t in tasks:
        d = domains[t.dataset]
        y = t.labels(d)
        for hname in class_names:
            hc: HypothesisClass = classes[t.dataset][hname]
            err_counts = (hc.P != y[None, :]).sum(axis=1)
            best = int(err_counts.min())
            minimizers = [hc.rules[i].text for i in np.flatnonzero(err_counts == best)]
            rows.append({
                "dataset": t.dataset,
                "task_id": t.task_id,
                "target_concept": t.description,
                "expected_relation": t.expected,
                "H": hname,
                "H_size": hc.size,
                "domain_size": d.size,
                "positive_rate": float(y.mean()),
                "best_in_class_risk": best / d.size,
                "best_in_class_risk_fraction": str(Fraction(best, d.size)),
                "target_in_H": best == 0,
                "n_best_rules": len(minimizers),
                "best_rules": " | ".join(minimizers),
            })
    return pd.DataFrame(rows)


def run_grid(seed: int = DEFAULT_SEED, repeats: int = DEFAULT_REPEATS,
             m_grid=M_GRID, p_grid=P_GRID, domains: dict[str, Domain] | None = None,
             tasks: tuple[Task, ...] = TASKS, task_key_offset: int = 0,
             class_names=CLASSES) -> pd.DataFrame:
    """Run the grid. Seed keys use ``task_key_offset + position in tasks``, so extension
    tasks (run with a different offset) never share random streams with the main tasks.
    Random streams do not depend on ``class_names``, so running another class with the same
    seed and offset reuses exactly the same inputs and noisy labels (paired comparison)."""
    domains = domains or load_all()
    classes = {n: {h: build_class(d, h) for h in class_names} for n, d in domains.items()}
    rows = []
    for pos, t in enumerate(tasks):
        t_idx = task_key_offset + pos
        d = domains[t.dataset]
        y_dom = t.labels(d)
        pop = {h: classes[t.dataset][h].population_risks(y_dom) for h in class_names}
        best = {h: float(pop[h].min()) for h in class_names}
        for m in m_grid:
            for rep in range(repeats):
                idx = sample_indices(d.size, m, make_rng(seed, (t_idx, m, rep, 0)))
                y_clean = y_dom[idx]
                n_distinct = int(np.unique(idx).size)
                for p_idx, p in enumerate(p_grid):
                    y_noisy, z = add_rcn_noise(y_clean, p, make_rng(seed, (t_idx, m, rep, 1 + p_idx)))
                    for h in class_names:
                        hc = classes[t.dataset][h]
                        P_s = hc.P[:, idx]
                        res = exact_erm(P_s, y_noisy)
                        r_clean = float(pop[h][res.index])
                        rule = hc.rules[res.index]
                        rows.append({
                            "dataset": t.dataset,
                            "task_id": t.task_id,
                            "H": h,
                            "H_size": hc.size,
                            "m": m,
                            "p": p,
                            "replicate": rep,
                            "global_seed": seed,
                            "n_distinct_inputs": n_distinct,
                            "realized_flip_rate": float(z.mean()),
                            "train_noisy_risk": res.train_risk,
                            "train_clean_risk": float((P_s[res.index] != y_clean).mean()),
                            "clean_population_risk": r_clean,
                            "noisy_population_risk": p + (1 - 2 * p) * r_clean,
                            "best_in_class_risk": best[h],
                            "excess_risk": r_clean - best[h],
                            "learned_rule": rule.text,
                            "learned_rule_complexity": rule.complexity,
                            "n_empirical_ties": res.n_ties,
                        })
    df = pd.DataFrame(rows)
    if (df["excess_risk"] < -1e-12).any():
        raise AssertionError("negative excess risk found; this indicates a bug")
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny grid (2 repeats, m in {50, 400}, p in {0, 0.2}); writes results/smoke/")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    m_grid, p_grid, repeats = M_GRID, P_GRID, args.repeats
    out = args.out or RESULTS_DIR
    if args.smoke_test:
        m_grid, p_grid, repeats = (50, 400), (0.0, 0.2), 2
        out = args.out or RESULTS_DIR / "smoke"
    out.mkdir(parents=True, exist_ok=True)

    domains = load_all()
    classes = {n: {h: build_class(d, h) for h in CLASSES} for n, d in domains.items()}
    bic = best_in_class_table(domains, classes)
    bic.to_csv(out / "best_in_class.csv", index=False)

    t0 = time.perf_counter()
    df = run_grid(args.seed, repeats, m_grid, p_grid, domains)
    runtime = time.perf_counter() - t0
    df.to_csv(out / "trials.csv", index=False)

    info = {
        "run_date": date.today().isoformat(),
        "global_seed": args.seed,
        "repeats": repeats,
        "m_grid": list(m_grid),
        "p_grid": list(p_grid),
        "classes": list(CLASSES),
        "tasks": [t.task_id for t in TASKS],
        "n_trial_rows": len(df),
        "grid_runtime_seconds": round(runtime, 3),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "data_sources": {n: {"file": Path(d.source_file).relative_to(ROOT).as_posix(), "url": d.source_url,
                             "domain_size": d.size} for n, d in domains.items()},
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(bic[["dataset", "task_id", "H", "H_size", "best_in_class_risk_fraction", "n_best_rules"]].to_string(index=False))
    print(f"\n{len(df)} trial rows written to {out / 'trials.csv'} (grid runtime {runtime:.2f}s)")


if __name__ == "__main__":
    main()
