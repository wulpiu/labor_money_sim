"""Анализ чувствительности к налогу Харбергера (alpha) и лагу промышленности (tau).

Прогоняет модель на сетке (alpha x tau) и ищет равновесные точки, где:
    * картели и спекулянты гарантированно вымирают (alive == 0);
    * промышленность не задыхается (K не падает, K_growth >= 1.0).
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from config import Config
from economy import EconomySimulator


def _gini(x) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0 or x.sum() <= 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return (2.0 * np.sum(idx * x) - (n + 1.0) * np.sum(x)) / (n * np.sum(x))


def evaluate(cfg: Config) -> dict:
    """Один прогон -> итоговые метрики."""
    sim = EconomySimulator(cfg)
    hist = sim.run()

    G = np.asarray(hist["G"])
    P = np.asarray(hist["P_goods"])

    return {
        "cartel_alive": int(hist["Cartel_alive"][-1]),
        "spec_alive": int(hist["Speculator_alive"][-1]),
        "worker_alive": int(hist["Worker_alive"][-1]),
        "engineer_alive": int(hist["Engineer_alive"][-1]),
        "K_growth": hist["K"][-1] / hist["K"][0],
        "G_growth": G[-1] / G[0],
        "inflation": P[-1] / P[0],
        "gini_end": _gini(np.array([a.balance for a in sim.agents])),
    }


def main() -> None:
    alphas = [0.02, 0.05, 0.08, 0.12]
    taus = [3, 6, 12]

    rows = []
    for alpha, tau in itertools.product(alphas, taus):
        cfg = Config(alpha=alpha, tau=tau, seed=42)
        m = evaluate(cfg)
        m.update(alpha=alpha, tau=tau)
        rows.append(m)
        print(
            f"alpha={alpha:4.2f}  tau={tau:2d} -> "
            f"cartel_alive={m['cartel_alive']:2d}  spec_alive={m['spec_alive']:2d}  "
            f"K_growth={m['K_growth']:.2f}  inflation={m['inflation']:.2f}  "
            f"gini={m['gini_end']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    cols = [
        "alpha", "tau", "cartel_alive", "spec_alive", "worker_alive",
        "engineer_alive", "K_growth", "G_growth", "inflation", "gini_end",
    ]
    df = df[cols]
    out_csv = "assets/sensitivity_results.csv"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nСохранено: {out_csv}")

    print("\nСводка: число выживших картелей (строки=alpha, столбцы=tau):")
    pivot = df.pivot_table(index="alpha", columns="tau", values="cartel_alive", aggfunc="first")
    print(pivot.to_string())

    eq = df[(df["cartel_alive"] == 0) & (df["spec_alive"] == 0) & (df["K_growth"] >= 1.0)]
    print("\nРавновесные точки (картель=0, спекулянты=0, K не падает):")
    if eq.empty:
        print("  не найдено в заданной сетке")
    else:
        print(eq[["alpha", "tau", "K_growth", "G_growth", "inflation", "gini_end"]].to_string(index=False))


if __name__ == "__main__":
    main()
