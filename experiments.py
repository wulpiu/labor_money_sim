"""Эксперименты по проработке узких мест модели.

Часть A — контур перераспределения (снижение Джини): варьируем redist_share.
Часть B — адаптивные мошенники (мимикрия): варьируем mask_rate.
"""

from __future__ import annotations

import numpy as np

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
    sim = EconomySimulator(cfg)
    hist = sim.run()
    P = np.asarray(hist["P_goods"])

    def cap(tn: str) -> float:
        g = [a for a in sim.agents if a.type_name == tn]
        al = [a.balance for a in g if a.alive]
        return float(np.mean(al)) if al else 0.0

    def alive(tn: str) -> int:
        return int(sum(1 for a in sim.agents if a.type_name == tn and a.alive))

    return {
        "cartel_alive": alive("Cartel"),
        "spec_alive": alive("Speculator"),
        "worker_cap": cap("Worker"),
        "engineer_cap": cap("Engineer"),
        "K_growth": hist["K"][-1] / hist["K"][0],
        "inflation": P[-1] / P[0],
        "gini": _gini(np.array([a.balance for a in sim.agents])),
    }


def main() -> None:
    print("=" * 78)
    print("ЧАСТЬ A. Контур перераспределения (маска отключена, mask_rate = 0)")
    print("=" * 78)
    print(f"{'redist_share':>13}{'cartel':>8}{'spec':>7}{'W_cap':>9}{'E_cap':>9}"
          f"{'gini':>7}{'infl':>7}")
    for rs in [0.0, 0.5, 1.0]:
        m = evaluate(Config(redist_share=rs, mask_rate=0.0, seed=42))
        print(f"{rs:>13.1f}{m['cartel_alive']:>8}{m['spec_alive']:>7}"
              f"{m['worker_cap']:>9.1f}{m['engineer_cap']:>9.1f}"
              f"{m['gini']:>7.3f}{m['inflation']:>7.2f}", flush=True)

    print()
    print("=" * 78)
    print("ЧАСТЬ B. Адаптивные мошенники (перераспределение отключено)")
    print("=" * 78)
    print(f"{'mask_rate':>10}{'cartel':>8}{'spec':>7}{'W_cap':>9}{'E_cap':>9}"
          f"{'gini':>7}{'infl':>7}")
    for mr in [0.0, 0.5, 0.75, 0.85, 0.90, 0.95, 1.0]:
        m = evaluate(Config(redist_share=0.0, mask_rate=mr, seed=42))
        print(f"{mr:>10.2f}{m['cartel_alive']:>8}{m['spec_alive']:>7}"
              f"{m['worker_cap']:>9.1f}{m['engineer_cap']:>9.1f}"
              f"{m['gini']:>7.3f}{m['inflation']:>7.2f}", flush=True)


if __name__ == "__main__":
    main()
