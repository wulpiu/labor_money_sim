"""Точка входа: одиночный прогон модели и консольный отчёт."""

from __future__ import annotations

import numpy as np

from config import Config
from economy import EconomySimulator
from visualizer import Visualizer


def gini(x) -> float:
    """Коэффициент Джини по массиву богатства.

    G = (2 * sum(i * x_i) - (n + 1) * sum(x_i)) / (n * sum(x_i)),
    где x отсортирован по возрастанию.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0 or np.sum(x) <= 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return (2.0 * np.sum(idx * x) - (n + 1.0) * np.sum(x)) / (n * np.sum(x))


def report(cfg: Config, sim: EconomySimulator, hist: dict) -> None:
    print("=" * 72)
    print("ОТЧЁТ ПО ИТОГАМ СИМУЛЯЦИИ «ТРУДОДЕНЬГИ»")
    print("=" * 72)
    print(
        f"Параметры: alpha={cfg.alpha}, beta={cfg.beta}, tau={cfg.tau}, "
        f"delta={cfg.delta}, emission_base={cfg.emission_base}, seed={cfg.seed}"
    )

    M = np.asarray(hist["M"])
    G = np.asarray(hist["G"])
    P = np.asarray(hist["P_goods"])
    K = np.asarray(hist["K"])

    print(f"\nДенежная масса M:        {M[0]:>12,.0f} -> {M[-1]:>12,.0f}  (x{M[-1]/M[0]:.2f})")
    print(f"Товарный запас G:        {G[0]:>12,.0f} -> {G[-1]:>12,.0f}  (x{G[-1]/G[0]:.2f})")
    print(f"Индекс цен P_goods:      {P[0]:>12.3f} -> {P[-1]:>12.3f}  (x{P[-1]/P[0]:.2f})")
    print(f"Промышленный капитал K:  {K[0]:>12,.0f} -> {K[-1]:>12,.0f}  (x{K[-1]/K[0]:.2f})")

    print("\nИтоговое состояние по группам агентов:")
    print(f"{'Тип':<12}{'Выжило':>8}{'Всего':>8}{'Доля':>8}{'Ср. капитал':>14}")
    for tn in ("Worker", "Engineer", "Speculator", "Cartel"):
        group = [a for a in sim.agents if a.type_name == tn]
        total = len(group)
        alive = sum(1 for a in group if a.alive)
        cap = np.mean([a.balance for a in group if a.alive]) if alive else 0.0
        print(f"{tn:<12}{alive:>8}{total:>8}{alive/total:>8.1%}{cap:>14,.2f}")

    balances0 = np.full(cfg.N, cfg.initial_balance)
    balances1 = np.array([a.balance for a in sim.agents])
    print(
        f"\nКоэффициент Джини: старт = {gini(balances0):.3f}, "
        f"конец = {gini(balances1):.3f}"
    )


def main() -> None:
    cfg = Config()
    sim = EconomySimulator(cfg)
    hist = sim.run()
    report(cfg, sim, hist)

    viz = Visualizer()
    viz.plot(hist, cfg, sim, "assets/simulation_results.png")


if __name__ == "__main__":
    main()
