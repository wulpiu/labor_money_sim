"""Генерация статических графиков (PNG) по результатам симуляции."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import Config  # noqa: E402


class Visualizer:
    """Строит и сохраняет сводный график simulation_results.png."""

    def plot(self, hist: dict[str, list[float]], cfg: Config, sim,
             out: str = "assets/simulation_results.png") -> None:
        t = np.arange(cfg.T)
        M = np.asarray(hist["M"])
        G = np.asarray(hist["G"])
        P = np.asarray(hist["P_goods"])
        K = np.asarray(hist["K"])
        em = np.asarray(hist["emission"])
        bn = np.asarray(hist["burn"])

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # График 1: макроиндексы (нормированы к старту для сопоставимости масштабов)
        ax = axes[0, 0]
        ax.plot(t, M / M[0], label="Денежная масса M / M0", color="tab:blue")
        ax.plot(t, G / G[0], label="Товарный запас G / G0", color="tab:green")
        ax.plot(t, P / P[0], label="Индекс цен P_goods / P0", color="tab:red", linestyle="--")
        ax.set_title("Макроиндексы (t0 = 1.0)")
        ax.set_xlabel("Такт")
        ax.legend()
        ax.grid(alpha=0.3)

        # График 2: средний капитал по 4 типам агентов
        ax = axes[0, 1]
        for tn, color in [
            ("Worker", "tab:blue"),
            ("Engineer", "tab:green"),
            ("Speculator", "tab:orange"),
            ("Cartel", "tab:red"),
        ]:
            ax.plot(t, hist[f"{tn}_cap"], label=tn, color=color)
        ax.set_title("Средний капитал по типам агентов")
        ax.set_xlabel("Такт")
        ax.set_ylabel("Средний баланс")
        ax.legend()
        ax.grid(alpha=0.3)

        # График 3: эмиссия vs сжигание
        ax = axes[1, 0]
        ax.plot(t, em, label="Эмиссия", color="tab:green")
        ax.plot(t, bn, label="Сжигание (налог + комиссии + штрафы)", color="tab:red")
        ax.set_title("Эмиссия vs Сжигание по тактам")
        ax.set_xlabel("Такт")
        ax.legend()
        ax.grid(alpha=0.3)

        # График 4: капитал K и кластеризация графа транзакций
        ax = axes[1, 1]
        ax.plot(t, K, label="Промышленный капитал K", color="tab:blue")
        ax.set_xlabel("Такт")
        ax.set_ylabel("K", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax2 = ax.twinx()
        ax2.plot(t, hist["clustering"], label="Кластеризация графа", color="tab:purple", alpha=0.7)
        ax2.set_ylabel("Кластеризация", color="tab:purple")
        ax2.tick_params(axis="y", labelcolor="tab:purple")
        ax.set_title("Капитал K и кластеризация графа транзакций")
        ax.legend(loc="upper left")
        ax2.legend(loc="upper right")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"График сохранён: {out}")
