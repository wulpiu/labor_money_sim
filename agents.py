"""Классы агентов модели «трудоденег».

Каждый агент:
    * декларирует цену своего труда P_i;
    * платит налог Харбергера alpha * P_i (реализован в EconomySimulator);
    * производит товары и/или инвестирует в промышленный капитал.

Формулы цены труда:
    fair_price_i = H_i * base_wage            — «справедливая» цена единицы труда
    P_i = fair_price_i * mult_i * (1 + resp * inflation_pressure)
"""

from __future__ import annotations

import numpy as np

from config import Config


class Agent:
    """Базовый агент."""

    type_name: str = "Agent"

    def __init__(self, idx: int, rng: np.random.Generator, cfg: Config, h: float) -> None:
        self.id = idx
        self.rng = rng
        self.cfg = cfg
        self.h = h                  # квалификация H_i
        self.balance = cfg.initial_balance
        self.alive = True
        self.reputation = 1.0
        self.p = self.fair_price()
        self.escrow = 0.0           # залог инвестора (авансовая эмиссия)
        self.cap_owned = 0.0        # доля агента в промышленном капитале K
        self.masking = False        # «маскировка» под честного в текущем такте
        self.bankrupt_tick: int | None = None

    # ------------------------------------------------------------------
    # Цена труда
    # ------------------------------------------------------------------
    def fair_price(self) -> float:
        """Справедливая цена труда: H_i * base_wage."""
        return self.h * self.cfg.base_wage

    def price_multiplier(self) -> float:
        """Поведенческий множитель самооценки (1.0 = адекватная)."""
        return 1.0

    def declare_price(self, inflation_pressure: float) -> None:
        """Объявляет цену P_i с учётом самооценки и инфляционного давления."""
        mult = self.price_multiplier()
        self.p = self.fair_price() * mult * (
            1.0 + self.cfg.inflation_responsiveness * max(0.0, inflation_pressure)
        )
        self.p = max(self.p, 1e-6)

    # ------------------------------------------------------------------
    # Производство / инвестиции
    # ------------------------------------------------------------------
    def produce_goods(self) -> float:
        """Выпуск товаров агентом за такт (0 для не-рабочих)."""
        return 0.0

    def invest_amount(self) -> float:
        """Объём труда (labour units), вкладываемый в капитал (0 для не-инженеров)."""
        return 0.0

    # ------------------------------------------------------------------
    # Выбор контрагента при покупке
    # ------------------------------------------------------------------
    def seller_weights(self, sellers: list["Agent"]) -> np.ndarray:
        """Веса выбора продавца: чем ближе цена к справедливой, тем выше вес.

        weight = exp(-max(0, P_s - fair_price_s) / price_temp)
        """
        w = np.zeros(len(sellers))
        for k, s in enumerate(sellers):
            if s is self or not s.alive:
                continue
            premium = max(0.0, s.p - s.fair_price())
            w[k] = np.exp(-premium / self.cfg.price_temp)
        return w


class Worker(Agent):
    """Честный работяга: адекватная самооценка, производит товары."""

    type_name = "Worker"

    def price_multiplier(self) -> float:
        return 1.0 + self.rng.normal(0.0, 0.05)

    def produce_goods(self) -> float:
        return self.h * self.cfg.goods_per_labor


class Engineer(Agent):
    """Инженер/инвестор: повышенная квалификация, вкладывает труд в капитал.

    Вкладывает labour units в промышленный капитал (длинный цикл окупаемости).
    """

    type_name = "Engineer"

    def price_multiplier(self) -> float:
        return self.cfg.engineer_price_mult * (1.0 + self.rng.normal(0.0, 0.03))

    def invest_amount(self) -> float:
        return self.h * self.cfg.invest_rate


class Speculator(Agent):
    """Спекулянт: систематически завышает цену труда в надежде на куш.

    При mask_rate > 0 с вероятностью mask_rate «мимикрирует» под честного
    агента (выставляет справедливую цену), чтобы накопить репутацию/покрытие.
    """

    type_name = "Speculator"

    def price_multiplier(self) -> float:
        self.masking = self.rng.random() < self.cfg.mask_rate
        if self.masking:
            return 1.0 + self.rng.normal(0.0, 0.05)
        return self.cfg.speculator_price_mult * (1.0 + self.rng.uniform(-0.1, 0.3))

    def produce_goods(self) -> float:
        # под прикрытием спекулянт честно производит, как работяга
        return self.h * self.cfg.goods_per_labor if self.masking else 0.0


class Cartel(Agent):
    """Картель: завышает цену и покупает преимущественно у «своих»,
    создавая фиктивные сделки по замкнутому кругу."""

    type_name = "Cartel"

    def price_multiplier(self) -> float:
        self.masking = self.rng.random() < self.cfg.mask_rate
        if self.masking:
            return 1.0 + self.rng.normal(0.0, 0.05)
        return self.cfg.cartel_price_mult * (1.0 + self.rng.uniform(-0.05, 0.05))

    def produce_goods(self) -> float:
        # под прикрытием картель честно производит, как работяга
        return self.h * self.cfg.goods_per_labor if self.masking else 0.0

    def seller_weights(self, sellers: list["Agent"]) -> np.ndarray:
        """Картель предпочитает покупать у членов картеля (замкнутый круг)."""
        w = np.zeros(len(sellers))
        for k, s in enumerate(sellers):
            if s is self or not s.alive:
                continue
            if isinstance(s, Cartel):
                w[k] = 1.0
            else:
                w[k] = 0.0
        return w


def _draw_h(cfg: Config, rng: np.random.Generator) -> float:
    """Начальная квалификация H_i (лог-нормально-подобный разброс)."""
    return max(0.1, rng.normal(cfg.initial_H_mean, cfg.initial_H_std))


def make_agents(cfg: Config, rng: np.random.Generator) -> list[Agent]:
    """Создаёт популяцию агентов согласно долям из Config."""
    agents: list[Agent] = []
    idx = 0

    n_worker = int(round(cfg.worker_share * cfg.N))
    n_engineer = int(round(cfg.engineer_share * cfg.N))
    n_spec = int(round(cfg.speculator_share * cfg.N))
    n_cartel = int(round(cfg.cartel_share * cfg.N))

    # коррекция округления, чтобы сумма равнялась N
    n_worker += cfg.N - (n_worker + n_engineer + n_spec + n_cartel)

    for _ in range(n_worker):
        agents.append(Worker(idx, rng, cfg, _draw_h(cfg, rng)))
        idx += 1
    for _ in range(n_engineer):
        agents.append(Engineer(idx, rng, cfg, _draw_h(cfg, rng)))
        idx += 1
    for _ in range(n_spec):
        agents.append(Speculator(idx, rng, cfg, _draw_h(cfg, rng)))
        idx += 1
    for _ in range(n_cartel):
        agents.append(Cartel(idx, rng, cfg, _draw_h(cfg, rng)))
        idx += 1

    # стартовый промышленный капитал распределяется поровну между инженерами
    engineers = [a for a in agents if isinstance(a, Engineer)]
    if engineers:
        share = cfg.initial_capital / len(engineers)
        for a in engineers:
            a.cap_owned = share

    return agents
