"""Симулятор экономики «трудоденег».

Содержит:
    * :class:`Industry`          — физический капитал K и товарный запас G;
    * :class:`EconomySimulator`  — агенты, сделки, эмиссия, арбитраж, метрики.

Пять контуров обратной связи:
    1. Налог Харбергера на самооценку (alpha * P_i).
    2. Эмиссия с защитой от сговора (графовый фильтр eta_ij + QF-разнообразие).
    3. Инфляционный тормоз (эмиссия <-> промышленность, P_goods = M / G).
    4. Длинный цикл промышленности (лаг инвестиций tau, амортизация delta).
    5. Иммунный ответ сети (децентрализованный арбитраж / присяжные).
"""

from __future__ import annotations

from collections import defaultdict, deque

import networkx as nx
import numpy as np

from agents import Agent, Cartel, Engineer, Worker, make_agents
from config import Config


class Industry:
    """Физический сектор: промышленный капитал K и товарный запас G.

    Динамика:
        K_t = (1 - delta) * K_{t-1} + matured_investments
        G_t = G_{t-1} + G_labor + K_t * capital_goods_rate - consumption
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.K: float = cfg.initial_capital
        self.G: float = cfg.initial_goods

    def depreciate(self) -> None:
        """Ежетактная амортизация капитала: K *= (1 - delta)."""
        self.K *= (1.0 - self.cfg.delta)

    def produce(self, cfg: Config, agents: list[Agent]) -> tuple[float, float]:
        """Производит товары трудом рабочих и капиталом.

        Возвращает (G_labor, G_capital).
        """
        G_labor = sum(a.produce_goods() for a in agents if a.alive)
        G_capital = self.K * cfg.capital_goods_rate
        self.G += G_labor + G_capital
        return G_labor, G_capital


class EconomySimulator:
    """Основной симулятор децентрализованной экономики «трудоденег»."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.agents = make_agents(cfg, self.rng)
        self.industry = Industry(cfg)
        self.M: float = sum(a.balance for a in self.agents)
        # скользящее окно сделок для графа: (tick, buyer_id, seller_id, value)
        self.tx_window: deque[tuple[int, int, int, float]] = deque()
        # очередь инвестиций: (maturity_tick, amount, advance, engineer_id)
        self.pipeline: list[tuple[int, float, float, int]] = []
        self.history: dict[str, list[float]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------
    def _build_graph(self, t: int):
        """Строит граф сделок за окно [t-window, t).

        Возвращает (graph, scc_id, scc_size, unique_buyers, clustering).
        Граф направленный; веса рёбер (объёмы сделок) хранятся в tx_window.
        Кластеризация (transitivity = 3*T/triads) считается через матрицу
        смежности A: T = trace(A^3)/6 = (A^2 * A).sum()/6, что в разы
        быстрее поэлементного подсчёта networkx.
        """
        cfg = self.cfg
        lo = t - cfg.window
        while self.tx_window and self.tx_window[0][0] < lo:
            self.tx_window.popleft()

        rows: list[int] = []
        cols: list[int] = []
        unique_buyers: dict[int, set[int]] = defaultdict(set)
        for (tt, b, s, v) in self.tx_window:
            rows.append(b)
            cols.append(s)
            unique_buyers[s].add(b)

        g = nx.DiGraph()
        g.add_nodes_from(range(cfg.N))
        g.add_edges_from(zip(rows, cols))

        scc_id = np.zeros(cfg.N, dtype=int)
        scc_size: dict[int, int] = {}
        for cid, comp in enumerate(nx.strongly_connected_components(g)):
            for node in comp:
                scc_id[node] = cid
            scc_size[cid] = len(comp)

        # кластеризация через матрицу смежности (транзитивность)
        if rows:
            ri = np.asarray(rows)
            ci = np.asarray(cols)
            A = np.zeros((cfg.N, cfg.N), dtype=np.float64)
            A[ri, ci] = 1.0
            A[ci, ri] = 1.0
            deg = A.sum(axis=1)
            triads = (float(deg @ deg) - float(deg.sum())) / 2.0
            if triads > 0:
                A2 = A @ A
                triangles = float((A2 * A).sum()) / 6.0
                clust = 3.0 * triangles / triads
            else:
                clust = 0.0
        else:
            clust = 0.0

        return g, scc_id, scc_size, unique_buyers, clust

    def _eta(self, buyer: Agent, seller: Agent, g, scc_id, scc_size, unique_buyers) -> float:
        """Коэффициент полезной эмиссии eta_ij.

        eta_ij = independence_ij * diversity_i, где
            independence_ij: 0.05 при встречной сделке i<->j (цикл длины 2),
                            0.15 при принадлежности к одной КСС (замкнутый цикл),
                            1.0 иначе;
            diversity_i = n_buyers / (n_buyers + diversity_k) — аналог
                Quadratic Funding: много уникальных покупателей > один крупный.
        """
        cfg = self.cfg
        b, s = buyer.id, seller.id
        mutual = g.has_edge(b, s) and g.has_edge(s, b)
        if mutual:
            indep = cfg.mutual_penalty
        elif (scc_size.get(int(scc_id[b]), 1) > 1
              and scc_size.get(int(scc_id[b]), 1) <= cfg.scc_max_penalize_size
              and scc_id[b] == scc_id[s]):
            indep = cfg.scc_penalty
        else:
            indep = 1.0

        nb = len(unique_buyers.get(s, set()))
        diversity = nb / (nb + cfg.diversity_k)
        return indep * diversity

    def _select_jury(self, exclude: set[int]) -> list[Agent]:
        """Выбирает присяжных — живых агентов с наивысшей репутацией."""
        candidates = [a for a in self.agents if a.alive and a.id not in exclude]
        if not candidates:
            return []
        candidates.sort(key=lambda a: a.reputation, reverse=True)
        return candidates[: min(self.cfg.jury_size, len(candidates))]

    # ------------------------------------------------------------------
    # Главный цикл
    # ------------------------------------------------------------------
    def run(self) -> dict[str, list[float]]:
        cfg = self.cfg
        hist: dict[str, list[float]] = defaultdict(list)

        P_goods0 = cfg.goods_price_scale * self.M / max(self.industry.G, 1e-6)
        P_goods = P_goods0

        for t in range(cfg.T):
            inflation_pressure = max(0.0, P_goods / P_goods0 - 1.0) if P_goods0 > 0 else 0.0

            # 1. Декларация цен труда
            for a in self.agents:
                if a.alive:
                    a.declare_price(inflation_pressure)

            emission_t = 0.0
            burn_t = 0.0

            # 2. Налог Харбергера: Tax_i = alpha * P_i.
            #    Доля (1 - redist_share) сжигается; доля redist_share идёт на
            #    перераспределение беднейшим работягам (соц. лифт).
            tax_total = 0.0
            for a in self.agents:
                if a.alive:
                    tax = min(cfg.alpha * a.p, a.balance)
                    a.balance -= tax
                    tax_total += tax

            burned = (1.0 - cfg.redist_share) * tax_total
            self.M -= burned
            burn_t += burned

            redist_pool = cfg.redist_share * tax_total
            if redist_pool > 0:
                workers = sorted(
                    (a for a in self.agents if a.alive and isinstance(a, Worker)),
                    key=lambda a: a.balance,
                )
                k = max(1, int(round(cfg.redist_share * len(workers))))
                recipients = workers[:k]
                if recipients:
                    share = redist_pool / len(recipients)
                    for a in recipients:
                        a.balance += share
                        a.h = min(a.h + cfg.redist_h_gain, cfg.h_cap)

            alive = [a for a in self.agents if a.alive]

            # 3. Граф транзакций за скользящее окно
            g, scc_id, scc_size, unique_buyers, clust = self._build_graph(t)

            # 4. Сделки (рынок труда): эмиссия с защитой от сговора.
            #    Веса выбора продавца предвычисляются векторно (цены на такте
            #    фиксированы), чтобы не вычислять exp() для каждой пары агентов.
            p_arr = np.array([a.p if a.alive else 0.0 for a in self.agents])
            fair_arr = np.array([a.fair_price() if a.alive else np.inf for a in self.agents])
            alive_mask = np.array([a.alive for a in self.agents], dtype=bool)
            is_cartel = np.array([isinstance(a, Cartel) for a in self.agents], dtype=bool)

            premium = np.maximum(0.0, p_arr - fair_arr)
            att = np.where(alive_mask, np.exp(-premium / cfg.price_temp), 0.0)
            att_cartel = np.where(alive_mask, np.where(is_cartel, 1.0, 0.0), 0.0)

            suspicious: list[tuple[Agent, Agent, float, float]] = []
            for buyer in alive:
                w = att_cartel if isinstance(buyer, Cartel) else att
                for _ in range(cfg.purchases_per_agent):
                    ww = w.copy()
                    ww[buyer.id] = 0.0
                    total = ww.sum()
                    if total <= 0:
                        break
                    seller = self.agents[int(self.rng.choice(cfg.N, p=ww / total))]
                    V = seller.p
                    if buyer.balance < V * (1.0 + cfg.beta):
                        continue

                    eta = self._eta(buyer, seller, g, scc_id, scc_size, unique_buyers)
                    mint = eta * cfg.emission_base * V
                    fee = cfg.beta * V

                    # перевод: покупатель платит цену + комиссию, продавец
                    # получает цену + эмиссионный бонус за труд.
                    buyer.balance -= V * (1.0 + cfg.beta)
                    seller.balance += V + mint
                    self.M += mint - fee
                    emission_t += mint
                    burn_t += fee

                    self.tx_window.append((t, buyer.id, seller.id, V))
                    unique_buyers[seller.id].add(buyer.id)

                    ratio = V / max(seller.fair_price(), 1e-9)
                    if ratio <= 1.5:
                        seller.reputation += 0.01
                    else:
                        seller.reputation -= 0.05

                    if ratio > cfg.audit_price_ratio:
                        suspicious.append((buyer, seller, V, ratio))

            # 5. Иммунный ответ сети (децентрализованный арбитраж)
            for buyer, seller, V, ratio in suspicious:
                if self.rng.random() > cfg.audit_prob:
                    continue
                mutual = g.has_edge(buyer.id, seller.id) and g.has_edge(seller.id, buyer.id)
                fake = ((isinstance(buyer, Cartel) and isinstance(seller, Cartel))
                        or mutual
                        or ratio > 2.0 * cfg.audit_price_ratio)
                if not fake:
                    continue

                pen_b = min(buyer.balance, V)
                pen_s = min(seller.balance, V)
                buyer.balance -= pen_b
                seller.balance -= pen_s
                self.M -= (pen_b + pen_s)
                burn_t += (pen_b + pen_s)
                buyer.reputation -= 0.5
                seller.reputation -= 0.5

                jurors = self._select_jury(exclude={buyer.id, seller.id})
                reward = (pen_b + pen_s) * cfg.jury_reward_share
                if jurors:
                    share = reward / len(jurors)
                    for j in jurors:
                        j.balance += share
                        j.reputation += 0.02

            # 6. Промышленность: амортизация и созревание инвестиций
            self.industry.depreciate()
            # амортизация доли инженеров в капитале (зеркалирует K)
            for a in self.agents:
                if isinstance(a, Engineer):
                    a.cap_owned *= (1.0 - cfg.delta)

            due = [p for p in self.pipeline if p[0] == t]
            self.pipeline = [p for p in self.pipeline if p[0] != t]
            for _, A, advance, eid in due:
                shock = self.rng.lognormal(mean=0.0, sigma=cfg.capital_shock_sigma)
                k_add = A * cfg.invest_convert * shock
                self.industry.K += k_add
                eng = self.agents[eid]
                eng.cap_owned += k_add
                if shock < cfg.project_threshold:
                    # проект не достиг порога -> аванс сжигается из залога
                    burn_amt = min(eng.escrow, advance, eng.balance)
                    eng.escrow -= burn_amt
                    eng.balance -= burn_amt
                    self.M -= burn_amt
                    burn_t += burn_amt

            # 7. Инвестиции инженеров (авансовая эмиссия под будущий выпуск)
            for a in self.agents:
                if a.alive and isinstance(a, Engineer):
                    A = a.invest_amount()
                    if A <= 0:
                        continue
                    advance = A * cfg.advance_rate
                    a.balance += advance
                    a.escrow += advance
                    self.M += advance
                    emission_t += advance
                    self.pipeline.append((t + cfg.tau, A, advance, a.id))

            # 8. Производство товаров
            G_labor, G_capital = self.industry.produce(cfg, self.agents)

            # 9. Рынок товаров: цена, потребление, распределение выручки
            G = self.industry.G
            P_goods = cfg.goods_price_scale * self.M / max(G, 1e-6)

            D = sum(a.h * cfg.consumption_rate for a in alive)
            afford = 0.0
            for a in alive:
                need = a.h * cfg.consumption_rate
                afford += min(need, a.balance / P_goods if P_goods > 0 else 0.0)

            C = min(D, G, afford)
            revenue = 0.0
            if D > 0:
                for a in alive:
                    need = a.h * cfg.consumption_rate
                    c_i = C * need / D
                    spend = min(c_i * P_goods, a.balance)
                    a.balance -= spend
                    revenue += spend
            self.industry.G -= C

            # распределение выручки производителям:
            #   рабочие — пропорционально труду H_i,
            #   инженеры — пропорционально залогу (доле в капитале).
            total_prod = G_labor + G_capital
            if total_prod > 0 and revenue > 0:
                labor_share = G_labor / total_prod
                capital_share = G_capital / total_prod

                # трудовая выручка — пропорционально фактическому выпуску товаров
                # (работяги + мимикрирующие мошенники, честно производящие «под прикрытием»)
                labor_producers = [(a, a.produce_goods()) for a in alive]
                total_lp = sum(p for _, p in labor_producers)
                if total_lp > 0:
                    for a, p in labor_producers:
                        if p > 0:
                            a.balance += revenue * labor_share * (p / total_lp)

                engineers = [a for a in alive if isinstance(a, Engineer)]
                if engineers:
                    total_cap = sum(a.cap_owned for a in engineers)
                    for a in engineers:
                        share = (a.cap_owned / total_cap) if total_cap > 0 else (1.0 / len(engineers))
                        a.balance += revenue * capital_share * share

            # 10. Банкротство
            for a in self.agents:
                if a.alive and a.balance <= cfg.bankruptcy_threshold:
                    a.alive = False
                    a.bankrupt_tick = t
                    a.balance = 0.0

            # 11. Запись истории
            hist["M"].append(self.M)
            hist["G"].append(self.industry.G)
            hist["P_goods"].append(P_goods)
            hist["K"].append(self.industry.K)
            hist["emission"].append(emission_t)
            hist["burn"].append(burn_t)
            hist["clustering"].append(clust)
            for tn in ("Worker", "Engineer", "Speculator", "Cartel"):
                group = [a for a in self.agents if a.type_name == tn]
                caps = [a.balance for a in group if a.alive]
                hist[f"{tn}_cap"].append(float(np.mean(caps)) if caps else 0.0)
                hist[f"{tn}_alive"].append(float(sum(1 for a in group if a.alive)))

        self.history = hist
        return hist
