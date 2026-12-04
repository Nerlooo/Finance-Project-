"""Simulateur PROVISOIRE pour débloquer P1-03 en attendant P1-02 (Quentin).

À remplacer par src/sim/market.py (MarketSim) dès qu'il existe.
Le vrai simulateur doit respecter le même contrat, utilisé par MarketMakingEnv :

    sim.reset(rng)                      -> None   (repart de s0, cash = 0, q = 0)
    sim.step(bid_ticks, ask_ticks)      -> dict   (None = pas de cotation de ce côté)
        clés : bid_fill (bool), ask_fill (bool), fees (USDT payés ce pas)
    sim.mid, sim.cash, sim.q            (prix moyen USDT, cash USDT, stock BTC)
    sim.value                           = cash + q * mid
    sim.imbalance                       déséquilibre du flux dans [-1, 1]
    sim.spread                          écart du marché en USDT
    sim.tick, sim.sigma, sim.dt         paramètres de marché

Modèle (Avellaneda-Stoikov) :
    mid : mouvement brownien  s_{t+1} = s_t + sigma * sqrt(dt) * Z
    une cotation à delta du mid est exécutée avec la probabilité 1 - exp(-A exp(-k delta) dt)
"""
from __future__ import annotations

import math

import numpy as np

# Valeurs provisoires : seront remplacées par configs/market.yaml (P1-01).
# Choisies pour respecter les proportions du modèle d'Avellaneda-Stoikov
# (demi-écart optimal de l'ordre de quelques mouvements de prix d'un pas).
DEFAULT_MARKET = dict(
    s0=96_000.0,     # USDT, prix initial
    sigma=1.0,       # USDT / sqrt(s), volatilité du mid
    A=1.0,           # 1/s, intensité d'exécution à delta = 0
    k=1.0,           # 1/USDT, décroissance de l'intensité avec delta
    tick=0.5,        # USDT, pas de la grille de cotation (niveaux 1, 2, 3 = 0,5 / 1 / 1,5 USDT)
                     # règle : pas ≈ 1/(2k), pour que le demi-écart optimal d'A-S (≈ 1/k) soit dans la grille
    dt=1.0,          # s, durée d'un pas
    fee=0.0,         # frais maker : 0 (hypothèse d'Avellaneda-Stoikov) ; 0.0002 en test de stress
    size=0.001,      # BTC par ordre
)


class StubMarketSim:
    def __init__(self, **params):
        p = {**DEFAULT_MARKET, **params}
        self.s0, self.sigma, self.A, self.k = p["s0"], p["sigma"], p["A"], p["k"]
        self.tick, self.dt, self.fee, self.size = p["tick"], p["dt"], p["fee"], p["size"]
        self.rng = np.random.default_rng()
        self.reset(self.rng)

    # --- contrat ---------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.mid, self.cash, self.q = self.s0, 0.0, 0.0
        self.imbalance, self.spread = 0.0, self.tick

    def _fill_prob(self, delta: float) -> float:
        return 1.0 - math.exp(-self.A * math.exp(-self.k * delta) * self.dt)

    def step(self, bid_ticks: int | None, ask_ticks: int | None) -> dict:
        r = self.rng.random(3)
        bid_fill = bid_ticks is not None and r[0] < self._fill_prob(bid_ticks * self.tick)
        ask_fill = ask_ticks is not None and r[1] < self._fill_prob(ask_ticks * self.tick)
        fees = 0.0
        if bid_fill:  # on achète à mid - delta
            px = self.mid - bid_ticks * self.tick
            self.cash -= px * self.size
            self.q += self.size
            fees += px * self.size * self.fee
        if ask_fill:  # on vend à mid + delta
            px = self.mid + ask_ticks * self.tick
            self.cash += px * self.size
            self.q -= self.size
            fees += px * self.size * self.fee
        self.cash -= fees
        self.q = round(self.q, 9)  # évite 0.019999999 au lieu de 0.02
        # flux de marché fictif (sans pouvoir prédictif, juste pour remplir l'état)
        self.imbalance = float(np.tanh(self.rng.normal()))
        # le mid bouge APRÈS les exécutions : le stock porté subit le risque de prix
        self.mid += self.sigma * math.sqrt(self.dt) * self.rng.standard_normal()
        return dict(bid_fill=bool(bid_fill), ask_fill=bool(ask_fill), fees=fees)

    @property
    def value(self) -> float:
        return self.cash + self.q * self.mid
