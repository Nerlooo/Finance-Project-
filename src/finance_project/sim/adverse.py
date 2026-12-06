"""v4 — Simulateur avec sélection adverse et flux d'ordres informatif.

Constat de la session réelle (sessions/20261206-162923_v3) : dans StubMarketSim, une exécution arrive
indépendamment du mouvement du prix (+1,03 USDT/BTC par exécution pour v3) ; sur Binance, on est exécuté
parce que le prix traverse la cotation (−0,3 à −2,3 USDT/BTC pour tous les bots). Ce simulateur ajoute :

1. Un signal de flux persistant x_t (AR(1), variance 1) : x_{t+1} = ρ·x_t + √(1−ρ²)·ε.
   L'état voit imbalance = tanh(x_t), comme le déséquilibre du carnet en réel.
2. Un prix qui dérive dans le sens du flux : sur un pas, ΔS = σ√dt·(β·x_t + √(1−β²)·Z).
   Le chemin est simulé en n_sub sous-pas à l'intérieur de la seconde.
3. Deux sources d'exécution :
   - traversée (informée) : l'ask est exécuté si le chemin monte jusqu'à lui, le bid s'il descend jusqu'à lui ;
     c'est exactement la sélection adverse (on est servi quand le prix va contre nous) ;
   - flux « innocent » : comme dans StubMarketSim, probabilité 1 − exp(−A_u·e^{−kδ}·dt), indépendante du prix.
Le contrat (reset, step, mid, cash, q, value, imbalance, spread, tick, sigma, …) est celui de StubMarketSim.
"""
from __future__ import annotations

import math

import numpy as np

from finance_project.sim.stub import DEFAULT_MARKET, StubMarketSim

ADVERSE_DEFAULTS = dict(
    rho=0.8,       # persistance du flux d'une seconde à l'autre (signal utile sur quelques secondes)
    beta=0.4,      # part prévisible du mouvement de prix (16 % de la variance)
    A_u=0.5,       # 1/s, intensité du flux innocent à δ = 0 (le reste des exécutions vient des traversées)
    n_sub=10,      # sous-pas par seconde pour le chemin du prix
)


class AdverseMarketSim(StubMarketSim):
    def __init__(self, **params):
        p = {**ADVERSE_DEFAULTS, **params}
        self.rho, self.beta, self.A_u, self.n_sub = p.pop("rho"), p.pop("beta"), p.pop("A_u"), int(p.pop("n_sub"))
        super().__init__(**{k: v for k, v in p.items() if k in DEFAULT_MARKET})

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self.x = float(rng.standard_normal())
        self.imbalance = math.tanh(self.x)
        self.n_cross = self.n_noise = 0

    def step(self, bid_ticks, ask_ticks) -> dict:
        n, dt = self.n_sub, self.dt
        # chemin du prix pendant la seconde (relatif au mid de départ)
        drift = self.beta * self.x * self.sigma * dt / n
        incr = drift + self.sigma * math.sqrt(1 - self.beta ** 2) * math.sqrt(dt / n) * self.rng.standard_normal(n)
        path = np.cumsum(incr)
        hi, lo, move = float(path.max()), float(path.min()), float(path[-1])
        u = self.rng.random(2)

        fees, fills = 0.0, {"bid_fill": False, "ask_fill": False}
        for side, lvl, sign, ur in (("bid", bid_ticks, -1, u[0]), ("ask", ask_ticks, 1, u[1])):
            if lvl is None:
                continue
            delta = lvl * self.tick
            crossed = (hi >= delta) if sign > 0 else (lo <= -delta)
            noise = ur < 1.0 - math.exp(-self.A_u * math.exp(-self.k * delta) * dt)
            if crossed or noise:
                px = self.mid + sign * delta
                self.cash += sign * px * self.size          # vente : +px ; achat : −px
                self.q -= sign * self.size
                fees += px * self.size * self.fee
                fills[f"{side}_fill"] = True
                self.n_cross += int(crossed)
                self.n_noise += int(noise and not crossed)
        self.cash -= fees
        self.q = round(self.q, 9)
        self.mid += move
        # nouveau flux (persistant) : il annonce le mouvement du pas suivant
        self.x = self.rho * self.x + math.sqrt(1 - self.rho ** 2) * float(self.rng.standard_normal())
        self.imbalance = math.tanh(self.x)
        return {**fills, "fees": fees}
