"""P2-01 — Bot v0 : les références à battre.

    naive(1), naive(2)        cotations symétriques fixes à ±1 et ±2 niveaux de grille (actions 0 et 4)
    AvellanedaStoikov(gamma)  prix de réservation et écart optimal d'Avellaneda et Stoikov (2008)

Toutes sont des politiques obs -> action utilisables par evaluate(), dans le même espace d'actions
que les agents (Discrete(10)) : c'est ce qui rend la comparaison équitable.

Avellaneda-Stoikov, avec τ = T − t en secondes :

    r = s − q·γ·σ²·τ                                         prix de réservation
    δ_a + δ_b = γ·σ²·τ + (2/γ)·ln(1 + γ/k)                   écart total
    δ_bid = (s − r) + écart/2 ,  δ_ask = (r − s) + écart/2   cotations centrées sur r

Unité de stock. Le modèle suppose que chaque exécution échange UNE unité de l'actif. Ici une exécution
échange un ordre de `size` BTC : l'unité du modèle est donc l'ordre, et q compte des ordres
(q_ordres = q_BTC / size). Avec q en BTC, le terme de stock serait divisé par 1 000 et l'écart serait
faux d'autant (la formule n'est pas invariante par changement d'unité).
γ est alors une aversion au risque par ordre, en 1/USDT, réglée sur les graines de validation.

Conversion en actions : niveau = arrondi(δ / tick), borné à [1, 3]. σ, k, tick et dt sont lus sur
le simulateur de l'environnement à chaque pas (ils changent d'un épisode à l'autre en marchés variés).
"""
from __future__ import annotations

import math

import numpy as np

from finance_project.env.mm_env import ACTIONS


def naive(level: int):
    """Cotation symétrique fixe à ±level niveaux de grille."""
    action = ACTIONS.index((level, level))

    def policy(obs) -> int:
        return action

    policy.__name__ = f"naif_{level}"
    return policy


class AvellanedaStoikov:
    def __init__(self, env, gamma: float, sigma: float | None = None, k: float | None = None):
        """sigma, k : valeurs figées (P3-03, tests de stress : la formule garde ses paramètres calibrés et
        ne voit pas que le marché a changé). None : lit ceux du simulateur à chaque pas."""
        self.env = env.unwrapped
        self.gamma = float(gamma)
        self.sigma = None if sigma is None else float(sigma)
        self.k = None if k is None else float(k)

    def quotes(self, obs) -> tuple[float, float]:
        """Décalages (δ_bid, δ_ask) en USDT, avant arrondi à la grille."""
        u, sim, g = self.env, self.env.sim, self.gamma
        sigma = sim.sigma if self.sigma is None else self.sigma
        k = sim.k if self.k is None else self.k
        q = float(obs[0]) * u.q_max / sim.size            # stock en ordres
        tau = float(obs[1]) * u.T * sim.dt                # temps restant, s
        risk = g * sigma ** 2 * tau
        half = 0.5 * (risk + (2.0 / g) * math.log1p(g / k))
        skew = q * risk                                   # s − r
        return skew + half, -skew + half

    def levels(self, obs) -> tuple[int, int]:
        tick = self.env.sim.tick
        db, da = self.quotes(obs)
        clip = lambda d: int(min(3, max(1, round(d / tick))))
        return clip(db), clip(da)

    def __call__(self, obs) -> int:
        return ACTIONS.index(self.levels(obs))


def tune_gamma(make_env, gammas, seeds, evaluate_fn=None) -> tuple[float, dict]:
    """Choisit γ sur les graines de VALIDATION : la plus forte récompense moyenne (l'objectif que
    maximisent aussi les agents). Renvoie (γ retenu, {γ: métriques})."""
    from finance_project.eval.evaluate import evaluate

    evaluate_fn = evaluate_fn or evaluate
    res = {}
    for g in gammas:
        env = make_env()
        res[float(g)] = evaluate_fn(AvellanedaStoikov(env, g), env, seeds)
    best = max(res, key=lambda g: res[g]["reward_mean"])
    return best, res


GAMMA_GRID = [float(x) for x in np.logspace(-6, 0, 13)]   # 1e-6 … 1, demi-décades
