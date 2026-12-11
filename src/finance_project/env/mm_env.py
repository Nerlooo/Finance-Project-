"""P1-03 — Environnement Gymnasium de tenue de marché (MarketMakingEnv).

Relie le simulateur de marché (P1-02) aux algorithmes de Stable-Baselines3,
selon le MDP de docs/mdp.md (P0-05).

    État : Box(-1, 1, shape=(5,))
        0  q / q_max                     stock normalisé
        1  (T - t) / T                   temps restant
        2  tanh(vol / sigma - 1)         volatilité récente relative à sigma
        3  déséquilibre du flux          déjà dans [-1, 1]
        4  tanh(Δmid_10 / (sigma √10))   tendance courte (10 pas)
    (L'écart du marché sera ajouté quand le simulateur rejouera un vrai carnet :
     dans le mouvement brownien il est constant et n'apporte rien.)

    Action : Discrete(10)
        0..8 -> (décalage bid, décalage ask) en ticks, dans {1,2,3} x {1,2,3}
        9    -> ne pas coter

    Récompense : R_t = V_t - V_{t-1} - phi * q_t^2
        V = cash + q * mid. Les frais sont déjà retirés du cash par le
        simulateur : ils sont donc inclus dans ΔV (ne pas les soustraire deux fois).

    Marchés variés (P3-02) : randomize={"sigma": (lo, hi), "k": (lo, hi)} tire à chaque reset un
        FACTEUR (log-uniforme) appliqué à la valeur de base du simulateur (celle de sa création), avec le
        générateur de l'épisode : reproductible par graine. (0.5, 2.0) = de ÷2 à ×2 autour du marché calibré.
        Sur le simulateur provisoire (σ = k = 1), facteur et valeur sont identiques : v3 et v4 inchangés.
        La volatilité de l'état est normalisée par sigma_ref (σ du simulateur à la création), fixe.

    Simulateur par défaut : MarketSim calibré sur Binance (configs/market.yaml, P1-01 / P1-02).
        φ par défaut : celui de configs/market.yaml (clé phi), sinon 5 (simulateur provisoire).

    Actions continues (v3b) : continuous_actions=True -> Box(-1, 1, (2,)), niveau = 2 + a dans [1, 3]
        (décalage = niveau × tick) ; pas d'action « ne pas coter ».

    info (utilisé par evaluate(), P1-04) : pnl, q, n_trades, mid, cash, t, fees,
        bid_blocked / ask_blocked (côté retiré par la limite ce pas).

    Limite d'inventaire (|q| <= q_max, toujours respectée) :
        si un achat ferait dépasser +q_max, l'env retire la cotation bid ;
        si une vente ferait dépasser -q_max, il retire la cotation ask.
        L'agent garde ses 10 actions ; seul le côté interdit est ignoré.
        C'est la contrainte de Guéant, Lehalle et Fernandez-Tapia (2013)
        et la règle de Spooner et al. (2018). Pas de pénalité terminale :
        elle serait un hyperparamètre de plus et pousserait à finir tôt.

    Fin d'épisode : terminated = True à t = T, et seulement là
        (le temps restant est dans l'état, donc c'est une vraie fin).
        Tous les épisodes durent T pas : les métriques sont comparables.
"""
from __future__ import annotations

import itertools
import math
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from finance_project.sim.market import MARKET_FILE, MarketSim
from finance_project.sim.stub import StubMarketSim

# Table des actions : index -> (bid_ticks, ask_ticks) ; None = pas de cotation.
ACTIONS: list[tuple[int | None, int | None]] = list(itertools.product((1, 2, 3), (1, 2, 3)))
ACTIONS.append((None, None))

OBS_NAMES = ["q_norm", "time_left", "vol_rel", "imbalance", "trend"]

# Marché utilisé quand on ne passe pas de simulateur (D25) : "calibre" (MarketSim, P1-02) ou "provisoire"
# (StubMarketSim). Les scripts d'entraînement des versions déjà rangées fixent "provisoire" pour que
# les relancer redonne leurs résultats au lieu de les écraser avec un autre marché.
MARKETS = ("calibre", "provisoire")
_default_market = "calibre"


def set_default_market(name: str) -> None:
    """Choisit le marché par défaut de MarketMakingEnv : "calibre" ou "provisoire"."""
    global _default_market
    if name not in MARKETS:
        raise ValueError(f"marché inconnu : {name!r} (attendu : {', '.join(MARKETS)})")
    _default_market = name


def default_sim():
    if _default_market == "calibre" and MARKET_FILE.exists():
        return MarketSim.from_config()
    return StubMarketSim()


class MarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        sim=None,
        T: int = 1000,              # pas par épisode (1 000 s)
        q_max: float = 0.02,        # BTC, limite d'inventaire
        phi: float | None = None,   # USDT / BTC^2 / pas, aversion au stock ; None = celui du simulateur
        vol_window: int = 30,       # pas pour la volatilité récente
        trend_window: int = 10,     # pas pour la tendance courte
        randomize: dict | None = None,   # P3-02 : {"sigma": (min, max), "k": (min, max)}, tirés à chaque épisode
        continuous_actions: bool = False,  # P3-02 (v3b) : Box(-1, 1, (2,)) -> niveaux bid/ask continus dans [1, 3]
    ):
        super().__init__()
        if sim is None:
            sim = default_sim()
        self.sim = sim
        if phi is None:
            phi = getattr(sim, "phi_ref", None) or 5.0
        self.T, self.q_max, self.phi = T, q_max, float(phi)
        self.vol_window, self.trend_window = vol_window, trend_window
        self.randomize = dict(randomize) if randomize else None
        # valeurs de base des paramètres tirés : les plages de randomize sont des facteurs de ces valeurs
        self._base = {name: float(getattr(self.sim, name)) for name in (self.randomize or {})}
        self.continuous_actions = continuous_actions
        # Volatilité de référence FIXE pour normaliser l'état : si σ change d'un épisode à l'autre,
        # l'agent doit voir que le marché est plus ou moins agité (sinon vol_rel resterait ≈ 0).
        self.sigma_ref = float(self.sim.sigma)

        if continuous_actions:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(len(OBS_NAMES),), dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)          # initialise self.np_random avec la graine
        if self.randomize:                # marché tiré au hasard (log-uniforme), reproductible par graine
            for name, (lo, hi) in self.randomize.items():
                factor = float(np.exp(self.np_random.uniform(np.log(lo), np.log(hi))))
                setattr(self.sim, name, self._base[name] * factor)
        self.sim.reset(self.np_random)    # le simulateur tire ses aléas du même générateur
        self.t = 0
        self.n_trades = 0
        self.prev_value = self.sim.value
        self.mids = deque([self.sim.mid], maxlen=max(self.vol_window, self.trend_window) + 1)
        return self._obs(), self._info(fills=None)

    def step(self, action):
        if self.continuous_actions:
            a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
            bid_ticks, ask_ticks = 2.0 + float(a[0]), 2.0 + float(a[1])
        else:
            bid_ticks, ask_ticks = ACTIONS[int(action)]
        # limite d'inventaire : on retire le côté qui ferait dépasser |q| > q_max
        size, eps = self.sim.size, 1e-12
        bid_blocked = bid_ticks is not None and self.sim.q + size > self.q_max + eps
        ask_blocked = ask_ticks is not None and self.sim.q - size < -self.q_max - eps
        if bid_blocked:
            bid_ticks = None
        if ask_blocked:
            ask_ticks = None
        fills = self.sim.step(bid_ticks, ask_ticks)
        self.t += 1
        self.n_trades += int(fills["bid_fill"]) + int(fills["ask_fill"])
        self.mids.append(self.sim.mid)

        value = self.sim.value
        q = self.sim.q
        reward = (value - self.prev_value) - self.phi * q * q
        self.prev_value = value

        terminated = self.t >= self.T
        truncated = False

        info = self._info(fills, bid=bid_ticks, ask=ask_ticks,
                          bid_blocked=bid_blocked, ask_blocked=ask_blocked)
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        s = self.sim
        mids = np.fromiter(self.mids, dtype=np.float64)
        sig_step = self.sigma_ref * math.sqrt(s.dt)

        if len(mids) > 2:
            rets = np.diff(mids[-(self.vol_window + 1):])
            vol_rel = math.tanh(rets.std() / sig_step - 1.0)
        else:
            vol_rel = 0.0
        n = min(self.trend_window, len(mids) - 1)
        trend = math.tanh((mids[-1] - mids[-1 - n]) / (sig_step * math.sqrt(n))) if n > 0 else 0.0

        obs = np.array(
            [
                s.q / self.q_max,
                (self.T - self.t) / self.T,
                vol_rel,
                s.imbalance,
                trend,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(self, fills, **extra) -> dict:
        s = self.sim
        info = dict(t=self.t, mid=s.mid, q=s.q, cash=s.cash, pnl=s.value, n_trades=self.n_trades,
                    sigma=s.sigma, k=s.k)
        if fills:
            info.update(fills)
        info.update(extra)
        return info
