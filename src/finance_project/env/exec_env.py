"""P3-04 (option) — Exécution optimale d'un gros ordre : vendre X BTC en N pas en limitant l'impact.

Modèle d'Almgren et Chriss (2000), en temps discret (un pas = `tau` secondes) :

    prix « juste »      S_{j+1} = S_j + σ·√τ·ε_j − γ·v_j          (impact permanent γ)
    prix d'exécution    S̃_j    = S_j − η·v_j                       (impact temporaire η)
    coût                IS      = X·S_0 − Σ v_j·S̃_j                (implementation shortfall, en USDT)

v_j = quantité vendue au pas j (BTC). La vente doit être terminée au dernier pas.
Objectif moyenne-variance : E[IS] + λ·Var[IS]. Pour une stratégie fixée à l'avance,
Var[IS] = σ²τ·Σ x_j² où x_j est le stock restant après le pas j.

Action : la **fraction du stock restant** à vendre ce pas-ci. Deux formes, même marché :
- `action_mode="fraction"` (références) : la fraction elle-même, dans [0, 1] ;
- `action_mode="multiplicateur"` (agent) : u dans [−1, 1], fraction = min(1, f_TWAP·4^u) où f_TWAP = 1/(N − j).
  u = 0 suit le TWAP ; l'agent peut aller 4 fois plus vite ou plus lentement. Sans cette forme, une politique
  gaussienne initialisée en 0 vend la moitié du temps tout le stock d'un coup et PPO apprend mal.
État : stock restant / X, temps restant / N, écart de prix (S − S_0) / (σ√(τN)).
Récompense par pas : −[coût d'impact du pas + λ·σ²τ·x_{j+1}²] / échelle, avec coût d'impact
v_j·(γ·(déjà vendu) + η·v_j). On retire de l'IS le terme de bruit Σ x_{k+1}·σ√τ·ε_k : il est d'espérance nulle
(le stock x_{k+1} est décidé avant ε_k), donc l'objectif optimisé ne change pas, mais la récompense n'est plus
noyée dans le bruit du prix (écart type de l'IS ≈ 6 fois l'écart de coût entre stratégies).
La somme des récompenses vaut −(E[IS | trajectoire] + λ·σ²τ·Σx²) / échelle.

Paramètres : σ du marché calibré (configs/market.yaml) ; η, γ et λ sont **choisis** (pas de calibration
de l'impact sur nos données) pour que l'impact d'un TWAP coûte environ 2 points de base et que le
compromis coût / risque soit visible (κN ≈ 2).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class ExecConfig:
    X: float = 10.0          # BTC à vendre
    N: int = 20              # pas
    tau: float = 30.0        # secondes par pas (10 minutes au total)
    s0: float = 46768.26     # USDT (configs/market.yaml)
    sigma: float = 10.9568   # USDT/√s (configs/market.yaml)
    eta: float = 18.7        # impact temporaire, USDT par BTC pour 1 BTC vendu dans le pas
    gamma: float = 2.5       # impact permanent, USDT par BTC vendu
    lam: float = 5.2e-5      # aversion au risque λ, 1/USDT
    scale: float = 100.0     # USDT, échelle de la récompense

    @property
    def sigma_step(self) -> float:
        return self.sigma * math.sqrt(self.tau)

    def to_dict(self) -> dict:
        return asdict(self)


class ExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: ExecConfig | None = None, action_mode: str = "multiplicateur"):
        super().__init__()
        self.cfg = cfg or ExecConfig()
        if action_mode not in ("multiplicateur", "fraction"):
            raise ValueError(action_mode)
        self.action_mode = action_mode
        lo = 0.0 if action_mode == "fraction" else -1.0
        self.action_space = spaces.Box(lo, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(np.array([0, 0, -5], np.float32), np.array([1, 1, 5], np.float32))
        self.reset(seed=0)

    def _obs(self):
        c = self.cfg
        dev = (self.S - c.s0) / (c.sigma_step * math.sqrt(c.N))
        return np.array([self.x / c.X, (c.N - self.j) / c.N, np.clip(dev, -5, 5)], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # graine donnée : marché reproductible ; sinon tirée du générateur de Gymnasium (entraînement SB3)
        self.rng = np.random.default_rng(seed if seed is not None else int(self.np_random.integers(2**31)))
        self.eps = self.rng.standard_normal(self.cfg.N)      # bruit tiré d'avance : même marché pour toutes les stratégies
        self.j, self.x, self.S = 0, self.cfg.X, self.cfg.s0
        self.cost, self.risk, self.impact = 0.0, 0.0, 0.0
        self.path = [self.x]
        return self._obs(), {}

    def step(self, action):
        c = self.cfg
        a = float(np.asarray(action, dtype=float).ravel()[0])
        if self.action_mode == "fraction":
            frac = float(np.clip(a, 0.0, 1.0))
        else:
            frac = min(1.0, 4.0 ** float(np.clip(a, -1.0, 1.0)) / (c.N - self.j))
        v = self.x if self.j == c.N - 1 else frac * self.x      # dernier pas : tout ce qui reste
        exec_price = self.S - c.eta * v
        dcost = v * (c.s0 - exec_price)
        dimpact = v * (c.gamma * (c.X - self.x) + c.eta * v)     # sans le bruit du prix
        self.x -= v
        drisk = c.lam * c.sigma_step ** 2 * self.x ** 2
        self.S = self.S + c.sigma_step * self.eps[self.j] - c.gamma * v
        self.j += 1
        self.cost += dcost
        self.risk += drisk
        self.impact += dimpact
        self.path.append(self.x)
        done = self.j >= c.N
        info = {"v": v, "x": self.x, "S": self.S, "is": self.cost, "is_bp": 1e4 * self.cost / (c.X * c.s0)}
        return self._obs(), -(dimpact + drisk) / c.scale, done, False, info


# ------------------------------------------------------------------ références
def twap_fractions(N: int) -> np.ndarray:
    """TWAP : X/N par pas, soit au pas j la fraction 1/(N−j) du stock restant."""
    return np.array([1.0 / (N - j) for j in range(N)])


def ac_kappa(cfg: ExecConfig, lam: float | None = None) -> float:
    """κ discret d'Almgren-Chriss : cosh(κ) = 1 + λσ²τ / (2η̃), η̃ = η − γ/2 (un pas = une unité de temps)."""
    lam = cfg.lam if lam is None else lam
    eta_t = cfg.eta - cfg.gamma / 2
    return math.acosh(1.0 + lam * cfg.sigma_step ** 2 / (2.0 * eta_t))


def ac_trajectory(cfg: ExecConfig, lam: float | None = None) -> np.ndarray:
    """Stock restant x_j = X·sinh(κ(N−j)) / sinh(κN), j = 0..N."""
    k, N = ac_kappa(cfg, lam), cfg.N
    if k < 1e-9:
        return cfg.X * (1 - np.arange(N + 1) / N)
    return cfg.X * np.sinh(k * (N - np.arange(N + 1))) / math.sinh(k * N)


def fractions_from_path(x: np.ndarray) -> np.ndarray:
    """Fractions du stock restant vendues à chaque pas, pour suivre une trajectoire de stock donnée."""
    return np.array([(x[j] - x[j + 1]) / x[j] if x[j] > 0 else 1.0 for j in range(len(x) - 1)])


class FixedSchedule:
    """Politique obs -> action qui suit une liste de fractions (TWAP, Almgren-Chriss, vente immédiate)."""

    def __init__(self, fractions, N: int):
        self.f, self.N = np.asarray(fractions, float), N

    def __call__(self, obs):
        j = self.N - int(round(float(obs[1]) * self.N))
        return np.array([self.f[min(j, self.N - 1)]], np.float32)


def expected_cost(cfg: ExecConfig, x: np.ndarray) -> tuple[float, float]:
    """(E[IS], Var[IS]) d'une trajectoire déterministe, formules d'Almgren-Chriss en temps discret."""
    v = -np.diff(x)
    e = 0.5 * cfg.gamma * cfg.X ** 2 + (cfg.eta - cfg.gamma / 2) * float(np.sum(v ** 2))
    var = cfg.sigma_step ** 2 * float(np.sum(x[1:] ** 2))
    return e, var


def run(policy, env: ExecutionEnv, seeds) -> dict:
    """Mesure une politique sur des graines : IS (bp), écart type, objectif E + λVar (USDT), trajectoire moyenne."""
    is_usdt, paths, rewards, objs = [], [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done, tot = False, 0.0
        while not done:
            a = policy(obs) if callable(policy) else policy.predict(obs, deterministic=True)[0]
            obs, r, done, _, info = env.step(a)
            tot += r
        is_usdt.append(env.cost)
        objs.append(env.impact + env.risk)
        paths.append(env.path)
        rewards.append(tot)
    c = env.cfg
    is_usdt = np.array(is_usdt)
    notional = c.X * c.s0
    m, sd = float(is_usdt.mean()), float(is_usdt.std(ddof=1))
    return {
        "is_moyen_usdt": m, "is_ecart_type_usdt": sd,
        "is_moyen_bp": 1e4 * m / notional, "is_ecart_type_bp": 1e4 * sd / notional,
        "is_ic95_bp": [1e4 * (m - 1.96 * sd / math.sqrt(len(is_usdt))) / notional,
                       1e4 * (m + 1.96 * sd / math.sqrt(len(is_usdt))) / notional],
        "objectif_usdt": m + c.lam * sd ** 2,                     # E + λVar estimés sur l'IS réalisé (bruité)
        "objectif_sans_bruit_usdt": float(np.mean(objs)),         # E[IS] + λσ²τΣx², faible variance
        "recompense_moyenne": float(np.mean(rewards)),
        "trajectoire_moyenne": np.mean(paths, axis=0).round(4).tolist(),
    }
