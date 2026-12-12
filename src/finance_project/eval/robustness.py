"""P3-03 — Test hors échantillon et tests de stress.

Toutes les versions passent par les mêmes scénarios, avec les mêmes 100 graines de test.

Scénarios (simulateur sur lequel chaque version a été entraînée et mesurée) :
    reference      marché nominal
    vol_x2         volatilité doublée
    choc_-1pct     le prix chute de 1 % d'un coup au milieu de l'épisode
    liquidite_/2   intensité d'exécution A divisée par deux (deux fois moins d'exécutions)
    frais_2bp      frais maker de 0,02 % par exécution (configs/market.yaml, fee_stress)

Le marché est modifié APRÈS la création de l'environnement : l'état reste normalisé par le σ de
référence, donc l'agent voit la volatilité monter (comme dans un vrai changement de régime). La formule
d'Avellaneda-Stoikov garde de même ses σ et k calibrés.

Rejeu réel : la série de prix réelle d'une session Binance remplace le mouvement brownien
(MarketSim.replay) ; épisodes de `T_REPLAY` pas à des départs tirés par graine.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate, load_seeds
from finance_project.sim.market import MARKET_FILE, MarketSim, load_market_config
from finance_project.sim.stub import StubMarketSim

SCENARIOS = {
    "reference": "Marché nominal",
    "vol_x2": "Volatilité doublée",
    "choc_-1pct": "Chute de 1 % au milieu de l'épisode",
    "liquidite_/2": "Deux fois moins d'exécutions (A / 2)",
    "frais_2bp": "Frais de 0,02 % par exécution",
}
SHOCK = -0.01
FEE_STRESS = 0.0002
T_REPLAY = 300
KEEP = ("pnl_mean", "pnl_ci95", "pnl_std", "sharpe_mean", "q_abs_mean", "q_abs_max_mean",
        "reward_mean", "trades_mean")


# ------------------------------------------------------------------ versions
@dataclass
class Version:
    name: str              # clé courte (v0_as, v1, ...)
    label: str             # nom affiché
    market: str            # "provisoire", "calibre" ou "adverse" : marché d'entraînement
    continuous: bool = False

    def policy(self, env):
        """Politique obs -> action pour cet environnement (A-S lit l'environnement)."""
        from finance_project.agents import baselines
        if self.name == "aleatoire":
            from finance_project.eval.evaluate import RandomPolicy
            return RandomPolicy()
        if self.name.startswith("v0_naif"):
            return baselines.naive(int(self.name[-1]))
        if self.name.startswith("v0_as"):
            folder = "models/v0_calibre" if self.market == "calibre" else "models/v0"
            cfg = yaml.safe_load(Path(folder, "config.yaml").read_text(encoding="utf-8"))
            nominal = cfg["marche"]
            # config.yaml arrondit γ (3.16e-05) : on reprend la valeur exacte de la grille de réglage
            g = min(baselines.GAMMA_GRID, key=lambda x: abs(np.log(x / cfg["gamma_retenu"])))
            return baselines.AvellanedaStoikov(env, g, sigma=nominal["sigma"], k=nominal["k"])
        if self.name in ("v1", "v1_calibre"):
            from finance_project.agents.qlearning import QTablePolicy
            return QTablePolicy.load(f"models/{self.name}/q_table.npy")
        if self.name == "v2":
            from finance_project.agents import dqn
            return dqn.load("models/v2/model.zip")
        from finance_project.agents import ppo
        return ppo.load(f"models/{self.name}/model.zip")


VERSIONS_PROVISOIRE = [
    Version("aleatoire", "Aléatoire", "provisoire"),
    Version("v0_naif2", "v0 naïf ±2", "provisoire"),
    Version("v0_as", "v0 Avellaneda-Stoikov", "provisoire"),
    Version("v1", "v1 Q-learning", "provisoire"),
    Version("v2", "v2 DQN", "provisoire"),
    Version("v3", "v3 PPO", "provisoire"),
    Version("v3b", "v3b PPO continu", "provisoire", continuous=True),
    Version("v4", "v4 PPO adverse", "adverse"),
]
VERSIONS_CALIBRE = [
    Version("aleatoire", "Aléatoire", "calibre"),
    Version("v0_naif2", "v0 naïf ±2", "calibre"),
    Version("v0_as", "v0 Avellaneda-Stoikov", "calibre"),
    Version("v1_calibre", "v1-calibre Q-learning", "calibre"),
]

# Rejeu réel (prix BTCUSDT, échelle du marché calibré) : A-S avec le γ réglé sur le marché calibré ;
# v1 à v4, entraînés sur le provisoire, y sont hors de leur marché d'entraînement.
VERSIONS_REJEU = VERSIONS_CALIBRE + VERSIONS_PROVISOIRE[3:]


# ------------------------------------------------------------------ marchés
def add_shock(sim, at: int, frac: float = SHOCK):
    """Après le pas `at` de chaque épisode, le mid saute de `frac` (−0,01 = chute de 1 %)."""
    base_reset, base_step = sim.reset, sim.step
    state = {"t": 0}

    def reset(rng):
        state["t"] = 0
        base_reset(rng)

    def step(bid, ask):
        out = base_step(bid, ask)
        state["t"] += 1
        if state["t"] == at:
            sim.mid *= 1.0 + frac
        return out

    sim.reset, sim.step = reset, step
    return sim


def make_env(market: str, scenario: str, continuous: bool = False, T: int = 1000) -> MarketMakingEnv:
    """Environnement du scénario. market : "provisoire" (StubMarketSim) ou "calibre" (MarketSim).
    φ = celui du marché (5 ou 45) : les récompenses restent comparables entre versions d'un même marché."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scénario inconnu : {scenario}")
    sim = StubMarketSim() if market == "provisoire" else MarketSim.from_config()
    env = MarketMakingEnv(sim=sim, T=T, continuous_actions=continuous)   # σ_ref = σ nominal
    s = env.sim
    if scenario == "vol_x2":
        s.sigma *= 2.0
    elif scenario == "liquidite_/2":
        s.A /= 2.0
    elif scenario == "frais_2bp":
        s.fee = FEE_STRESS
    elif scenario == "choc_-1pct":
        add_shock(s, T // 2)
    return env


_DAYS: dict = {}


def load_real(source):
    """Dossier de session (paper_live.py), journée de bougies 1 s (.zip/.csv) ou MarketData déjà chargé."""
    from finance_project.sim.calibration import MarketData, load_binance_klines
    if isinstance(source, MarketData):
        return source
    p = Path(source)
    if p.suffix in (".zip", ".csv"):
        if str(p) not in _DAYS:                      # 86 400 secondes : chargé une fois par processus
            _DAYS[str(p)] = load_binance_klines(p)
        return _DAYS[str(p)]
    return p


def make_replay_env(session, continuous: bool = False, T: int = T_REPLAY, **overrides) -> MarketMakingEnv:
    """Rejeu de prix réels avec A, k, tick, φ du marché calibré (ou ceux passés dans `overrides`)."""
    sim = MarketSim.replay(load_real(session), horizon=T, **overrides)
    return MarketMakingEnv(sim=sim, T=T, continuous_actions=continuous)


# ------------------------------------------------------------------ mesures
def measure(version: Version, env, seeds=None) -> dict:
    m = evaluate(version.policy(env), env, seeds, name=version.label)
    return {k: m[k] for k in KEEP}


def inventory_profile(version: Version, market: str, seeds=None, at: int | None = None) -> dict:
    """Stock au pas du choc dans le scénario de référence (mêmes graines) : explique l'effet de la chute.
    Perte immédiate due au choc = −q(at) × Δmid ; son signe moyen révèle un biais directionnel."""
    from finance_project.eval.evaluate import _act
    seeds = load_seeds("test") if seeds is None else list(seeds)
    env = make_env(market, "reference", version.continuous)
    at = env.T // 2 if at is None else at
    pol = version.policy(env)
    q_at, q_mean = [], []
    for sd in seeds:
        obs, info = env.reset(seed=sd)
        if hasattr(pol, "reset"):
            pol.reset(sd)
        qs = []
        for t in range(env.T):
            obs, _, te, tr, info = env.step(_act(pol, obs))
            qs.append(info["q"])
            if t + 1 == at:
                q_at.append(info["q"])
            if te or tr:
                break
        q_mean.append(float(np.mean(qs)))
    q_at, mid = np.array(q_at), env.sim.s0
    return {"pas": at, "q_signe_moyen_au_choc": float(q_at.mean()), "q_abs_moyen_au_choc": float(np.abs(q_at).mean()),
            "q_signe_moyen_episode": float(np.mean(q_mean)),
            "effet_moyen_choc": float((q_at * SHOCK * mid).mean()),          # USDT, positif = gain
            "effet_pire_5pct": float(np.quantile(q_at * SHOCK * mid, 0.05))}


def stress_table(versions, market: str, scenarios=None, seeds=None, log=print) -> dict:
    """{version: {scénario: métriques}} sur `market`, mêmes graines de test partout."""
    seeds = load_seeds("test") if seeds is None else list(seeds)
    out = {}
    for v in versions:
        out[v.name] = {}
        for sc in scenarios or SCENARIOS:
            out[v.name][sc] = measure(v, make_env(market, sc, v.continuous), seeds)
            log(f"{market:10s} {v.name:12s} {sc:13s} PnL {out[v.name][sc]['pnl_mean']:+.3f}  "
                f"Sharpe {out[v.name][sc]['sharpe_mean']:.2f}")
    return out


def replay_table(versions, session, seeds=None, log=print) -> dict:
    seeds = load_seeds("test") if seeds is None else list(seeds)
    out = {}
    for v in versions:
        out[v.name] = measure(v, make_replay_env(session, v.continuous), seeds)
        log(f"rejeu      {v.name:12s} PnL {out[v.name]['pnl_mean']:+.3f}  Sharpe {out[v.name]['sharpe_mean']:.2f}")
    return out


def save(results: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def market_summary() -> dict:
    cfg = load_market_config(MARKET_FILE)
    return {"provisoire": {k: getattr(StubMarketSim(), k) for k in ("sigma", "A", "k", "tick", "fee")},
            "calibre": {k: cfg[k] for k in ("sigma", "A", "k", "tick", "fee")}}
