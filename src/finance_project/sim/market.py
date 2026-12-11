"""P1-02 — Simulateur de marché calibré (MarketSim).

Remplace le simulateur provisoire sim/stub.py, avec le même contrat (docs/etat_du_projet.md, section 4) :

    sim.reset(rng)                         tous les tirages viennent de ce générateur (graines reproductibles)
    sim.step(bid_level, ask_level) -> {"bid_fill": bool, "ask_fill": bool, "fees": float}
                                           niveaux 1..3 (réels pour v3b) ou None = pas de cotation ;
                                           décalage δ = niveau × tick
    sim.mid, sim.cash, sim.q, sim.value    USDT, USDT, BTC, cash + q·mid
    sim.imbalance, sim.spread              [-1, 1], USDT
    sim.tick, sim.sigma, sim.dt, sim.size, sim.A, sim.k, sim.fee

Deux façons de faire bouger le mid :

    brownien (défaut)   s_{t+1} = s_t + σ·√dt·Z, paramètres de configs/market.yaml (P1-01) ;
    rejeu               le mid suit une série réelle seconde par seconde (session enregistrée ou
                        journée Binance) : MarketSim.replay(...). Le déséquilibre et l'écart du marché
                        viennent alors des données et deviennent informatifs.

Exécutions (modèle d'Avellaneda-Stoikov) : une cotation à δ du mid est exécutée pendant le pas avec la
probabilité 1 − exp(−A·exp(−k·δ)·dt), tirée indépendamment pour le bid et pour l'ask.

Ordre dans un pas : exécutions au mid courant, frais retirés du cash, PUIS le mid bouge
(le stock porté subit le risque de prix).

En mode brownien le déséquilibre est un bruit sans pouvoir prédictif (tanh d'une normale), comme dans
stub.py : l'état garde la même distribution que celle sur laquelle v1 à v4 ont été entraînés.

Vitesse : les aléas sont tirés par blocs au lieu d'un appel au générateur par pas.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
MARKET_FILE = REPO / "configs" / "market.yaml"
CONTRACT_KEYS = ("s0", "sigma", "A", "k", "tick", "dt", "fee", "size")
_BLOCK = 4096   # aléas tirés par blocs de 4 096 pas


def load_market_config(path: Path | str = MARKET_FILE) -> dict:
    """Paramètres du contrat lus dans configs/market.yaml (les autres clés sont ignorées)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in CONTRACT_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"configs/market.yaml : clés manquantes {missing}")
    return {k: float(cfg[k]) for k in CONTRACT_KEYS}


def load_phi(path: Path | str = MARKET_FILE) -> float | None:
    """φ recommandé pour le marché calibré (clé phi de configs/market.yaml), ou None."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return float(cfg["phi"]) if cfg.get("phi") is not None else None


class MarketSim:
    def __init__(self, s0: float, sigma: float, A: float, k: float, tick: float,
                 dt: float = 1.0, fee: float = 0.0, size: float = 0.001,
                 mid_path=None, imbalance_path=None, spread_path=None, random_start: bool = True,
                 horizon: int | None = None):
        self.s0, self.sigma, self.A, self.k = float(s0), float(sigma), float(A), float(k)
        self.tick, self.dt, self.fee, self.size = float(tick), float(dt), float(fee), float(size)
        if mid_path is not None:
            mid_path = np.asarray(mid_path, dtype=np.float64)
            if mid_path.ndim != 1 or len(mid_path) < 2:
                raise ValueError("mid_path doit être une série d'au moins 2 prix")
            n = len(mid_path)
            for name, arr in (("imbalance_path", imbalance_path), ("spread_path", spread_path)):
                if arr is not None and len(arr) != n:
                    raise ValueError(f"{name} doit avoir la même longueur que mid_path ({n})")
        self.mid_path = mid_path
        self.imbalance_path = None if imbalance_path is None else np.nan_to_num(np.asarray(imbalance_path, float))
        self.spread_path = None if spread_path is None else np.asarray(spread_path, float)
        self.random_start = random_start
        self.horizon = horizon         # rejeu : pas par épisode ; le départ tiré laisse alors `horizon` pas
        if mid_path is not None and horizon is not None and horizon > len(mid_path) - 1:
            raise ValueError(f"série trop courte : {len(mid_path)} prix pour un épisode de {horizon} pas")
        self.phi_ref = None            # φ recommandé, renseigné par from_config / replay
        self.reset(np.random.default_rng())

    # ------------------------------------------------------------------ constructeurs
    @classmethod
    def from_config(cls, path: Path | str = MARKET_FILE, **overrides) -> "MarketSim":
        """Simulateur brownien calibré (configs/market.yaml), paramètres modifiables (tests de stress).
        Le φ recommandé pour ce marché (clé phi du fichier) est rangé dans sim.phi_ref."""
        sim = cls(**{**load_market_config(path), **overrides})
        sim.phi_ref = load_phi(path)
        return sim

    @classmethod
    def replay(cls, data, path: Path | str = MARKET_FILE, random_start: bool = True, **overrides) -> "MarketSim":
        """Rejeu d'une série réelle. `data` : dossier de session (paper_live.py) ou MarketData
        (calibration.load_binance_day). σ vaut celui de la série (pour normaliser l'état),
        A, k, tick, frais et taille viennent de configs/market.yaml.

        L'épisode commence à une seconde tirée au hasard ; la série doit couvrir les T pas de l'épisode.
        """
        from finance_project.sim.calibration import MarketData, estimate_sigma, load_session

        md = data if isinstance(data, MarketData) else load_session(data)
        p = load_market_config(path)
        p.update(s0=float(md.mid[0]), sigma=estimate_sigma(md.mid, p["dt"]))
        p.update(overrides)
        imb = md.imbalance if np.isfinite(md.imbalance).any() else None
        spr = md.spread if np.isfinite(md.spread).any() else None
        sim = cls(**p, mid_path=md.mid, imbalance_path=imb, spread_path=spr, random_start=random_start)
        sim.phi_ref = load_phi(path)
        return sim

    # ------------------------------------------------------------------ contrat
    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.cash, self.q = 0.0, 0.0
        self._fill_cache = {}          # niveau -> probabilité, recalculée à chaque reset (σ, k peuvent changer)
        self._i = _BLOCK               # force le tirage d'un premier bloc
        if self.mid_path is None:
            self.mid = self.s0
            self.imbalance, self.spread = 0.0, self.tick
        else:
            # dernier départ qui laisse au moins un pas (ou `horizon` pas si on l'a donné)
            last = len(self.mid_path) - 1 - (self.horizon or 1)
            self._pos = int(rng.integers(0, last + 1)) if self.random_start else 0
            self._sync_path()

    def fill_prob(self, delta: float) -> float:
        """Probabilité qu'une cotation à delta USDT du mid soit exécutée pendant un pas."""
        return 1.0 - math.exp(-self.A * math.exp(-self.k * delta) * self.dt)

    def step(self, bid_level, ask_level) -> dict:
        if self._i >= _BLOCK:
            self._draw_block()
        i = self._i
        self._i += 1
        u_bid, u_ask = self._u[i, 0], self._u[i, 1]
        bid_fill = bid_level is not None and u_bid < self._prob(bid_level)
        ask_fill = ask_level is not None and u_ask < self._prob(ask_level)
        fees = 0.0
        if bid_fill:                                   # on achète à mid − δ
            px = self.mid - bid_level * self.tick
            self.cash -= px * self.size
            self.q += self.size
            fees += px * self.size * self.fee
        if ask_fill:                                   # on vend à mid + δ
            px = self.mid + ask_level * self.tick
            self.cash += px * self.size
            self.q -= self.size
            fees += px * self.size * self.fee
        self.cash -= fees
        self.q = round(self.q, 9)                      # évite 0,019999… au lieu de 0,02
        # le mid bouge APRÈS les exécutions
        if self.mid_path is None:
            self.imbalance = float(self._imb[i])
            self.mid += self.sigma * math.sqrt(self.dt) * self._z[i]
        else:
            self._pos += 1
            if self._pos >= len(self.mid_path):
                raise RuntimeError("Série réelle épuisée : l'épisode (T) est plus long que les données rejouées.")
            self._sync_path()
        return dict(bid_fill=bool(bid_fill), ask_fill=bool(ask_fill), fees=fees)

    @property
    def value(self) -> float:
        return self.cash + self.q * self.mid

    # ------------------------------------------------------------------ interne
    def _prob(self, level) -> float:
        p = self._fill_cache.get(level)
        if p is None:
            p = self._fill_cache[level] = self.fill_prob(level * self.tick)
        return p

    def _draw_block(self) -> None:
        self._u = self.rng.random((_BLOCK, 2))
        if self.mid_path is None:
            self._imb = np.tanh(self.rng.standard_normal(_BLOCK))
            self._z = self.rng.standard_normal(_BLOCK)
        self._i = 0

    def _sync_path(self) -> None:
        self.mid = float(self.mid_path[self._pos])
        self.imbalance = float(self.imbalance_path[self._pos]) if self.imbalance_path is not None else 0.0
        self.spread = float(self.spread_path[self._pos]) if self.spread_path is not None else self.tick
