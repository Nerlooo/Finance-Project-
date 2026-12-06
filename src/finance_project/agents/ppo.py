"""P3-02 — Bot v3 : PPO, récompense ajustée (φ) et marchés variés.

Ce qui change par rapport à v2 :
    - algorithme PPO (Stable-Baselines3), mêmes 10 actions ;
    - randomisation du domaine : σ et k tirés à chaque épisode d'entraînement (log-uniforme),
      pour un bot robuste aux changements de volatilité et de liquidité ;
    - φ (aversion au stock) choisi parmi 3 valeurs sur les graines de validation.
Variante v3b : actions continues (niveaux bid/ask dans [1, 3]), même protocole.

Protocole repris de v2 : récompense × reward_scale à l'entraînement seulement, validation régulière,
meilleur point selon la validation conservé, chargement via load() (compatible macOS).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from finance_project.agents.dqn import TrainingEnv, ValidationCallback, _torch_load_from_memory
from finance_project.env.mm_env import MarketMakingEnv

# Plages des marchés variés : σ autour de la référence 1,0 (÷2 à ×2) ; k tel que le demi-écart
# optimal d'A-S (≈ 1/k) reste dans la grille de cotation (niveaux 1 à 3 × 0,5 USDT).
RANDOMIZE = {"sigma": (0.5, 2.0), "k": (0.6, 1.6)}


@dataclass
class PPOConfig:
    total_timesteps: int = 300_000
    phi: float = 5.0
    continuous_actions: bool = False   # True -> v3b
    adverse: bool = False              # True -> v4 : simulateur avec sélection adverse (sim/adverse.py)
    randomize: dict = field(default_factory=lambda: dict(RANDOMIZE))
    n_envs: int = 4
    learning_rate: float = 3e-4
    n_steps: int = 1024                # par environnement : 4 × 1024 = 4 096 pas par mise à jour
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.9                 # même horizon que v1 et v2
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01             # un peu d'entropie : évite de figer trop tôt la politique
    net_arch: list = field(default_factory=lambda: [64, 64])
    reward_scale: float = 1_000.0
    normalize_reward: bool = True      # VecNormalize sur la récompense (pas sur l'état) : seul réglage qui aide PPO
    val_every: int = 25_000
    val_seeds: list = field(default_factory=lambda: list(range(1000, 1030)))

    def env_kwargs(self, randomized: bool = True) -> dict:
        kw = {"phi": self.phi, "continuous_actions": self.continuous_actions}
        if self.adverse:
            from finance_project.sim.adverse import AdverseMarketSim
            kw["sim"] = AdverseMarketSim()       # nouvelle instance à chaque environnement
        if randomized and self.randomize:
            kw["randomize"] = dict(self.randomize)
        return kw


def make_model(cfg: PPOConfig, run_seed: int, tb_log: str | None = None) -> PPO:
    def factory(i):
        # chaque environnement parallèle a sa propre suite de graines d'entraînement
        return lambda: Monitor(TrainingEnv(MarketMakingEnv(**cfg.env_kwargs()), 10 * run_seed + i, cfg.reward_scale))

    venv = DummyVecEnv([factory(i) for i in range(cfg.n_envs)])
    if cfg.normalize_reward:
        # l'état est déjà dans [-1, 1] ; seule la récompense est remise à l'échelle (variance ≈ 1).
        # À l'inférence, rien à recharger : la politique ne voit que l'état.
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=cfg.gamma)
    return PPO(
        "MlpPolicy", venv, seed=run_seed, verbose=0, tensorboard_log=tb_log, device="cpu",
        learning_rate=cfg.learning_rate, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef, policy_kwargs=dict(net_arch=list(cfg.net_arch)),
    )


def train(cfg: PPOConfig, run_seed: int, tb_log: str | None = None, run_name: str = "v3",
          best_path: Path | str | None = None):
    """Entraîne PPO. La validation se fait sur les marchés variés (graines de validation),
    avec le φ de la configuration ; le meilleur point selon la validation est sauvegardé dans best_path."""
    model = make_model(cfg, run_seed, tb_log)
    cb = ValidationCallback(cfg, best_path, val_env_kwargs=cfg.env_kwargs())
    # la validation tombe sur un multiple de val_every : on compte en pas d'environnement
    model.learn(total_timesteps=cfg.total_timesteps, callback=_EveryNSteps(cb, cfg.val_every),
                tb_log_name=f"{run_name}_seed{run_seed}")
    return model, {"steps": cb.steps, "val_reward": cb.rewards, "val_pnl": cb.pnl,
                   "best_step": cb.best_step, "best_val_reward": cb.best_reward}


class _EveryNSteps(BaseCallback):
    """Avec n_envs environnements, num_timesteps avance de n_envs à chaque appel :
    on valide au passage de chaque multiple de n pas."""

    def __init__(self, inner: ValidationCallback, n: int):
        super().__init__()
        self.inner, self.n, self.next = inner, n, n

    def _init_callback(self) -> None:
        self.inner.init_callback(self.model)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.inner.validate(self.next)
            self.next += self.n
        return True


def load(path: Path | str) -> PPO:
    """Charge un modèle PPO sauvegardé (même correctif macOS que pour v2)."""
    with _torch_load_from_memory():
        return PPO.load(path, device="cpu")


def save_config(cfg: PPOConfig, path: Path, extra: dict | None = None) -> None:
    u = MarketMakingEnv(**{k: v for k, v in cfg.env_kwargs(randomized=False).items() if k == "sim"})
    data = {"agent": "PPO (Stable-Baselines3)" + (" , actions continues (v3b)" if cfg.continuous_actions else "")
            + (" , simulateur avec sélection adverse (v4)" if cfg.adverse else ""),
            "ppo": asdict(cfg), "env": {"T": u.T, "q_max": u.q_max, "phi": cfg.phi},
            "marche_reference": {k: getattr(u.sim, k) for k in ("sigma", "A", "k", "tick", "dt", "fee", "size")}}
    if extra:
        data.update(extra)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
