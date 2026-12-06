"""P3-01 — Bot v2 : DQN (Stable-Baselines3) sur l'état continu complet.

Ce qui change par rapport à v1 : on ne discrétise plus l'état. Le réseau reçoit les 5 variables
continues de MarketMakingEnv (stock, temps restant, volatilité, déséquilibre, tendance courte)
et choisit parmi les mêmes 10 actions.

Mise à l'échelle de la récompense : une récompense par pas vaut ~5e-4 USDT, trop petite pour
l'apprentissage du réseau. On la multiplie par `reward_scale` pendant l'entraînement uniquement ;
l'évaluation (evaluate) utilise toujours l'environnement en USDT, non modifié.
"""
from __future__ import annotations

import io
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate


@dataclass
class DQNConfig:
    total_timesteps: int = 300_000
    learning_rate: float = 3e-4      # taux initial
    learning_rate_end: float | None = None  # si donné : décroissance linéaire jusqu'à cette valeur
    buffer_size: int = 100_000
    learning_starts: int = 10_000
    batch_size: int = 128
    gamma: float = 0.9               # même horizon que v1 (γ = 0,99 instable, voir models/v1/notes.md)
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 2_000
    exploration_fraction: float = 0.3
    exploration_final_eps: float = 0.02
    net_arch: list = field(default_factory=lambda: [64, 64])
    reward_scale: float = 1_000.0
    val_every: int = 25_000          # pas entre deux validations gloutonnes
    val_seeds: list = field(default_factory=lambda: list(range(1000, 1030)))


class TrainingEnv(gym.Wrapper):
    """Env d'entraînement : récompense x reward_scale, graines d'épisodes 100000·(run+1) + i
    (disjointes du test et de la validation, comme pour v1)."""

    def __init__(self, env, run_seed: int, reward_scale: float):
        super().__init__(env)
        self.run_seed, self.scale, self.i = run_seed, reward_scale, 0

    def reset(self, *, seed=None, options=None):
        s = 100_000 * (self.run_seed + 1) + self.i
        self.i += 1
        return self.env.reset(seed=s, options=options)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r * self.scale, term, trunc, info


class ValidationCallback(BaseCallback):
    """Tous les val_every pas : récompense moyenne (USDT) de la politique gloutonne sur les graines de validation.
    Écrit dans TensorBoard (validation/reward), garde l'historique pour la courbe d'apprentissage et,
    si best_path est donné, sauvegarde le meilleur modèle selon la validation (jamais selon le test).
    Raison : le DQN atteint son meilleur niveau puis se dégrade (bruit de la récompense)."""

    def __init__(self, cfg, best_path: Path | str | None = None, val_env_kwargs: dict | None = None,
                 select_on: str = "reward_mean"):
        super().__init__()
        self.cfg, self.best_path = cfg, best_path
        self.val_env_kwargs = val_env_kwargs or {}   # ex. marchés variés pour v3
        self.select_on = select_on
        self.steps, self.rewards, self.pnl = [], [], []
        self.best_reward, self.best_step = -np.inf, None

    def _on_step(self) -> bool:
        if self.num_timesteps % self.cfg.val_every == 0:
            self.validate(self.num_timesteps)
        return True

    def validate(self, step: int) -> None:
        """Évalue la politique gloutonne actuelle et garde le meilleur point."""
        m = evaluate(self.model, MarketMakingEnv(**self.val_env_kwargs), self.cfg.val_seeds)
        self.steps.append(step)
        self.rewards.append(m["reward_mean"])
        self.pnl.append(m["pnl_mean"])
        self.logger.record("validation/reward", m["reward_mean"])
        self.logger.record("validation/pnl", m["pnl_mean"])
        self.logger.record("validation/q_abs_mean", m["q_abs_mean"])
        self.logger.record("validation/sharpe", m["sharpe_mean"])
        if m[self.select_on] > self.best_reward:
            self.best_reward, self.best_step = m[self.select_on], step
            if self.best_path is not None:
                self.model.save(self.best_path)


def lr_schedule(cfg: DQNConfig):
    if cfg.learning_rate_end is None:
        return cfg.learning_rate
    a, b = cfg.learning_rate, cfg.learning_rate_end
    return lambda progress_remaining: b + (a - b) * progress_remaining  # 1 au début, 0 à la fin


def make_model(cfg: DQNConfig, run_seed: int, tb_log: str | None = None) -> DQN:
    env = Monitor(TrainingEnv(MarketMakingEnv(), run_seed, cfg.reward_scale))
    return DQN(
        "MlpPolicy", env, seed=run_seed, verbose=0, tensorboard_log=tb_log, device="cpu",
        learning_rate=lr_schedule(cfg), buffer_size=cfg.buffer_size,
        learning_starts=cfg.learning_starts, batch_size=cfg.batch_size, gamma=cfg.gamma,
        train_freq=cfg.train_freq, gradient_steps=cfg.gradient_steps,
        target_update_interval=cfg.target_update_interval,
        exploration_fraction=cfg.exploration_fraction,
        exploration_final_eps=cfg.exploration_final_eps,
        policy_kwargs=dict(net_arch=list(cfg.net_arch)),
    )


def train(cfg: DQNConfig, run_seed: int, tb_log: str | None = None, run_name: str = "v2",
          best_path: Path | str | None = None):
    """Entraîne un DQN. Renvoie (modèle final, historique de validation).
    Avec best_path : le meilleur modèle selon la validation y est sauvegardé."""
    model = make_model(cfg, run_seed, tb_log)
    cb = ValidationCallback(cfg, best_path)
    model.learn(total_timesteps=cfg.total_timesteps, callback=cb, tb_log_name=f"{run_name}_seed{run_seed}")
    return model, {"steps": cb.steps, "val_reward": cb.rewards, "val_pnl": cb.pnl,
                   "best_step": cb.best_step, "best_val_reward": cb.best_reward}


@contextmanager
def _torch_load_from_memory():
    """Stable-Baselines3 passe à torch.load les poids en flux, lus directement dans le zip.
    Sur macOS, torch 2.15 échoue sur ce flux (« PytorchStreamReader failed reading file
    .data/serialization_id »). On lit d'abord le contenu en mémoire (BytesIO), ce qui marche partout."""
    original = torch.load

    def load_from_memory(f, *args, **kwargs):
        if hasattr(f, "read") and not isinstance(f, io.BytesIO):
            f = io.BytesIO(f.read())
        return original(f, *args, **kwargs)

    torch.load = load_from_memory
    try:
        yield
    finally:
        torch.load = original


def load(path: Path | str) -> DQN:
    """Charge un modèle DQN sauvegardé (fonctionne sur macOS, Linux et Windows)."""
    with _torch_load_from_memory():
        return DQN.load(path, device="cpu")


def save_config(cfg: DQNConfig, path: Path, extra: dict | None = None) -> None:
    u = MarketMakingEnv()
    data = {"agent": "DQN (Stable-Baselines3)", "dqn": asdict(cfg),
            "env": {"T": u.T, "q_max": u.q_max, "phi": u.phi},
            "marche": {k: getattr(u.sim, k) for k in ("sigma", "A", "k", "tick", "dt", "fee", "size")}}
    if extra:
        data.update(extra)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def policy_grid(model, n_q: int = 21, n_t: int = 11) -> np.ndarray:
    """Action gloutonne sur une grille (stock, temps restant), autres variables à 0.
    Lignes = stock de -1 à 1, colonnes = temps restant de 0 à 1."""
    qs, ts = np.linspace(-1, 1, n_q), np.linspace(0, 1, n_t)
    obs = np.array([[q, t, 0, 0, 0] for q in qs for t in ts], dtype=np.float32)
    act, _ = model.predict(obs, deterministic=True)
    return np.asarray(act).reshape(n_q, n_t)
