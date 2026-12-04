"""P2-02 — Bot v1 : Q-learning tabulaire.

État discrétisé (5 x 3 x 2 = 30 cases), à partir de l'observation de MarketMakingEnv :
    stock q/q_max      5 classes : très court, court, neutre, long, très long
                       bornes -0.6, -0.2, 0.2, 0.6 (soit ±0,004 et ±0,012 BTC)
    temps restant      3 classes : fin, milieu, début de séance (bornes 1/3, 2/3)
    volatilité         2 classes : calme (vol_rel <= 0) ou agitée (vol_rel > 0)

Mise à jour de Bellman (Q-learning, hors politique) :
    Q(s,a) <- Q(s,a) + α · [ r + γ · max_a' Q(s',a') · (1 - fin) - Q(s,a) ]

Taux d'apprentissage α décroissant linéairement de alpha à alpha_end : stabilise la table
en fin d'entraînement malgré des récompenses bruitées.
Exploration ε-greedy, ε décroît linéairement de eps_start à eps_end sur
eps_decay_frac de l'entraînement, puis reste à eps_end.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

Q_EDGES = np.array([-0.6, -0.2, 0.2, 0.6])
T_EDGES = np.array([1 / 3, 2 / 3])
N_Q, N_T, N_V = 5, 3, 2
N_STATES = N_Q * N_T * N_V
Q_LABELS = ["très court", "court", "neutre", "long", "très long"]
T_LABELS = ["fin", "milieu", "début"]
V_LABELS = ["calme", "agité"]


def discretize(obs) -> int:
    """Observation continue -> numéro de case dans [0, 30)."""
    iq = int(np.searchsorted(Q_EDGES, obs[0], side="right"))
    it = int(np.searchsorted(T_EDGES, obs[1], side="right"))
    iv = int(obs[2] > 0)
    return (iq * N_T + it) * N_V + iv


@dataclass
class QConfig:
    episodes: int = 1500
    alpha: float = 0.05            # taux d'apprentissage initial
    alpha_end: float = 0.005       # taux final (décroissance linéaire sur tout l'entraînement)
    gamma: float = 0.9             # horizon court (~10 pas) : moins de bruit de prix dans les cibles
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.7
    run_seed: int = 0              # graine d'entraînement (configs/seeds.yaml, train_runs)
    block: int = 50                # épisodes par point de la courbe d'apprentissage
    val_every: int = 100           # évaluation gloutonne tous les N épisodes
    val_seeds: list = field(default_factory=lambda: list(range(1000, 1020)))

    def episode_seed(self, i: int) -> int:
        """Graines des épisodes d'entraînement : 100000·(run+1) + i, disjointes du test (10000-10099)
        et de la validation (1000-1099)."""
        return 100_000 * (self.run_seed + 1) + i


class QTablePolicy:
    """Politique gloutonne lue dans la table Q : utilisable par evaluate()."""

    def __init__(self, q_table: np.ndarray):
        self.q = q_table

    def __call__(self, obs) -> int:
        return int(np.argmax(self.q[discretize(obs)]))

    def save(self, path: Path | str) -> None:
        np.save(path, self.q)

    @classmethod
    def load(cls, path: Path | str) -> "QTablePolicy":
        return cls(np.load(path))


def learning_rate(cfg: QConfig, i: int) -> float:
    return cfg.alpha_end + (cfg.alpha - cfg.alpha_end) * (1 - i / cfg.episodes)


def epsilon(cfg: QConfig, i: int) -> float:
    n = max(1, int(cfg.episodes * cfg.eps_decay_frac))
    return cfg.eps_end + (cfg.eps_start - cfg.eps_end) * max(0.0, 1 - i / n)


def bellman_update(q, s, a, r, s2, done, alpha, gamma) -> float:
    target = r + (0.0 if done else gamma * q[s2].max())
    td = target - q[s, a]
    q[s, a] += alpha * td
    return td


def greedy_reward(q, env, seeds) -> float:
    pol, tot = QTablePolicy(q), 0.0
    for sd in seeds:
        obs, _ = env.reset(seed=sd)
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(pol(obs))
            tot += r
            done = term or trunc
    return tot / len(seeds)


def train(env, cfg: QConfig, verbose: bool = True):
    """Entraîne la table Q. Renvoie (q_table, historique)."""
    rng = np.random.default_rng(cfg.run_seed)
    q = np.zeros((N_STATES, env.action_space.n))
    hist = {"episode_reward": [], "epsilon": [], "val_episode": [], "val_reward": [], "visits": None}
    visits = np.zeros(N_STATES, dtype=np.int64)
    for i in range(cfg.episodes):
        eps, alpha = epsilon(cfg, i), learning_rate(cfg, i)
        obs, _ = env.reset(seed=cfg.episode_seed(i))
        s, done, tot = discretize(obs), False, 0.0
        while not done:
            a = int(rng.integers(q.shape[1])) if rng.random() < eps else int(np.argmax(q[s]))
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            s2 = discretize(obs)
            bellman_update(q, s, a, r, s2, term, alpha, cfg.gamma)
            visits[s] += 1
            s, tot = s2, tot + r
        hist["episode_reward"].append(tot)
        hist["epsilon"].append(eps)
        if (i + 1) % cfg.val_every == 0 or i + 1 == cfg.episodes:
            v = greedy_reward(q, env, cfg.val_seeds)
            hist["val_episode"].append(i + 1)
            hist["val_reward"].append(v)
            if verbose:
                blk = np.mean(hist["episode_reward"][-cfg.block:])
                print(f"épisode {i+1:5d} | ε {eps:.2f} | récompense entraînement {blk:+.3f} | validation {v:+.3f}")
    hist["visits"] = visits
    return q, hist


def save_config(cfg: QConfig, env, path: Path) -> None:
    u = env.unwrapped
    data = {"agent": "Q-learning tabulaire", "qlearning": asdict(cfg),
            "etat": {"stock": Q_LABELS, "temps": T_LABELS, "volatilite": V_LABELS,
                     "bornes_stock": Q_EDGES.tolist(), "bornes_temps": T_EDGES.tolist()},
            "env": {"T": u.T, "q_max": u.q_max, "phi": u.phi},
            "marche": {k: getattr(u.sim, k) for k in ("sigma", "A", "k", "tick", "dt", "fee", "size")}}
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _action_label(a) -> str:
    from finance_project.env.mm_env import ACTIONS
    b, k = ACTIONS[a]
    return "rien" if b is None else f"({b},{k})"


ACTIONS_LABELS = [_action_label(a) for a in range(10)]
