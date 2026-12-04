import warnings

import numpy as np
from stable_baselines3.common.env_checker import check_env

from finance_project.env.mm_env import ACTIONS, MarketMakingEnv


def test_check_env_sans_avertissement():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # tout avertissement fait échouer le test
        check_env(MarketMakingEnv(), warn=True)


def test_espaces():
    env = MarketMakingEnv()
    assert env.action_space.n == 10 and ACTIONS[9] == (None, None)
    assert env.observation_space.shape == (5,)


def test_info_compte_les_transactions():
    env = MarketMakingEnv()
    env.reset(seed=3)
    n = 0
    for _ in range(200):
        *_, info = env.step(0)
        n += info["bid_fill"] + info["ask_fill"]
    assert info["n_trades"] == n > 0
    assert {"pnl", "q", "n_trades"} <= info.keys()


def test_meme_graine_meme_episode():
    def run(seed):
        env = MarketMakingEnv()
        env.reset(seed=seed)
        env.action_space.seed(seed)
        out, done = [], False
        while not done:
            _, r, term, trunc, info = env.step(env.action_space.sample())
            out.append((r, info["q"], info["mid"]))
            done = term or trunc
        return out

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_ne_pas_coter_ne_change_rien_au_stock():
    env = MarketMakingEnv(phi=0.0)
    env.reset(seed=0)
    for _ in range(100):
        _, r, *_ , info = env.step(9)
        assert info["q"] == 0 and r == 0.0


def test_limite_inventaire_jamais_depassee():
    env = MarketMakingEnv()
    env.reset(seed=0)
    env.sim.q = env.q_max  # au bord de la limite, on veut encore acheter
    n_blocked = 0
    for _ in range(300):
        q_before = env.sim.q
        _, _, term, _, info = env.step(0)  # cote bid et ask à 1 tick
        assert abs(info["q"]) <= env.q_max + 1e-12
        if q_before >= env.q_max - 1e-12:  # au plafond : pas d'achat possible
            assert info["bid_blocked"] and not info["bid_fill"]
            n_blocked += 1
    assert n_blocked > 0 and not term


def test_politique_aleatoire_episodes_complets():
    env = MarketMakingEnv()
    for seed in range(5):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        n, done, qmax = 0, False, 0.0
        while not done:
            _, _, term, trunc, info = env.step(env.action_space.sample())
            n += 1; qmax = max(qmax, abs(info["q"])); done = term or trunc
        assert n == env.T and qmax <= env.q_max + 1e-12


def test_fin_de_seance():
    env = MarketMakingEnv(T=50)
    env.reset(seed=1)
    for t in range(50):
        _, _, term, trunc, _ = env.step(9)
    assert term and not trunc
    obs, _ = env.reset(seed=1)
    assert obs[1] == 1.0  # temps restant plein après reset
