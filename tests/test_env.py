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


def test_limite_inventaire_termine_episode():
    env = MarketMakingEnv()
    env.reset(seed=0)
    env.sim.q = env.q_max  # au bord de la limite
    # on cote seulement à l'achat très près : finit par acheter et dépasser
    for _ in range(1000):
        env.sim.q = env.q_max
        _, _, term, _, info = env.step(0)
        if info["breached"]:
            assert term
            return
    raise AssertionError("limite jamais franchie")


def test_fin_de_seance():
    env = MarketMakingEnv(T=50)
    env.reset(seed=1)
    for t in range(50):
        _, _, term, trunc, _ = env.step(9)
    assert term and not trunc
    obs, _ = env.reset(seed=1)
    assert obs[1] == 1.0  # temps restant plein après reset
