import numpy as np
from stable_baselines3.common.env_checker import check_env

from finance_project.agents.ppo import RANDOMIZE, PPOConfig, load, train
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate

PETIT = dict(total_timesteps=1024, n_envs=2, n_steps=256, batch_size=128, n_epochs=1,
             val_every=512, val_seeds=[1000])


def test_marches_varies_reproductibles_et_dans_les_bornes():
    env = MarketMakingEnv(randomize=RANDOMIZE)
    tirages = []
    for s in range(30):
        _, info = env.reset(seed=s)
        tirages.append((info["sigma"], info["k"]))
        assert RANDOMIZE["sigma"][0] <= info["sigma"] <= RANDOMIZE["sigma"][1]
        assert RANDOMIZE["k"][0] <= info["k"] <= RANDOMIZE["k"][1]
    assert len(set(tirages)) == 30
    _, info = env.reset(seed=3)
    assert (info["sigma"], info["k"]) == tirages[3]


def test_volatilite_visible_dans_l_etat():
    """σ normalisé par une référence fixe : un marché agité doit donner vol_rel > 0."""
    calme = MarketMakingEnv(randomize={"sigma": (0.5, 0.5)})
    agite = MarketMakingEnv(randomize={"sigma": (2.0, 2.0)})
    for env, signe in ((calme, -1), (agite, 1)):
        env.reset(seed=0)
        for _ in range(60):
            obs, *_ = env.step(9)
        assert np.sign(obs[2]) == signe


def test_sans_randomisation_rien_ne_change():
    a, b = MarketMakingEnv(), MarketMakingEnv(randomize=None)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert np.array_equal(oa, ob) and a.sim.sigma == 1.0 and a.sigma_ref == 1.0


def test_actions_continues():
    env = MarketMakingEnv(continuous_actions=True)
    check_env(env, warn=True)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([-1.0, 1.0], dtype=np.float32))
    assert info["bid"] == 1.0 and info["ask"] == 3.0


def test_evaluate_accepte_les_actions_continues():
    m = evaluate(lambda obs: np.array([0.0, 0.0], dtype=np.float32),
                 MarketMakingEnv(continuous_actions=True, T=50), [10000, 10001])
    assert m["trades_mean"] > 0


def test_ppo_court_discret_et_continu(tmp_path):
    for cont in (False, True):
        model, hist = train(PPOConfig(continuous_actions=cont, **PETIT), run_seed=0,
                            best_path=tmp_path / f"m{cont}.zip")
        assert hist["steps"] == [512, 1024] and hist["best_step"] in (512, 1024)
        m = load(tmp_path / f"m{cont}.zip")
        out = evaluate(m, MarketMakingEnv(continuous_actions=cont, T=50), [10000])
        assert out["n_episodes"] == 1
