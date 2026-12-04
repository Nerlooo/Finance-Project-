import numpy as np

from finance_project.agents.qlearning import (N_STATES, QConfig, QTablePolicy, bellman_update,
                                              discretize, epsilon, learning_rate, train)
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import load_seeds


def test_trente_cases_toutes_atteignables():
    seen = set()
    for q in (-1, -0.5, 0, 0.5, 1):
        for t in (0.1, 0.5, 0.9):
            for v in (-0.5, 0.5):
                seen.add(discretize(np.array([q, t, v, 0, 0], dtype=np.float32)))
    assert seen == set(range(N_STATES)) and N_STATES == 30


def test_bornes_du_stock():
    s = lambda q: discretize(np.array([q, 0.5, 0, 0, 0])) // 6  # classe de stock
    assert [s(x) for x in (-1, -0.4, 0, 0.4, 1)] == [0, 1, 2, 3, 4]


def test_mise_a_jour_de_bellman():
    q = np.zeros((3, 2))
    q[1] = [1.0, 2.0]
    td = bellman_update(q, s=0, a=1, r=0.5, s2=1, done=False, alpha=0.1, gamma=0.9)
    assert np.isclose(td, 0.5 + 0.9 * 2.0) and np.isclose(q[0, 1], 0.1 * (0.5 + 1.8))
    bellman_update(q, s=2, a=0, r=1.0, s2=1, done=True, alpha=1.0, gamma=0.9)
    assert q[2, 0] == 1.0  # pas de valeur future après la fin


def test_calendriers_exploration_et_apprentissage():
    cfg = QConfig(episodes=100, eps_decay_frac=0.5)
    assert epsilon(cfg, 0) == 1.0 and np.isclose(epsilon(cfg, 50), cfg.eps_end)
    assert np.isclose(epsilon(cfg, 99), cfg.eps_end)
    assert learning_rate(cfg, 0) == cfg.alpha and learning_rate(cfg, 99) > cfg.alpha_end


def test_entrainement_reproductible():
    cfg = QConfig(episodes=6, val_every=3, val_seeds=[1000])
    q1, _ = train(MarketMakingEnv(T=100), cfg, verbose=False)
    q2, _ = train(MarketMakingEnv(T=100), cfg, verbose=False)
    assert np.array_equal(q1, q2) and np.abs(q1).sum() > 0


def test_graines_entrainement_hors_test_et_validation():
    cfg = QConfig()
    train_seeds = {cfg.episode_seed(i) for i in range(cfg.episodes)}
    assert not train_seeds & set(load_seeds("test")) and not train_seeds & set(load_seeds("validation"))


def test_politique_sauvegardee(tmp_path):
    q = np.random.default_rng(0).normal(size=(N_STATES, 10))
    QTablePolicy(q).save(tmp_path / "q.npy")
    pol = QTablePolicy.load(tmp_path / "q.npy")
    obs = np.array([0.5, 0.5, 0.2, 0, 0], dtype=np.float32)
    assert pol(obs) == int(np.argmax(q[discretize(obs)]))
