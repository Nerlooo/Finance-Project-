"""P3-04 : environnement d'exécution optimale et références."""
import numpy as np
import pytest

from finance_project.env.exec_env import (ExecConfig, ExecutionEnv, FixedSchedule, ac_kappa, ac_trajectory,
                                          expected_cost, fractions_from_path, run, twap_fractions)

C = ExecConfig()
TWAP_X = C.X * (1 - np.arange(C.N + 1) / C.N)


def test_trajectoire_almgren_chriss():
    x = ac_trajectory(C)
    assert x[0] == pytest.approx(C.X) and x[-1] == pytest.approx(0, abs=1e-12)
    assert np.all(np.diff(x) < 0) and np.all(x[1:-1] < TWAP_X[1:-1])     # vend plus vite au début
    assert np.allclose(ac_trajectory(C, lam=0.0), TWAP_X)                 # sans aversion au risque : TWAP


def test_almgren_chriss_minimise_l_objectif():
    x = ac_trajectory(C)
    e0, v0 = expected_cost(C, x)
    rng = np.random.default_rng(0)
    for _ in range(100):
        y = x.copy()
        y[1:-1] += rng.normal(0, 0.05, C.N - 1)
        e, v = expected_cost(C, y)
        assert e + C.lam * v >= e0 + C.lam * v0


def test_vente_immediate_coute_eta_x2():
    e, v = expected_cost(C, np.r_[C.X, np.zeros(C.N)])
    assert e == pytest.approx(C.eta * C.X ** 2) and v == 0


@pytest.mark.parametrize("x", [TWAP_X, ac_trajectory(C)])
def test_recompense_egale_la_theorie(x):
    env = ExecutionEnv(C, action_mode="fraction")
    r = run(FixedSchedule(fractions_from_path(x), C.N), env, range(1000, 1010))
    e, v = expected_cost(C, x)
    assert r["objectif_sans_bruit_usdt"] == pytest.approx(e + C.lam * v)
    assert np.allclose(r["trajectoire_moyenne"], x, atol=1e-4)


def test_multiplicateur_zero_suit_le_twap_et_dernier_pas_vend_tout():
    env = ExecutionEnv(C)
    env.reset(seed=3)
    for _ in range(C.N - 1):
        env.step([0.0])
    assert env.x == pytest.approx(C.X / C.N)
    _, _, done, _, info = env.step([-1.0])          # même en demandant le minimum
    assert done and info["x"] == 0


def test_meme_marche_pour_toutes_les_strategies():
    a, b = ExecutionEnv(C), ExecutionEnv(C, action_mode="fraction")
    a.reset(seed=10000), b.reset(seed=10000)
    assert np.array_equal(a.eps, b.eps)


def test_twap_fractions():
    f = twap_fractions(C.N)
    assert f[0] == pytest.approx(1 / C.N) and f[-1] == 1.0
    assert ac_kappa(C) * C.N == pytest.approx(2.07, abs=0.01)
