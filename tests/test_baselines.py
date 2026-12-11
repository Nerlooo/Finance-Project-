"""P2-01 — tests des références v0 (agents/baselines.py)."""
import math

import numpy as np
import pytest

from finance_project.agents.baselines import AvellanedaStoikov, naive, tune_gamma
from finance_project.env.mm_env import ACTIONS, MarketMakingEnv
from finance_project.eval.evaluate import evaluate
from finance_project.sim.stub import StubMarketSim


def obs(q_orders=0.0, time_left=1.0, env=None):
    env = env or MarketMakingEnv(sim=StubMarketSim())
    return np.array([q_orders * env.sim.size / env.q_max, time_left, 0, 0, 0], dtype=np.float32)


def test_naifs():
    assert ACTIONS[naive(1)(obs())] == (1, 1) and ACTIONS[naive(2)(obs())] == (2, 2)


def test_formule_a_la_main():
    env = MarketMakingEnv(sim=StubMarketSim())        # σ = 1, k = 1, tick = 0,5, T = 1000, dt = 1
    as_ = AvellanedaStoikov(env, gamma=0.001)
    db, da = as_.quotes(obs(q_orders=4, time_left=0.5, env=env))
    risk = 0.001 * 1.0 * 500                           # γσ²τ
    half = 0.5 * (risk + 2 / 0.001 * math.log(1 + 0.001))
    assert db == pytest.approx(4 * risk + half) and da == pytest.approx(-4 * risk + half)


def test_stock_nul_cotation_symetrique():
    env = MarketMakingEnv(sim=StubMarketSim())
    for g in (1e-5, 1e-3, 1e-1):
        b, a = AvellanedaStoikov(env, g).levels(obs(0, 0.7, env))
        assert b == a


@pytest.mark.parametrize("gamma", [1e-4, 1e-3, 1e-2])
def test_long_pousse_a_vendre_court_pousse_a_acheter(gamma):
    """Erreur classique : signes inversés -> A-S achète quand il est déjà long."""
    env = MarketMakingEnv(sim=StubMarketSim())
    as_ = AvellanedaStoikov(env, gamma)
    for t in (0.2, 0.6, 1.0):
        bl, al = as_.levels(obs(+10, t, env))
        bs, as_s = as_.levels(obs(-10, t, env))
        assert bl >= al and bs <= as_s
    assert as_.levels(obs(+20, 1.0, env)) == (3, 1) and as_.levels(obs(-20, 1.0, env)) == (1, 3)


def test_gamma_tres_petit_ecart_deux_sur_k():
    """γ -> 0 : demi-écart -> 1/k ; sur le provisoire 1/k = 1 USDT = 2 pas de grille -> (2, 2)."""
    env = MarketMakingEnv(sim=StubMarketSim())
    db, da = AvellanedaStoikov(env, 1e-9).quotes(obs(5, 1.0, env))
    assert db == pytest.approx(1.0, abs=1e-5) and da == pytest.approx(1.0, abs=1e-5)
    assert AvellanedaStoikov(env, 1e-9).levels(obs(5, 1.0, env)) == (2, 2)


def test_lit_les_parametres_du_simulateur_a_chaque_pas():
    env = MarketMakingEnv(sim=StubMarketSim())
    as_ = AvellanedaStoikov(env, 1e-3)
    before = as_.quotes(obs(3, 0.5, env))
    env.sim.sigma = 2.0
    assert as_.quotes(obs(3, 0.5, env)) != before


def test_reglage_gamma_prend_la_meilleure_recompense():
    fake = lambda pol, env, seeds: {"reward_mean": -abs(math.log10(pol.gamma) + 3)}
    best, res = tune_gamma(lambda: MarketMakingEnv(sim=StubMarketSim()), [1e-5, 1e-3, 1e-1], [1000], fake)
    assert best == 1e-3 and set(res) == {1e-5, 1e-3, 1e-1}


def test_evaluate_accepte_avellaneda_stoikov():
    env = MarketMakingEnv(sim=StubMarketSim(), T=100)
    m = evaluate(AvellanedaStoikov(env, 1e-3), env, [1000, 1001])
    assert m["n_episodes"] == 2 and m["trades_mean"] > 0 and m["market"]["simulateur"] == "StubMarketSim"
