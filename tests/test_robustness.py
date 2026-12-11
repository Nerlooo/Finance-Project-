"""P3-03 : scénarios de stress et rejeu réel."""
import math
from pathlib import Path

import numpy as np
import pytest

from finance_project.agents.baselines import AvellanedaStoikov
from finance_project.eval import robustness as R
from finance_project.sim.market import MarketSim

SESSION = Path("sessions/20261206-162923_v3")


def _mids(env, seed=10000, action=4):
    env.reset(seed=seed)
    out = [env.sim.mid]
    done = False
    while not done:
        _, _, te, tr, _ = env.step(action)
        out.append(env.sim.mid)
        done = te or tr
    return np.array(out)


def test_choc_de_un_pourcent_au_milieu():
    ref = _mids(R.make_env("provisoire", "reference"))
    choc = _mids(R.make_env("provisoire", "choc_-1pct"))
    T = len(ref) - 1
    assert np.allclose(ref[: T // 2], choc[: T // 2])                   # identique avant le choc
    assert math.isclose(choc[T // 2], ref[T // 2] * 0.99, rel_tol=1e-12)  # chute de 1 % au pas T/2
    assert np.allclose(np.diff(choc[T // 2:]), np.diff(ref[T // 2:]))    # mêmes mouvements ensuite


def test_choc_rearme_a_chaque_episode():
    env = R.make_env("provisoire", "choc_-1pct")
    a, b = _mids(env, 10001), _mids(env, 10001)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("market", ["provisoire", "calibre"])
def test_stress_modifie_le_marche_pas_la_normalisation(market):
    ref = R.make_env(market, "reference")
    vol = R.make_env(market, "vol_x2")
    assert vol.sim.sigma == pytest.approx(2 * ref.sim.sigma)
    assert vol.sigma_ref == pytest.approx(ref.sim.sigma)      # l'agent voit la volatilité monter
    assert R.make_env(market, "liquidite_/2").sim.A == pytest.approx(ref.sim.A / 2)
    assert R.make_env(market, "frais_2bp").sim.fee == R.FEE_STRESS
    assert ref.phi == R.make_env(market, "vol_x2").phi       # même φ : récompenses comparables


def test_avellaneda_stoikov_garde_ses_parametres():
    env = R.make_env("provisoire", "vol_x2")
    env.reset(seed=1)
    obs = env._obs()
    figee = AvellanedaStoikov(env, 0.001, sigma=1.0, k=1.0).quotes(obs)
    lue = AvellanedaStoikov(env, 0.001).quotes(obs)
    nominal = AvellanedaStoikov(R.make_env("provisoire", "reference"), 0.001).quotes(obs)
    assert figee == pytest.approx(nominal) and lue != pytest.approx(figee)


def test_scenario_inconnu():
    with pytest.raises(ValueError):
        R.make_env("provisoire", "krach")


def test_reference_redonne_le_registre():
    seeds = range(10000, 10010)
    v = R.Version("v0_naif2", "naïf", "provisoire")
    m = R.measure(v, R.make_env("provisoire", "reference"), seeds)
    from finance_project.eval.evaluate import evaluate
    from finance_project.env.mm_env import MarketMakingEnv
    from finance_project.sim.stub import StubMarketSim
    ref = evaluate(lambda o: 4, MarketMakingEnv(sim=StubMarketSim()), seeds)
    assert m["pnl_mean"] == ref["pnl_mean"] and m["sharpe_mean"] == ref["sharpe_mean"]


@pytest.mark.skipif(not SESSION.exists(), reason="session réelle absente")
def test_rejeu_horizon():
    env = R.make_replay_env(SESSION)
    for seed in range(10000, 10020):              # aucun épisode n'épuise la série
        assert len(_mids(env, seed)) == R.T_REPLAY + 1
    with pytest.raises(ValueError):
        MarketSim.replay(SESSION, horizon=10_000)
