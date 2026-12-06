import numpy as np
from stable_baselines3.common.env_checker import check_env

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.sim.adverse import AdverseMarketSim
from finance_project.sim.stub import StubMarketSim


def run(sim, action, seeds=range(5), T=400):
    env = MarketMakingEnv(sim=sim, T=T)
    gains, imb, moves = [], [], []
    for s in seeds:
        env.reset(seed=s)
        for _ in range(T):
            m0, x0, t = env.sim.mid, env.sim.imbalance, env.sim.tick
            _, _, _, _, i = env.step(action)
            imb.append(x0)
            moves.append(env.sim.mid - m0)
            if i["bid_fill"]:
                gains.append(env.sim.mid - (m0 - i["bid"] * t))
            if i["ask_fill"]:
                gains.append((m0 + i["ask"] * t) - env.sim.mid)
    return (np.mean(gains) if gains else 0.0), np.corrcoef(imb, moves)[0, 1]


def test_contrat_et_check_env():
    check_env(MarketMakingEnv(sim=AdverseMarketSim()), warn=True)


def test_reproductible():
    a, b = MarketMakingEnv(sim=AdverseMarketSim()), MarketMakingEnv(sim=AdverseMarketSim())
    a.reset(seed=3)
    b.reset(seed=3)
    for _ in range(50):
        ra, rb = a.step(4), b.step(4)
        assert ra[1] == rb[1] and ra[4]["q"] == rb[4]["q"]


def test_le_flux_annonce_le_prix():
    _, c_adv = run(AdverseMarketSim(), 9)
    _, c_old = run(StubMarketSim(), 9)
    assert c_adv > 0.25 and abs(c_old) < 0.1


def test_selection_adverse():
    """Cotations serrées : chaque exécution rapporte bien moins que dans l'ancien simulateur."""
    g_adv, _ = run(AdverseMarketSim(), 0)
    g_old, _ = run(StubMarketSim(), 0)
    assert g_adv < 0.5 * g_old


def test_marches_varies_compatibles():
    env = MarketMakingEnv(sim=AdverseMarketSim(), randomize={"sigma": (0.5, 2.0), "k": (0.6, 1.6)})
    _, info = env.reset(seed=1)
    assert 0.5 <= info["sigma"] <= 2.0 and isinstance(env.sim, AdverseMarketSim)
