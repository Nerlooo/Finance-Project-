"""P2-04 — tests de la visualisation d'un épisode (eval/plots.py)."""
import numpy as np
from PIL import Image

from finance_project.agents.baselines import AvellanedaStoikov, naive
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.plots import animate, plot_episode, run_trace
from finance_project.sim.stub import StubMarketSim


def test_trace_coherente():
    env = MarketMakingEnv(sim=StubMarketSim())
    tr = run_trace(naive(2), env, seed=10000, steps=120)
    assert len(tr["t"]) == 120 and tr["q_max"] == 20
    tick = env.sim.tick
    assert np.allclose(tr["mid"] - tr["bid"], 2 * tick) and np.allclose(tr["ask"] - tr["mid"], 2 * tick)
    # le stock suit exactement les exécutions
    assert np.array_equal(np.cumsum(tr["buy"].astype(int) - tr["sell"].astype(int)), np.round(tr["q"]).astype(int))


def test_ne_pas_coter_aucun_prix_affiche():
    tr = run_trace(lambda o: 9, MarketMakingEnv(sim=StubMarketSim()), seed=1, steps=20)
    assert np.isnan(tr["bid"]).all() and not tr["buy"].any() and (tr["pnl"] == 0).all()


def test_figure_et_animation(tmp_path):
    env = MarketMakingEnv(sim=StubMarketSim())
    traces = [("naïf", run_trace(naive(2), env, 3, 30)),
              ("A-S", run_trace(AvellanedaStoikov(env, 1e-3), env, 3, 30))]
    png = plot_episode(traces, tmp_path / "e.png", "test")
    gif = animate(traces, tmp_path / "e.gif", every=10, fps=5, dpi=40)
    assert png.stat().st_size > 0 and Image.open(gif).n_frames == 3
