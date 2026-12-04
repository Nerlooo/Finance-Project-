import json

import numpy as np

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import (RandomPolicy, bootstrap_ci, episode_metrics, evaluate,
                                           load_seeds)

SEEDS = list(range(10000, 10010))  # 10 graines pour des tests rapides


def test_critere_meme_graines_meme_metrics_json(tmp_path):
    evaluate(RandomPolicy(), MarketMakingEnv(), SEEDS, out_dir=tmp_path / "a", name="t")
    evaluate(RandomPolicy(), MarketMakingEnv(), SEEDS, out_dir=tmp_path / "b", name="t")
    a = (tmp_path / "a" / "metrics.json").read_bytes()
    b = (tmp_path / "b" / "metrics.json").read_bytes()
    assert a == b
    assert (tmp_path / "a" / "episodes.csv").read_bytes() == (tmp_path / "b" / "episodes.csv").read_bytes()
    assert (tmp_path / "a" / "pnl_distribution.png").exists()


def test_graines_differentes_resultats_differents():
    m1 = evaluate(RandomPolicy(), MarketMakingEnv(), SEEDS)
    m2 = evaluate(RandomPolicy(), MarketMakingEnv(), [s + 50 for s in SEEDS])
    assert m1["pnl_mean"] != m2["pnl_mean"]


def test_recalcul_a_la_main_sur_un_episode():
    """Ce que Quentin refait à la main : on rejoue la graine 10000 sans evaluate()."""
    env, pol = MarketMakingEnv(), RandomPolicy()
    obs, info = env.reset(seed=10000)
    pol.reset(10000)
    v0, values, fills, quotes, done = info["pnl"], [info["pnl"]], 0, 0, False
    while not done:
        obs, _, term, trunc, info = env.step(pol(obs))
        fills += info["bid_fill"] + info["ask_fill"]
        quotes += (info["bid"] is not None) + (info["ask"] is not None)
        values.append(info["pnl"])
        done = term or trunc
    pic, dd = values[0], 0.0
    for v in values:
        pic = max(pic, v)
        dd = max(dd, pic - v)

    m = evaluate(RandomPolicy(), MarketMakingEnv(), [10000])
    assert abs(m["pnl_mean"] - (values[-1] - v0)) < 1e-5
    assert abs(m["trades_mean"] - fills) < 1e-9
    assert abs(m["fill_rate"] - fills / quotes) < 1e-5
    assert abs(m["max_drawdown_mean"] - dd) < 1e-5


def test_metriques_sur_un_cas_connu():
    values = np.array([0.0, 2.0, 1.0, 3.0, -1.0])   # plus haut 3 puis -1 -> drawdown 4
    qs = np.array([0.0, 0.001, -0.002, 0.0, 0.001])
    e = episode_metrics(values, qs, reward=-1.5, n_trades=3, n_quotes=6, seed=1)
    assert e["pnl"] == -1.0 and e["max_drawdown"] == 4.0
    assert e["q_abs_max"] == 0.002 and e["fill_rate"] == 0.5 and e["steps"] == 4
    dv = np.diff(values)
    assert abs(e["sharpe"] - dv.mean() / dv.std(ddof=1) * 2) < 1e-12


def test_politique_qui_ne_cote_pas():
    m = evaluate(lambda obs: 9, MarketMakingEnv(), SEEDS[:3])
    assert m["pnl_mean"] == 0 and m["trades_mean"] == 0 and m["fill_rate"] == 0
    assert m["sharpe_mean"] == 0 and m["max_drawdown_mean"] == 0


def test_modele_sb3_accepte():
    class FauxModele:  # même interface que model.predict de Stable-Baselines3
        def predict(self, obs, deterministic=True):
            assert deterministic
            return np.array(4), None
    m = evaluate(FauxModele(), MarketMakingEnv(), SEEDS[:2])
    assert m["trades_mean"] > 0


def test_bootstrap_encadre_la_moyenne():
    x = np.random.default_rng(1).normal(5, 2, size=100)
    lo, hi = bootstrap_ci(x, seed=0)
    assert lo < x.mean() < hi and hi - lo < 1.5
    assert bootstrap_ci(x, seed=0) == (lo, hi)


def test_graines_test_et_entrainement_disjointes():
    test, val, train = load_seeds("test"), load_seeds("validation"), load_seeds("train_runs")
    assert len(test) == 100 and len(set(test)) == 100
    assert not set(test) & set(val) and not set(test) & set(train)
