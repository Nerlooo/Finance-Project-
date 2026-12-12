"""P1-01 — tests de la calibration (sim/calibration.py) et cohérence de configs/market.yaml."""
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from finance_project.sim.calibration import (
    MarketData, _to_ms, calibrate, estimate_sigma, fill_curve, fit_intensity, grid_tick, intensity, load_session,
)
from finance_project.sim.market import MARKET_FILE

SESSION = "sessions/20261206-162923_v3"


def test_ajustement_retrouve_A_et_k():
    deltas = np.arange(0, 20, 0.5)
    p = 1 - np.exp(-0.8 * np.exp(-0.25 * deltas))
    A, k = fit_intensity(deltas, p, 1.0, 15.0)
    assert A == pytest.approx(0.8, rel=1e-9) and k == pytest.approx(0.25, rel=1e-9)
    assert intensity(np.array([1 - math.exp(-2.0)]))[0] == pytest.approx(2.0)


def test_pas_de_grille_un_demi_sur_k():
    assert grid_tick(0.14) == 3.5 and grid_tick(1.0) == 0.5 and grid_tick(100.0) == 0.5


def test_sigma_d_un_brownien():
    rng = np.random.default_rng(0)
    mid = 50_000 + np.cumsum(rng.normal(0, 7.0, 50_000))
    assert estimate_sigma(mid) == pytest.approx(7.0, rel=0.02)


def test_microsecondes_ramenees_en_millisecondes():
    assert (_to_ms(np.array([1_765_000_000_000_000])) == 1_765_000_000_000).all()
    assert (_to_ms(np.array([1_765_000_000_000])) == 1_765_000_000_000).all()


def test_courbe_d_execution_sur_un_exemple_a_la_main():
    """3 secondes, mid 100. Seconde 0 : vente à 98 -> bid exécuté jusqu'à δ = 2.
    Seconde 1 : achat à 103 -> ask exécuté jusqu'à δ = 3. Seconde 2 : rien."""
    ts = np.array([0, 1000, 2000, 3000])
    trades = pd.DataFrame({"ts_ms": [500, 1500], "price": [98.0, 103.0], "qty": [1, 1], "buyer_maker": [1, 0]})
    md = MarketData(ts, np.full(4, 100.0), np.full(4, 0.01), np.zeros(4), trades, "exemple")
    p_bid, p_ask = fill_curve(md, np.array([0.0, 2.0, 2.5, 3.0, 3.5]))
    assert p_bid.tolist() == pytest.approx([1 / 3, 1 / 3, 0, 0, 0])
    assert p_ask.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1 / 3, 0])


def test_session_reelle_lisible():
    md = load_session(SESSION)
    assert len(md.mid) == 660 and len(md.trades) == 25744
    assert np.all(np.diff(md.ts_ms) > 0) and np.all(np.abs(md.imbalance) <= 1)


def test_market_yaml_egal_a_la_calibration():
    """configs/market.yaml doit être exactement ce que la calibration recalcule sur sa source."""
    cfg = yaml.safe_load(MARKET_FILE.read_text(encoding="utf-8"))
    assert SESSION.split("/")[-1] in cfg["source"]
    cal = calibrate(load_session(SESSION))
    for key, nd in (("sigma", 4), ("A", 4), ("k", 5)):
        assert cfg[key] == round(cal[key], nd), key
    assert cfg["tick"] == cal["tick"] and cfg["s0"] == round(cal["s0"], 2)
    assert cfg["fee"] == 0.0 and cfg["fee_stress"] == 0.0002          # D6
    assert cfg["tick"] == grid_tick(cfg["k"])                          # D7
    p_data, p_model = cal["diagnostics"]["fill_prob_levels_data"], cal["diagnostics"]["fill_prob_levels_model"]
    assert np.allclose(p_data, p_model, atol=0.02)                     # le modèle colle aux niveaux cotés


def test_bougies_une_seconde(tmp_path):
    """load_binance_klines : clôture = mid, plus bas = transaction vendeuse, plus haut = acheteuse."""
    import io
    import zipfile
    from finance_project.sim.calibration import fill_curve, load_binance_klines
    t0 = 1796774400000000                                   # microsecondes, comme les fichiers récents
    rows = []
    for i, (lo, hi, cl) in enumerate([(99.0, 101.0, 100.0), (96.0, 100.5, 100.0), (99.5, 104.0, 100.0)]):
        o = t0 + i * 1_000_000
        rows.append(f"{o},{cl},{hi},{lo},{cl},1,{o + 999_999},100,3,0.5,50,0")
    z = tmp_path / "BTCUSDT-1s-test.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("BTCUSDT-1s-test.csv", "\n".join(rows) + "\n")
    md = load_binance_klines(z)
    assert list(md.mid) == [100.0, 100.0, 100.0] and md.ts_ms[0] == t0 // 1000 + 1000
    pb, pa = fill_curve(md, np.array([3.5]))
    # seconde 2 : plus bas 96 ≤ 100 − 3,5 (achat exécuté) ; seconde 3 : plus haut 104 ≥ 103,5 (vente exécutée)
    assert pb[0] == pytest.approx(0.5) and pa[0] == pytest.approx(0.5)
