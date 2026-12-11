"""P2-03 — tests de scripts/compare.py (lecture des registres et règle de passage)."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("compare", Path(__file__).parents[1] / "scripts" / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def row(sharpe, qmax, ci, marche="StubMarketSim"):
    m = {"sharpe_mean": sharpe, "q_abs_max_mean": qmax, "pnl_ci95": ci}
    return {"marche": marche, "m": m}


def test_regle_de_passage():
    a = row(5.0, 0.010, [0.50, 0.60])
    assert compare.regle(a, row(6.0, 0.012, [0.45, 0.55]))[0]          # tout est rempli
    assert not compare.regle(a, row(4.0, 0.008, [0.6, 0.7]))[0]        # Sharpe plus faible
    assert not compare.regle(a, row(6.0, 0.013, [0.6, 0.7]))[0]        # stock > 1,25 × 0,010
    assert not compare.regle(a, row(6.0, 0.010, [0.30, 0.49]))[0]      # IC entièrement en dessous


def test_refuse_deux_marches_differents():
    with pytest.raises(ValueError):
        compare.regle(row(5, .01, [0, 1]), row(6, .01, [0, 1], marche="MarketSim"))


def test_marche_des_anciens_fichiers():
    assert compare.marche({"name": "v1 Q-learning"}) == "StubMarketSim"
    assert compare.marche({"name": "v4 PPO, simulateur adverse"}) == "AdverseMarketSim"
    assert compare.marche({"market": {"simulateur": "MarketSim", "fee": 0.0002}}) == "MarketSim, frais 0.0002"
    assert compare.marche({"market": {"simulateur": "MarketSim", "randomize": {"sigma": [.5, 2]}}}) == \
        "MarketSim, marchés variés"


def test_resume_des_graines_tous_formats():
    assert compare.resume_graines({"moyenne_3_graines": {"sharpe_mean": 6}, "ecart_type_3_graines": {"sharpe_mean": 1}}) == \
        {"sharpe_mean": 6, "sharpe_std": 1}
    assert compare.resume_graines({"moyenne_3_graines": {"reference": {"sharpe_mean": 5}},
                                   "ecart_type_3_graines": {"reference": {"sharpe_mean": 1}}})["sharpe_mean"] == 5
    assert compare.resume_graines({"adverse_moyenne_3_graines": {"sharpe_mean": 2.8}})["sharpe_mean"] == 2.8
    assert compare.resume_graines({"autre": 1}) is None


def test_tableau_du_depot_v0_et_v1(monkeypatch):
    """Critère de P2-03 : le tableau v0 et v1 sort d'une seule commande."""
    monkeypatch.chdir(Path(__file__).parents[1])
    rows = compare.charger()
    ids = {r["id"] for r in rows}
    assert {"v1", "v0/avellaneda_stoikov", "v0/naif_1", "v0/naif_2"} <= ids
    assert not any("seed" in i for i in ids)
    texte = compare.tableau(rows)
    assert "### StubMarketSim" in texte and "### MarketSim" in texte
    ok, _ = compare.regle(*(next(r for r in rows if r["id"] == i) for i in ("v0/naif_2", "v1")))
    assert ok
