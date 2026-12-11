"""P1-02 — tests du simulateur calibré MarketSim (contrat de docs/etat_du_projet.md, section 4)."""
import math

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from finance_project.env.mm_env import ACTIONS, MarketMakingEnv
from finance_project.sim.market import CONTRACT_KEYS, MarketSim, load_market_config
from finance_project.sim.stub import StubMarketSim

SESSION = "sessions/20261206-162923_v3"


def sim(**kw):
    s = MarketSim.from_config(**kw)
    s.reset(np.random.default_rng(0))
    return s


def test_contrat_attributs_et_cles():
    s = sim()
    for name in ("mid", "cash", "q", "value", "imbalance", "spread", *CONTRACT_KEYS):
        assert hasattr(s, name), name
    out = s.step(1, 1)
    assert set(out) == {"bid_fill", "ask_fill", "fees"}
    assert isinstance(out["bid_fill"], bool) and isinstance(out["ask_fill"], bool)


def test_lit_configs_market_yaml():
    cfg = load_market_config()
    s = MarketSim.from_config()
    assert all(getattr(s, k) == cfg[k] for k in CONTRACT_KEYS)
    assert s.phi_ref is not None and s.phi_ref > 0
    assert MarketSim.from_config(sigma=2 * cfg["sigma"]).sigma == 2 * cfg["sigma"]   # stress


def test_probabilite_d_execution_decroit_avec_delta():
    s = sim()
    p = [s.fill_prob(lvl * s.tick) for lvl in (1, 2, 3)]
    assert 1 > p[0] > p[1] > p[2] > 0
    assert s.fill_prob(0.0) == pytest.approx(1 - math.exp(-s.A * s.dt))


def test_frequence_empirique_egale_au_modele():
    s = sim()
    n = 40_000
    fills = np.zeros((3, 2))
    for lvl in (1, 2, 3):
        s.reset(np.random.default_rng(lvl))
        for _ in range(n):
            out = s.step(lvl, lvl)
            fills[lvl - 1] += (out["bid_fill"], out["ask_fill"])
            s.cash, s.q = 0.0, 0.0
        p = s.fill_prob(lvl * s.tick)
        tol = 4 * math.sqrt(p * (1 - p) / n)
        assert abs(fills[lvl - 1, 0] / n - p) < tol and abs(fills[lvl - 1, 1] / n - p) < tol


def test_pas_de_cotation_pas_d_execution_et_pnl_nul():
    s = sim()
    for _ in range(2000):
        out = s.step(None, None)
        assert not out["bid_fill"] and not out["ask_fill"] and out["fees"] == 0.0
    assert s.q == 0.0 and s.cash == 0.0 and s.value == 0.0


def test_comptabilite_et_ordre_execution_puis_mouvement():
    s = sim(fee=0.0002)
    for _ in range(3000):
        mid, cash, q = s.mid, s.cash, s.q
        out = s.step(2, 3)
        buy = out["bid_fill"] * (mid - 2 * s.tick) * s.size
        sell = out["ask_fill"] * (mid + 3 * s.tick) * s.size
        assert out["fees"] == pytest.approx((buy + sell) * 0.0002)
        assert s.cash == pytest.approx(cash - buy + sell - out["fees"])
        assert s.q == pytest.approx(q + s.size * (out["bid_fill"] - out["ask_fill"]))
        assert s.value == pytest.approx(s.cash + s.q * s.mid)
        if out["bid_fill"] or out["ask_fill"]:
            assert s.mid != mid           # le prix a bougé après l'exécution, au prix d'avant
    assert round(s.q, 9) == s.q


def test_meme_generateur_memes_resultats():
    def run(seed):
        s = MarketSim.from_config()
        s.reset(np.random.default_rng(seed))
        return [(s.step(1, 2), s.mid, s.cash) for _ in range(5000)]

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_volatilite_du_mid_conforme():
    s = sim()
    mids = [s.mid]
    for _ in range(20_000):
        s.step(None, None)
        mids.append(s.mid)
    assert np.diff(mids).std() == pytest.approx(s.sigma * math.sqrt(s.dt), rel=0.03)


def test_k_modifie_au_reset_pris_en_compte():
    """MarketMakingEnv(randomize=...) change σ et k avant reset : la probabilité doit suivre."""
    s = sim()
    p_avant = s._prob(1)
    s.k *= 2                      # décroissance plus rapide avec δ : exécution moins probable
    s.reset(np.random.default_rng(0))
    assert s._prob(1) < p_avant
    assert s._prob(1) == pytest.approx(s.fill_prob(s.tick))


def test_environnement_avec_marketsim():
    env = MarketMakingEnv(sim=MarketSim.from_config())
    check_env(env, warn=True)
    assert env.phi == env.sim.phi_ref and env.sigma_ref == env.sim.sigma
    env.reset(seed=0)
    for _ in range(env.T):
        *_, term, _, info = env.step(ACTIONS.index((2, 2)))
    assert term and info["n_trades"] > 0 and abs(info["q"]) <= env.q_max + 1e-12


def test_simulateur_par_defaut_est_le_marche_calibre():
    env = MarketMakingEnv()
    assert isinstance(env.sim, MarketSim)
    assert isinstance(MarketMakingEnv(sim=StubMarketSim()).sim, StubMarketSim)
    assert MarketMakingEnv(sim=StubMarketSim()).phi == 5.0


# ----------------------------------------------------------------------------- rejeu
def test_rejeu_suit_la_serie_reelle():
    from finance_project.sim.calibration import load_session

    md = load_session(SESSION)
    s = MarketSim.replay(SESSION, random_start=False)
    s.reset(np.random.default_rng(0))
    assert s.mid == md.mid[0] and s.imbalance == pytest.approx(md.imbalance[0])
    for t in range(1, 100):
        s.step(1, 1)
        assert s.mid == md.mid[t] and s.spread == pytest.approx(md.spread[t])
    assert s.sigma == pytest.approx(np.diff(md.mid).std(ddof=1))


def test_rejeu_depart_aleatoire_reproductible_et_serie_epuisee():
    s = MarketSim.replay(SESSION)
    starts = set()
    for seed in range(20):
        s.reset(np.random.default_rng(seed))
        starts.add(s._pos)
    assert len(starts) > 1
    s.reset(np.random.default_rng(7)); a = s._pos
    s.reset(np.random.default_rng(7)); assert s._pos == a
    with pytest.raises(RuntimeError):
        for _ in range(len(s.mid_path) + 1):
            s.step(None, None)


def test_rejeu_dans_l_environnement():
    n = len(MarketSim.replay(SESSION).mid_path)
    env = MarketMakingEnv(sim=MarketSim.replay(SESSION, random_start=False), T=n - 1)
    env.reset(seed=0)
    done = False
    while not done:
        obs, _, done, _, info = env.step(4)
    assert info["t"] == n - 1 and -1 <= obs[3] <= 1


def test_marche_par_defaut_reglable():
    """D25 : les scripts des versions déjà rangées fixent le simulateur provisoire."""
    import pytest
    from finance_project.env import mm_env
    from finance_project.sim.stub import StubMarketSim
    try:
        mm_env.set_default_market("provisoire")
        env = mm_env.MarketMakingEnv()
        assert isinstance(env.sim, StubMarketSim) and env.phi == 5.0
        mm_env.set_default_market("calibre")
        assert isinstance(mm_env.MarketMakingEnv().sim, MarketSim)
        with pytest.raises(ValueError):
            mm_env.set_default_market("binance")
    finally:
        mm_env.set_default_market("calibre")
