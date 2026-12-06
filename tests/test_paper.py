import json

import numpy as np

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.live.paper import PaperConfig, PaperTrader, SessionWriter, read_session, replay

BOOK = {"bid": 99.995, "bid_qty": 1.0, "ask": 100.005, "ask_qty": 1.0}


def book(mid, bq=1.0, aq=1.0):
    return {"bid": mid - 0.005, "bid_qty": bq, "ask": mid + 0.005, "ask_qty": aq}


def vente(px):   # transaction vendeuse (le vendeur agresse : buyer_maker = vrai)
    return {"ts_ms": 0, "price": px, "qty": 0.01, "buyer_maker": True}


def achat(px):
    return {"ts_ms": 0, "price": px, "qty": 0.01, "buyer_maker": False}


def trader_pret(policy=lambda o: 0, sigma=2.0, **kw):
    """Trader après une chauffe de 3 s où σ est forcé à `sigma` (unité = σ/2)."""
    cfg = PaperConfig(duration_s=50, warmup_s=3, **kw)
    tr = PaperTrader(policy, cfg)
    for m in (100.0, 100.0 + sigma, 100.0):
        tr.step(book(m), [])
    return tr


def test_pas_de_cotation_pendant_la_chauffe():
    tr = PaperTrader(lambda o: 0, PaperConfig(duration_s=10, warmup_s=5))
    for _ in range(5):
        row = tr.step(BOOK, [vente(0.0), achat(1e9)])
        assert row["phase"] == "chauffe" and row["bid_px"] is None and tr.n_trades == 0


def test_cotations_a_l_echelle_de_sigma_mesure():
    tr = trader_pret(sigma=2.0)                  # σ mesuré = écart type de [+2, -2] = 2 ; unité = 1
    row = tr.step(book(100.0), [])                # action 0 = (1, 1)
    assert tr.sigma == 2.0
    assert row["bid_px"] == 99.0 and row["ask_px"] == 101.0


def test_execution_quand_une_transaction_traverse():
    tr = trader_pret()
    tr.step(book(100.0), [])                     # affiche 99 / 101
    row = tr.step(book(100.0), [vente(99.5), achat(100.5)])   # ne traversent pas
    assert not row["bid_fill"] and not row["ask_fill"]
    row = tr.step(book(100.0), [vente(98.9), achat(101.2)])   # traversent
    assert row["bid_fill"] and row["ask_fill"] and tr.q == 0 and tr.n_trades == 2
    assert np.isclose(tr.cash, 10_000 + (101 - 99) * 0.001)  # gain de l'écart


def test_seul_le_bon_cote_est_execute():
    tr = trader_pret()
    tr.step(book(100.0), [])
    row = tr.step(book(100.0), [achat(98.0)])    # transaction ACHETEUSE sous notre bid : n'exécute pas le bid
    assert not row["bid_fill"]


def test_limite_de_stock():
    tr = trader_pret(policy=lambda o: 0)
    tr.q = 0.02
    row = tr.step(book(100.0), [])
    assert row["bid_px"] is None and row["ask_px"] is not None


def test_etat_identique_a_l_environnement():
    """Mêmes mids que l'environnement -> même vecteur d'état (stock, volatilité, tendance)."""
    env = MarketMakingEnv()
    env.reset(seed=4)
    mids = [env.sim.mid]
    for _ in range(40):
        env.step(9)
        mids.append(env.sim.mid)
    o_env = env._obs()
    cfg = PaperConfig(duration_s=1000, warmup_s=0)
    tr = PaperTrader(lambda o: 9, cfg)
    tr.sigma = env.sigma_ref
    for m in mids:
        tr.mids.append(m)
    tr.t = 40
    o = tr.observation(imbalance=float(o_env[3]))
    assert np.allclose(o[[0, 2, 3, 4]], o_env[[0, 2, 3, 4]], atol=1e-6)
    assert np.isclose(o[1], o_env[1], atol=1e-6)


def test_rejeu_identique(tmp_path):
    rng = np.random.default_rng(0)
    cfg = PaperConfig(duration_s=30, warmup_s=5)
    meta = {"policy": "test", "source": "test", "debut": "-", "config": cfg.__dict__}
    w = SessionWriter(tmp_path / "s", meta)
    live = PaperTrader(lambda o: int(o[0] > 0) * 6 + 2 * int(o[0] <= 0), cfg)
    mid = 100.0
    while not live.done:
        trades = [vente(mid - rng.exponential(1.0)) for _ in range(rng.poisson(3))] + \
                 [achat(mid + rng.exponential(1.0)) for _ in range(rng.poisson(3))]
        mid += rng.normal()
        b = book(round(mid, 2), rng.uniform(0.1, 3), rng.uniform(0.1, 3))
        w.write(live.t, 0, b, trades, live.step(b, trades))
    w.close()
    assert len(read_session(tmp_path / "s")) == 35
    again = replay(tmp_path / "s", live.policy, False, out=tmp_path / "r.csv")
    assert (tmp_path / "s" / "bot.csv").read_text() == (tmp_path / "r.csv").read_text()
    assert again.rows[-1]["pnl"] == live.rows[-1]["pnl"]
    assert json.loads((tmp_path / "s" / "meta.json").read_text())["policy"] == "test"


def test_tls_verifie_avec_les_certificats_du_systeme():
    import ssl

    from finance_project.live.paper import ssl_context
    c = ssl_context()
    assert type(c).__module__.startswith("truststore")      # magasin de certificats du système
    assert c.verify_mode == ssl.CERT_REQUIRED and c.check_hostname  # vérification jamais désactivée
