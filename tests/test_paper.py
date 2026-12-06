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


def test_regle_traverse_plus_prudente():
    for rule, attendu in (("touche", True), ("traverse", False)):
        tr = trader_pret(fill_rule=rule)
        tr.step(book(100.0), [])                  # affiche 99 / 101
        row = tr.step(book(100.0), [vente(99.0)])  # transaction exactement à notre prix
        assert bool(row["bid_fill"]) is attendu
    tr = trader_pret(fill_rule="traverse")
    tr.step(book(100.0), [])
    assert tr.step(book(100.0), [vente(98.99)])["bid_fill"]   # traversée stricte : exécuté


def test_tick_de_l_actif():
    tr = trader_pret(exchange_tick=0.5)
    row = tr.step(book(100.2), [])                # unité 1 : bid 99,2 -> 99,0 ; ask 101,2 -> 101,5
    assert row["bid_px"] == 99.0 and row["ask_px"] == 101.5


def test_classement_des_actifs():
    import sys
    sys.path.insert(0, "scripts")
    from choisir_actif import rank
    info = {"symbols": [
        {"symbol": s, "status": "TRADING", "quoteAsset": "USDT", "baseAsset": s[:-4],
         "filters": [{"filterType": "PRICE_FILTER", "tickSize": t}]}
        for s, t in (("BTCUSDT", "0.01"), ("PEPEUSDT", "0.00000001"), ("RAREUSDT", "0.0001"), ("USDCUSDT", "0.0001"))]}
    tickers = [{"symbol": "BTCUSDT", "quoteVolume": "2e9"}, {"symbol": "PEPEUSDT", "quoteVolume": "3e8"},
               {"symbol": "RAREUSDT", "quoteVolume": "1e5"}, {"symbol": "USDCUSDT", "quoteVolume": "5e9"}]
    books = [{"symbol": "BTCUSDT", "bidPrice": "46700.00", "askPrice": "46700.01"},
             {"symbol": "PEPEUSDT", "bidPrice": "0.00000800", "askPrice": "0.00000801"},
             {"symbol": "RAREUSDT", "bidPrice": "1.0000", "askPrice": "1.0100"},
             {"symbol": "USDCUSDT", "bidPrice": "1.0000", "askPrice": "1.0001"}]
    r = rank(info, tickers, books, min_volume=20e6)
    assert [x["symbol"] for x in r if x["liquide"]] == ["PEPEUSDT", "BTCUSDT"]   # stable exclue, RARE trop peu liquide
    assert round(r[0]["spread_bps"], 1) == 12.5 and r[1]["spread_bps"] < 0.01


def test_file_d_attente_au_meilleur_prix():
    """Règle « file » : derrière 5 unités au meilleur bid, exécuté quand plus de 5 unités s'y sont échangées."""
    cfg = PaperConfig(duration_s=50, warmup_s=3, fill_rule="file", exchange_tick=1.0, size=1.0, q_max=20.0)
    tr = PaperTrader(lambda o: 0, cfg)                     # action 0 : niveau 1 de chaque côté
    b = {"bid": 99.0, "bid_qty": 5.0, "ask": 100.0, "ask_qty": 5.0}   # écart = 1 tick ; mid 99,5
    for _ in range(3):
        tr.step(b, [])
    tr.sigma = 0.2                                          # unité 0,1 : les cotations tombent sur 99 / 100
    tr.step(b, [])
    assert tr.quotes == (99.0, 100.0) and tr.queue == [5.0, 5.0]
    v = lambda px, q: {"ts_ms": 0, "price": px, "qty": q, "buyer_maker": True}
    row = tr.step(b, [v(99.0, 3.0)])                        # 3 échangés à notre prix : encore 2 devant
    assert not row["bid_fill"] and tr.queue[0] == 2.0       # même prix : on garde sa place
    row = tr.step(b, [v(99.0, 2.5)])                        # 2,5 de plus : notre tour est passé
    assert row["bid_fill"]


def test_file_traversee_et_amelioration():
    cfg = PaperConfig(duration_s=50, warmup_s=0, fill_rule="file", exchange_tick=1.0, size=1.0, q_max=20.0)
    tr = PaperTrader(lambda o: 0, cfg)
    tr.sigma = 0.2
    tr.quotes, tr.queue = (99.0, None), [None, None]        # derrière le meilleur prix
    assert tr._queue_fills([{"ts_ms": 0, "price": 99.0, "qty": 100, "buyer_maker": True}]) == (False, False)
    tr.queue = [None, None]
    assert tr._queue_fills([{"ts_ms": 0, "price": 98.0, "qty": 0.1, "buyer_maker": True}])[0]   # traversée
    tr.quotes = (None, None)
    tr._update_queue(100.0, None, {"bid": 99.0, "bid_qty": 7, "ask": 101.0, "ask_qty": 7})
    assert tr.queue[0] == 0.0                               # meilleur prix amélioré : personne devant


def test_prix_minuscules_enregistres():
    cfg = PaperConfig(duration_s=10, warmup_s=0, exchange_tick=1e-8)
    tr = PaperTrader(lambda o: 9, cfg)
    tr.sigma = 1e-8
    row = tr.step({"bid": 3.57e-06, "bid_qty": 1e9, "ask": 3.58e-06, "ask_qty": 1e9}, [])
    assert row["mid"] == 3.575e-06


def test_annulations_font_avancer_la_file():
    """10 devant nous sur un niveau de 20 ; 8 annulés sans transaction -> 4 annulés devant nous (prorata)."""
    for cancels, attendu in ((False, 10.0), (True, 6.0)):
        cfg = PaperConfig(duration_s=50, warmup_s=0, fill_rule="file", queue_cancels=cancels,
                          exchange_tick=1.0, size=1.0, q_max=20.0)
        tr = PaperTrader(lambda o: 0, cfg)
        tr.sigma = 0.2
        tr.quotes = (None, None)
        tr._update_queue(99.0, None, {"bid": 99.0, "bid_qty": 20.0, "ask": 100.0, "ask_qty": 5.0})
        tr.queue[0] = 10.0                               # 10 devant nous dans un niveau de 20
        tr.quotes = (99.0, None)
        tr._queue_fills([])                              # aucune transaction pendant la seconde
        tr._update_queue(99.0, None, {"bid": 99.0, "bid_qty": 12.0, "ask": 100.0, "ask_qty": 5.0})
        assert np.isclose(tr.queue[0], attendu)
