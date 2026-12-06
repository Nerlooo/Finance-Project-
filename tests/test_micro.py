import sys

import numpy as np

from finance_project.live.micro import EventWriter, MicroConfig, MicroTrader, replay_events

sys.path.insert(0, "scripts")


def book(bid, bq, ask, aq):
    return {"bid": bid, "bid_qty": bq, "ask": ask, "ask_qty": aq}


def sell(px, q):   # vendeur agresseur : touche les achats
    return {"price": px, "qty": q, "buyer_maker": True}


def cfg(**kw):
    base = dict(size=1.0, tick=1.0, latency_ms=0, theta_out=0.25, theta_in=0.35, inv_max_orders=5, inv_soft_orders=3)
    return MicroConfig(**{**base, **kw})


def test_rejoint_le_meilleur_prix_et_garde_sa_place():
    tr = MicroTrader(cfg())
    tr.on_book(book(99, 10, 100, 10), 0)
    assert tr.quotes() == {"bid": 99, "ask": 100}
    o = tr.orders["bid"][0]
    assert o.ahead == 10
    assert tr.on_trade(sell(99, 4), 1) == [] and o.ahead == 6
    tr.on_book(book(99, 6, 100, 10), 2)                 # même prix : même ordre, même place
    assert tr.orders["bid"][0] is o and o.ahead == 6
    fills = tr.on_trade(sell(99, 7), 3)                 # 7 > 6 devant nous : exécuté
    assert len(fills) == 1 and fills[0]["side"] == "achat" and tr.q == 1


def test_annulations_au_prorata():
    tr = MicroTrader(cfg())
    tr.on_book(book(99, 10, 100, 10), 0)
    tr.on_book(book(99, 5, 100, 10), 1)                 # 5 annulés, aucun échange : la moitié devant nous
    assert np.isclose(tr.orders["bid"][0].ahead, 5.0)


def test_retire_le_cote_menace_avec_hysteresis():
    tr = MicroTrader(cfg())
    tr.on_book(book(99, 10, 100, 10), 0)
    tr.on_book(book(99, 2, 100, 18), 1)                 # I = 0,10 < 0,25 : la file acheteuse fond
    assert tr.quotes()["bid"] is None and tr.quotes()["ask"] == 100
    tr.on_book(book(99, 6, 100, 14), 2)                 # I = 0,30 : entre les seuils, reste retiré
    assert tr.quotes()["bid"] is None
    tr.on_book(book(99, 8, 100, 12), 3)                 # I = 0,40 > 0,35 : revient
    assert tr.quotes()["bid"] == 99


def test_latence_ordre_et_annulation():
    tr = MicroTrader(cfg(latency_ms=100))
    tr.on_book(book(99, 10, 100, 10), 0)
    assert tr.orders["bid"][0].ahead is None            # pas encore arrivé
    assert tr.on_trade(sell(98, 1), 50) == []           # transaction à travers avant l'arrivée : rien
    tr.on_book(book(99, 10, 100, 10), 120)              # arrivé : fin de file
    assert tr.orders["bid"][0].ahead == 10
    tr.on_book(book(99, 1, 100, 19), 200)               # signal contre l'achat : annulation envoyée
    assert tr.quotes()["bid"] is None and len(tr.orders["bid"]) == 1
    fills = tr.on_trade(sell(98, 1), 250)               # encore exécutable pendant la latence d'annulation
    assert len(fills) == 1 and fills[0]["annule"] == 1
    tr.on_book(book(98, 10, 99, 10), 320)
    assert all(o.cancel_ms is None for o in tr.orders["bid"])


def test_limite_de_stock_et_frais():
    tr = MicroTrader(cfg(inv_max_orders=2, fee=0.001))
    tr.on_book(book(99, 1, 100, 1), 0)
    for k in range(3):
        tr.on_trade(sell(98, 5), k + 1)
        tr.on_book(book(99, 1, 100, 1), k + 1)
    assert tr.q == 2 and tr.quotes()["bid"] is None     # plafond atteint : plus d'achat
    assert np.isclose(tr.cash, 10_000 - 2 * 99 - 2 * 99 * 0.001)


def test_ameliore_le_prix_si_l_ecart_le_permet():
    tr = MicroTrader(cfg(fee=0.0))
    tr.on_book(book(96, 10, 100, 10), 0)                # écart de 4 ticks
    assert tr.quotes() == {"bid": 97, "ask": 99}
    assert tr.orders["bid"][0].ahead == 0.0             # seul au nouveau meilleur prix


def test_rejeu_identique(tmp_path):
    rng = np.random.default_rng(0)
    c = cfg(latency_ms=50, fee=0.0002)
    w = EventWriter(tmp_path, {"symbol": "TESTUSDT", "config": c.__dict__})
    live, ts, mid = MicroTrader(cfg(latency_ms=50, fee=0.0002)), 0, 100
    for _ in range(3000):
        ts += int(rng.integers(5, 60))
        if rng.random() < 0.5:
            if rng.random() < 0.05:
                mid += rng.choice([-1, 1])
            b = book(mid - 1, float(rng.uniform(1, 20)), mid, float(rng.uniform(1, 20)))
            w.book(ts, b)
            live.on_book(b, ts)
        elif live.book is not None:
            t = {"price": float(live.book["bid"] if rng.random() < .5 else live.book["ask"]),
                 "qty": float(rng.uniform(0.1, 6))}
            t["buyer_maker"] = t["price"] == live.book["bid"]
            w.trade(ts, t)
            for f in live.on_trade(t, ts):
                w.fill(f)
    w.close()
    again = replay_events(tmp_path)
    assert len(live.fills) > 10 and len(again.fills) == len(live.fills) and again.pnl() == live.pnl()


def test_scan_statistiques():
    from scan_marche import Stats
    st = Stats("futures", "XUSDT")
    st.on_book(book(99, 30, 100, 10), 0.0)               # I = 0,75 : annonce une hausse
    for k in range(10):
        st.on_trade({"price": 100.0, "qty": 1.0, "buyer_maker": False}, k + 0.5)
    st.on_book(book(100, 10, 101, 10), 60.0)             # le prix monte : signal juste
    r = st.summary()
    assert r["signal_%"] == 100 and r["mouvements"] == 1
    assert r["vol_meilleur_usdt_min"] == 500 and r["net_bp"] < r["ecart_bp"]
