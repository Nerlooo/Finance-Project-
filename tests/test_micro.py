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
    # 5 s après chacune des 10 ventes à 100, le mid valait encore 99,5 (la hausse n'arrive qu'à 60 s) : + demi-écart
    assert np.isclose(r["markout_bp"], (100 - 99.5) / 100 * 1e4, atol=0.01) and r["score"] > 0


def test_scan_markout_negatif_si_le_prix_part_contre_le_teneur():
    from scan_marche import Stats
    st = Stats("futures", "XUSDT")
    st.on_book(book(99, 10, 100, 10), 0.0)
    st.on_trade({"price": 100.0, "qty": 1.0, "buyer_maker": False}, 0.5)  # il vend à 100…
    st.on_book(book(101, 10, 102, 10), 1.0)              # … et le prix monte aussitôt
    st.on_book(book(101, 10, 102, 10), 6.0)              # soldé au mid 101,5
    r = st.summary()
    assert np.isclose(r["markout_bp"], -150.0, atol=0.01) and r["score"] == 0.0


def test_scan_markout_positif_et_filtre_du_tick():
    from scan_marche import Stats
    st = Stats("futures", "XUSDT", tick=1.0)             # tick 1 / 99,5 ≈ 100 bp > 2 × 2 bp
    st.on_book(book(99, 10, 100, 10), 0.0)
    st.on_trade({"price": 99.0, "qty": 1.0, "buyer_maker": True}, 1.0)   # le teneur de marché achète à 99
    st.on_book(book(99, 10, 100, 10), 7.0)              # mid 99,5 après 6 s : + demi-écart
    r = st.summary()
    assert np.isclose(r["markout_bp"], 0.5 / 99 * 1e4, atol=0.01) and r["tick_ok"]
    assert np.isclose(r["gain_exec_bp"], r["markout_bp"] - 2.0, atol=0.01) and r["score"] > 0
    petit = Stats("spot", "YUSDT", tick=0.001)           # tick 0,1 bp < 2 × 10 bp : écarté
    petit.on_book(book(99, 10, 100, 10), 0.0)
    petit.on_trade({"price": 99.0, "qty": 1.0, "buyer_maker": True}, 1.0)
    petit.on_book(book(99, 10, 100, 10), 7.0)
    assert not petit.summary()["tick_ok"] and petit.summary()["score"] == 0.0


# ---------------------------------------------------------------- v5b : priorité dans la file
def test_v5b_ameliore_un_seul_cote_si_ecart_de_deux_ticks():
    tr = MicroTrader(cfg(improve_one_side=True))
    tr.on_book(book(98, 30, 100, 10), 0)                 # écart 2 ticks, I = 0,75 : l'achat est le mieux protégé
    assert tr.quotes() == {"bid": 99, "ask": 100}       # premier du nouveau niveau à 99, vente au meilleur prix
    assert tr.orders["bid"][0].ahead == 0.0
    v5 = MicroTrader(cfg())
    v5.on_book(book(98, 30, 100, 10), 0)                 # v5 : amélioration des deux côtés impossible, rien
    assert v5.quotes() == {"bid": 98, "ask": 100}


def test_v5b_amelioration_refusee_si_les_frais_ne_sont_pas_couverts():
    tr = MicroTrader(cfg(improve_one_side=True, fee=0.006))   # 1 tick / 99 ≈ 1 % < 2 × 0,6 %
    tr.on_book(book(98, 30, 100, 10), 0)
    assert tr.quotes() == {"bid": 98, "ask": 100}


def test_v5b_ameliore_les_deux_cotes_si_l_ecart_le_permet():
    tr = MicroTrader(cfg(improve_one_side=True))
    tr.on_book(book(96, 10, 100, 10), 0)
    assert tr.quotes() == {"bid": 97, "ask": 99}


def test_v5b_ne_rejoint_pas_une_file_trop_longue():
    tr = MicroTrader(cfg(max_wait_s=10.0, rate_tau_s=1.0))
    tr.on_book(book(99, 1000, 100, 1000), 0)
    assert tr.quotes() == {"bid": 99, "ask": 100}        # préchauffage : la règle ne s'applique pas encore
    for k in range(5):                                    # quelques unités/s échangées au meilleur achat
        tr.on_trade(sell(99, 1), 200 * k + 100)
    assert np.isclose(tr.orders["bid"][0].ahead, 995)
    tr.on_book(book(99, 995, 100, 1000), 1000)          # 995 devant nous : des centaines de secondes d'attente
    assert tr.expected_wait_s("bid", 1000) > 100
    assert tr.quotes()["bid"] is None                    # on quitte la fin de file
    assert tr.quotes()["ask"] is None                    # aucun échange à la vente : attente infinie
    tr.on_book(book(99, 2, 100, 2), 1100)               # file achat courte : on y retourne
    assert tr.quotes()["bid"] == 99 and tr.quotes()["ask"] is None


def test_v5b_le_cote_qui_vide_le_stock_reste_en_file():
    tr = MicroTrader(cfg(max_wait_s=10.0, rate_tau_s=1.0))
    tr.on_book(book(99, 1, 100, 1), 0)
    tr.on_trade(sell(99, 2), 100)                        # achat exécuté : stock +1
    assert tr.q == 1
    tr.on_book(book(99, 1000, 100, 1000), 2000)         # aucun débit à la vente : attente infinie
    assert tr.expected_wait_s("ask", 2000) > 10
    assert tr.quotes()["ask"] == 100                     # mais la vente vide le stock : gardée
    sans_stock = MicroTrader(cfg(max_wait_s=10.0, rate_tau_s=1.0))
    sans_stock.on_book(book(99, 1, 100, 1), 0)
    sans_stock.on_book(book(99, 1000, 100, 1000), 2000)
    assert sans_stock.quotes()["ask"] is None            # sans stock, la même vente est retirée


def test_scan_intervalle_de_confiance_et_message_sans_candidat(capsys):
    from scan_marche import Stats, show
    st = Stats("futures", "XUSDT", tick=1.0)
    st.on_book(book(99, 10, 100, 10), 0.0)
    for k in range(4):                                    # 4 achats du teneur de marché à 99
        st.on_trade({"price": 99.0, "qty": 1.0, "buyer_maker": True}, 1.0 + k)
    st.on_book(book(98, 10, 99, 10), 7.0)                # 2 soldés au mid 99,5 (avant la baisse)…
    st.on_book(book(98, 10, 99, 10), 9.0)                # … 2 au mid 98,5 : markout moyen 0, IC > 0
    r = st.summary()
    assert r["n_markout"] == 4 and abs(r["markout_bp"]) < 0.01 and r["ic_bp"] > 0
    assert r["score"] == 0.0
    show([r])
    out = capsys.readouterr().out
    assert "pas une panne" in out and "La moins mauvaise" in out and "XUSDT" in out


def test_pnl_si_tout_revendu():
    tr = MicroTrader(cfg(taker_fee=0.001))
    tr.on_book(book(99, 1, 100, 1), 0)
    tr.on_trade(sell(99, 2), 1)                          # achat de 1 à 99
    tr.on_book(book(99, 1, 101, 1), 2)                   # mid 100
    assert np.isclose(tr.pnl(), 1.0)                     # stock valorisé au mid : +1
    assert np.isclose(tr.pnl_liquidation(), -99 * 0.001) # revendu au meilleur achat 99, frais preneur : −0,099


def test_execution_selon_la_taille_de_l_ordre():
    tr = MicroTrader(cfg(size=5.0, size_aware_fills=True))
    tr.on_book(book(99, 10, 100, 10), 0)                 # 10 devant nous, ordre de 5
    assert tr.on_trade(sell(99, 12), 1) == []            # 10 pour la file, 2 pour nous : pas assez
    o = tr.orders["bid"][0]
    assert o.ahead == 0 and o.got == 2
    tr.on_book(book(99, 8, 100, 10), 2)                  # mise à jour du carnet : le cumul est conservé
    assert tr.orders["bid"][0].got == 2
    fills = tr.on_trade(sell(99, 3), 3)                  # 2 + 3 = 5 : exécuté
    assert len(fills) == 1 and tr.q == 5
    ancien = MicroTrader(cfg(size=5.0))                  # ancienne règle : exécuté dès que la file est dépassée
    ancien.on_book(book(99, 10, 100, 10), 0)
    assert len(ancien.on_trade(sell(99, 12), 1)) == 1


def test_traversee_execute_tout_l_ordre():
    tr = MicroTrader(cfg(size=5.0, size_aware_fills=True))
    tr.on_book(book(99, 10, 100, 10), 0)
    assert len(tr.on_trade(sell(98, 1), 1)) == 1         # transaction sous notre prix : niveau épuisé
