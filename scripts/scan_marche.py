"""Mesure EN DIRECT, sur quelques minutes, quelles paires conviennent au bot v5 (tenue de marché au meilleur prix).

Pour chaque paire (comptant et contrats à terme perpétuels USDⓈ-M de Binance), à partir des flux publics :
    ecart_bp       écart moyen entre meilleur achat et meilleure vente, en points de base (0,01 %)
    file_usdt      quantité moyenne affichée au meilleur prix (devant nous si on la rejoint)
    vol_meilleur   volume échangé AU meilleur prix, en USDT par minute et par côté
    rotation_s     temps moyen pour que la file soit entièrement échangée (file / volume par seconde)
    exec_min       exécutions estimées par minute pour un ordre de chaque côté (≈ 2 × 60 / rotation_s)
    signal_%       quand le prix bouge, part des cas où le déséquilibre des files annonçait le bon sens
    net_bp         gain par aller-retour une fois les frais maker payés : écart − 2 × frais
                   (comptant : 10 bp par ordre ; contrats à terme : 2 bp, tarifs standard)
    tick_bp        tick de la bourse / prix, en bp (tick relatif)
    tick_ok        tick_bp > 2 × frais : sinon, même un écart d'un tick ne paie pas les frais d'un aller-retour
    markout_bp     gain RÉEL d'un teneur de marché exécuté au meilleur prix, mesuré HORIZON_S secondes après :
                   achat à p -> (mid futur − p) / p ; vente -> (p − mid futur) / p, pondéré par le montant.
                   = demi-écart capturé − sélection adverse (Albers et al. 2025 mesurent ces deux effets à 5 s).
    ic_bp          demi-largeur de l'intervalle de confiance à 95 % du markout (bruit de mesure sur la période) ;
                   avec peu d'exécutions (n petit), il peut valoir 0 si le prix n'a pas bougé : ne pas s'y fier
    n_markout      nombre d'exécutions dont le markout a été mesuré
    gain_exec_bp   markout_bp − frais : ce que rapporte une exécution, frais payés
    score          bp par minute = exec_min × gain_exec_bp, si positif et si tick_ok (sinon 0)

Pourquoi ce score (littérature) : la tenue de marché ne laisse un gain que sur les actifs à grand tick relatif
(Dayri & Rosenbaum ; Wyart et al.) ; les frais sont le premier obstacle et la sélection adverse le second
(Albers et al. 2025, Binance) ; écart − frais ne voit pas le second, le markout si.
Limite : le markout porte sur toutes les exécutions au meilleur prix, quelle que soit la place dans la file ;
un ordre en fin de file fait en général moins bien. Il dépend aussi beaucoup du moment : dans un marché agité
(gros volumes qui balaient les niveaux), il devient négatif partout et tous les scores tombent à 0. Ce n'est
pas une panne : il n'y a alors rien à gagner, il faut relancer plus tard.

Usage : uv run python scripts/scan_marche.py [--seconds 180]
Écrit scan_marche.csv. Ce sont des estimations sur quelques minutes : relancer à un autre moment peut changer l'ordre.
"""
import argparse
import asyncio
import csv
import json
import math
import time
from collections import deque

SPOT = ["PEPEUSDT", "ENAUSDT", "ADAUSDT", "ALGOUSDT", "NEARUSDT", "DOGEUSDT", "XRPUSDT", "SOLUSDT", "TRXUSDT",
        "CKBUSDT", "BTCUSDT"]
FUTURES = ["1000PEPEUSDT", "DOGEUSDT", "XRPUSDT", "ENAUSDT", "ADAUSDT", "NEARUSDT", "SOLUSDT", "ETHUSDT", "BTCUSDT",
           "ALGOUSDT", "TRXUSDT", "LTCUSDT", "CKBUSDT"]   # + paires à grand tick au comptant (docs/actifs_classement_*.csv)
FEE_BP = {"spot": 10.0, "futures": 2.0}
HORIZON_S = 5.0                       # horizon du markout (Albers et al. 2025)
TICK_URLS = {"spot": ["https://api.binance.com/api/v3/exchangeInfo", "https://data-api.binance.vision/api/v3/exchangeInfo"],
             "futures": ["https://fapi.binance.com/fapi/v1/exchangeInfo"]}


def exchange_ticks(market: str) -> dict[str, float]:
    """Tick de cotation de toutes les paires d'un marché ({} si Binance est injoignable)."""
    import urllib.request

    from finance_project.live.paper import ssl_context
    for url in TICK_URLS[market]:
        try:
            with urllib.request.urlopen(url, context=ssl_context(), timeout=20) as r:
                info = json.load(r)
            return {s["symbol"]: float(f["tickSize"]) for s in info["symbols"] if s.get("status") == "TRADING"
                    for f in s["filters"] if f["filterType"] == "PRICE_FILTER"}
        except Exception as e:
            print(f"[tick] {url} : {type(e).__name__} {str(e)[:100]}")
    return {}


class Stats:
    def __init__(self, market: str, symbol: str, tick: float | None = None):
        self.market, self.symbol, self.tick = market, symbol, tick
        self.pending = deque()           # exécutions au meilleur prix en attente de leur markout : (ts, prix, sens, USDT)
        self.mk_sum = self.mk_usdt = 0.0
        self.mk_sq = self.mk_w2 = 0.0    # pour l'intervalle de confiance (moyenne pondérée)
        self.mk_n = 0
        self.book = None
        self.n_book = 0
        self.spread_sum = self.queue_sum = 0.0
        self.vol_best = 0.0              # USDT échangés au meilleur prix
        self.vol_all = 0.0
        self.moves = self.good = 0
        self.t0 = self.t1 = None

    def _markout(self, ts: float):
        """Solde les exécutions vieilles d'au moins HORIZON_S avec le mid actuel."""
        if self.book is None:
            return
        mid = (self.book["bid"] + self.book["ask"]) / 2
        while self.pending and ts - self.pending[0][0] >= HORIZON_S:
            _, p, sign, usdt = self.pending.popleft()
            x = sign * (mid - p) / p * 1e4
            self.mk_sum += x * usdt
            self.mk_sq += x * x * usdt
            self.mk_usdt += usdt
            self.mk_w2 += usdt * usdt
            self.mk_n += 1

    def on_book(self, b: dict, ts: float):
        self._markout(ts)
        if self.book is not None:
            old_mid = (self.book["bid"] + self.book["ask"]) / 2
            mid = (b["bid"] + b["ask"]) / 2
            if mid != old_mid:
                i = self.book["bid_qty"] / max(self.book["bid_qty"] + self.book["ask_qty"], 1e-18)
                self.moves += 1
                self.good += int((i - 0.5) * (mid - old_mid) > 0)
        self.book = b
        mid = (b["bid"] + b["ask"]) / 2
        self.n_book += 1
        self.spread_sum += (b["ask"] - b["bid"]) / mid * 1e4
        self.queue_sum += (b["bid_qty"] * b["bid"] + b["ask_qty"] * b["ask"]) / 2
        if self.t0 is None:
            self.t0 = ts
        self.t1 = ts

    def on_trade(self, t: dict, ts: float):
        if self.book is None:
            return
        self._markout(ts)
        usdt = t["price"] * t["qty"]
        self.vol_all += usdt
        best = self.book["bid"] if t["buyer_maker"] else self.book["ask"]
        if abs(t["price"] - best) <= 1e-12 * max(1.0, best) or t["price"] == best:
            self.vol_best += usdt
            # vendeur agresseur (buyer_maker) : le teneur de marché a ACHETÉ, il gagne si le prix monte
            self.pending.append((ts, t["price"], 1 if t["buyer_maker"] else -1, usdt))

    def summary(self) -> dict | None:
        if not self.n_book or self.t1 is None or self.t1 <= self.t0:
            return None
        minutes = max((self.t1 - self.t0) / 60, 1e-9)
        spread = self.spread_sum / self.n_book
        queue = self.queue_sum / self.n_book
        vol_side_min = self.vol_best / 2 / minutes
        rotation = queue / (vol_side_min / 60) if vol_side_min > 0 else math.inf
        exec_min = 2 * 60 / rotation if math.isfinite(rotation) and rotation > 0 else 0.0
        fee = FEE_BP[self.market]
        net = spread - 2 * fee
        mid = (self.book["bid"] + self.book["ask"]) / 2
        tick_bp = self.tick / mid * 1e4 if self.tick else None
        tick_ok = tick_bp is None or tick_bp > 2 * fee      # tick inconnu : on ne filtre pas
        markout = self.mk_sum / self.mk_usdt if self.mk_usdt > 0 else None
        ic = None
        if markout is not None and self.mk_n >= 2:
            var = max(self.mk_sq / self.mk_usdt - markout ** 2, 0.0)   # variance pondérée
            ic = 1.96 * math.sqrt(var * self.mk_w2) / self.mk_usdt     # erreur type de la moyenne pondérée
        gain = markout - fee if markout is not None else None
        score = exec_min * max(gain, 0.0) if (gain is not None and tick_ok) else 0.0
        return {"marche": self.market, "paire": self.symbol, "ecart_bp": round(spread, 3),
                "file_usdt": round(queue), "vol_meilleur_usdt_min": round(vol_side_min),
                "rotation_s": round(rotation, 1) if math.isfinite(rotation) else None,
                "exec_min": round(exec_min, 2), "signal_%": round(100 * self.good / self.moves) if self.moves else None,
                "mouvements": self.moves, "net_bp": round(net, 2),
                "tick_bp": round(tick_bp, 3) if tick_bp is not None else None, "tick_ok": tick_ok,
                "markout_bp": round(markout, 2) if markout is not None else None,
                "ic_bp": round(ic, 2) if ic is not None else None, "n_markout": self.mk_n,
                "gain_exec_bp": round(gain, 2) if gain is not None else None, "score": round(score, 2)}


async def listen(market: str, symbols: list[str], stats: dict, seconds: int, kinds=("bookTicker", "aggTrade")):
    import websockets

    from finance_project.live.micro import parse
    from finance_project.live.paper import ssl_context
    streams = "/".join(f"{s.lower()}@{k}" for s in symbols for k in kinds)
    if market == "futures":   # migration 2026 : carnet sur /public, transactions sur /market
        route = "public" if kinds == ("bookTicker",) else "market"
        urls = [f"wss://fstream.binance.com/{route}/stream?streams={streams}"]
    else:                     # adresse de secours, comme bot_micro.py : :9443 est parfois injoignable
        urls = [f"wss://stream.binance.com:9443/stream?streams={streams}",
                f"wss://data-stream.binance.vision/stream?streams={streams}"]
    end = time.monotonic() + seconds
    k = 0
    while time.monotonic() < end:
        url = urls[k % len(urls)]
        try:
            async with websockets.connect(url, ping_interval=20, open_timeout=10, ssl=ssl_context()) as ws:
                while time.monotonic() < end:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.monotonic()))
                    except asyncio.TimeoutError:   # fin de la durée d'écoute (pas un échec de connexion)
                        return
                    sym = json.loads(msg).get("stream", "").split("@")[0].upper()
                    ev = parse(msg)
                    if ev is None or (market, sym) not in stats:
                        continue
                    kind, d = ev
                    st = stats[(market, sym)]
                    st.on_book(d, time.monotonic()) if kind == "B" else st.on_trade(d, time.monotonic())
        except Exception as e:       # dont l'échec d'ouverture (TimeoutError) : on passe à l'adresse suivante
            print(f"[{market}] {url.split('/')[2]} : {type(e).__name__}: {str(e)[:120]} ; nouvelle tentative")
            k += 1
            await asyncio.sleep(2)


async def main_async(seconds: int):
    ticks = {m: exchange_ticks(m) for m in ("spot", "futures")}
    lists = {m: [s for s in syms if not ticks[m] or s in ticks[m]] for m, syms in (("spot", SPOT), ("futures", FUTURES))}
    for m, syms in (("spot", SPOT), ("futures", FUTURES)):
        if missing := sorted(set(syms) - set(lists[m])):
            print(f"[{m}] paires absentes de Binance, ignorées : {', '.join(missing)}")
    stats = {(m, s): Stats(m, s, ticks[m].get(s)) for m in lists for s in lists[m]}
    print(f"Écoute de {len(lists['spot'])} paires au comptant et {len(lists['futures'])} contrats à terme pendant {seconds} s…")
    await asyncio.gather(listen("spot", lists["spot"], stats, seconds),
                         listen("futures", lists["futures"], stats, seconds, ("bookTicker",)),
                         listen("futures", lists["futures"], stats, seconds, ("aggTrade",)))
    return [r for r in (st.summary() for st in stats.values()) if r]


def mk(r: dict) -> str:
    if r["markout_bp"] is None:
        return "—"
    return f"{r['markout_bp']:+.2f}" + (f" ± {r['ic_bp']:.2f}" if r["ic_bp"] is not None else "") + f" n={r['n_markout']}"


def show(rows: list[dict]):
    neg = -math.inf
    rows.sort(key=lambda r: (r["score"], r["tick_ok"], r["gain_exec_bp"] if r["gain_exec_bp"] is not None else neg),
              reverse=True)
    print(f"\n{'marché':8s} {'paire':13s} {'tick bp':>8s} {'écart bp':>9s} {'file USDT':>11s} {'vol/min':>10s} {'rotation s':>11s}"
          f" {'exéc/min':>9s} {'signal %':>9s} {'markout ± IC95 (n exéc.)':>24s} {'gain/exéc':>9s} {'score bp/min':>12s}")
    for r in rows:
        print(f"{r['marche']:8s} {r['paire']:13s} {str(r['tick_bp']):>8s} {r['ecart_bp']:>9.2f} {r['file_usdt']:>11,}"
              f" {r['vol_meilleur_usdt_min']:>10,} {str(r['rotation_s']):>11s} {r['exec_min']:>9.2f} {str(r['signal_%']):>9s}"
              f" {mk(r):>24s} {str(r['gain_exec_bp']):>9s} {r['score']:>12.2f}{'' if r['tick_ok'] else '  (tick < 2 × frais)'}"
              .replace(",", " "))
    best = rows[0] if rows and rows[0]["score"] > 0 else None
    if best:
        flag = " --market futures" if best["marche"] == "futures" else ""
        print(f"\nMeilleur candidat : {best['paire']} ({best['marche']}), {best['score']:.2f} bp/min estimés. Lancer :\n"
              f"  uv run python scripts/bot_micro.py live --symbol {best['paire']}{flag} --plot")
    else:
        print("\nAucune paire n'a un gain positif après frais et sélection adverse sur cette période :"
              " ce n'est pas une panne, il n'y a rien à gagner en ce moment.")
        cand = [r for r in rows if r["tick_ok"] and r["gain_exec_bp"] is not None]
        if cand:
            r = cand[0]
            ic = f" ± {r['ic_bp']:.2f}" if r["ic_bp"] is not None else ""
            sig = ("écart non significatif, le bruit domine" if r["ic_bp"] is not None and r["gain_exec_bp"] + r["ic_bp"] > 0
                   else "perte significative")
            print(f"La moins mauvaise parmi celles dont le tick couvre les frais : {r['paire']} ({r['marche']}), "
                  f"{r['gain_exec_bp']:+.2f}{ic} bp par exécution ({sig}).")
        print("Le markout dépend du moment (marché calme ou agité) : relancer plus tard, ou plus longtemps (--seconds 600).")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=180)
    a = p.parse_args()
    rows = asyncio.run(main_async(a.seconds))
    with open("scan_marche.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    show(rows)


if __name__ == "__main__":
    main()
