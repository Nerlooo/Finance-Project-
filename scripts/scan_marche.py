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
    score          exec_min × net_bp (si positif) : où le bot a le plus de chances d'être exécuté avec profit

Usage : uv run python scripts/scan_marche.py [--seconds 180]
Écrit scan_marche.csv. Ce sont des estimations sur quelques minutes : relancer à un autre moment peut changer l'ordre.
"""
import argparse
import asyncio
import csv
import json
import math
import time

SPOT = ["PEPEUSDT", "ENAUSDT", "ADAUSDT", "ALGOUSDT", "NEARUSDT", "DOGEUSDT", "XRPUSDT", "SOLUSDT", "TRXUSDT",
        "CKBUSDT", "BTCUSDT"]
FUTURES = ["1000PEPEUSDT", "DOGEUSDT", "XRPUSDT", "ENAUSDT", "ADAUSDT", "NEARUSDT", "SOLUSDT", "ETHUSDT", "BTCUSDT"]
FEE_BP = {"spot": 10.0, "futures": 2.0}


class Stats:
    def __init__(self, market: str, symbol: str):
        self.market, self.symbol = market, symbol
        self.book = None
        self.n_book = 0
        self.spread_sum = self.queue_sum = 0.0
        self.vol_best = 0.0              # USDT échangés au meilleur prix
        self.vol_all = 0.0
        self.moves = self.good = 0
        self.t0 = self.t1 = None

    def on_book(self, b: dict, ts: float):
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
        usdt = t["price"] * t["qty"]
        self.vol_all += usdt
        best = self.book["bid"] if t["buyer_maker"] else self.book["ask"]
        if abs(t["price"] - best) <= 1e-12 * max(1.0, best) or t["price"] == best:
            self.vol_best += usdt

    def summary(self) -> dict | None:
        if not self.n_book or self.t1 is None or self.t1 <= self.t0:
            return None
        minutes = max((self.t1 - self.t0) / 60, 1e-9)
        spread = self.spread_sum / self.n_book
        queue = self.queue_sum / self.n_book
        vol_side_min = self.vol_best / 2 / minutes
        rotation = queue / (vol_side_min / 60) if vol_side_min > 0 else math.inf
        exec_min = 2 * 60 / rotation if math.isfinite(rotation) and rotation > 0 else 0.0
        net = spread - 2 * FEE_BP[self.market]
        return {"marche": self.market, "paire": self.symbol, "ecart_bp": round(spread, 3),
                "file_usdt": round(queue), "vol_meilleur_usdt_min": round(vol_side_min),
                "rotation_s": round(rotation, 1) if math.isfinite(rotation) else None,
                "exec_min": round(exec_min, 2), "signal_%": round(100 * self.good / self.moves) if self.moves else None,
                "mouvements": self.moves, "net_bp": round(net, 2), "score": round(exec_min * max(net, 0.0), 2)}


async def listen(market: str, symbols: list[str], stats: dict, seconds: int, kinds=("bookTicker", "aggTrade")):
    import websockets

    from finance_project.live.micro import parse
    from finance_project.live.paper import ssl_context
    streams = "/".join(f"{s.lower()}@{k}" for s in symbols for k in kinds)
    if market == "futures":   # migration 2026 : carnet sur /public, transactions sur /market
        route = "public" if kinds == ("bookTicker",) else "market"
        url = f"wss://fstream.binance.com/{route}/stream?streams={streams}"
    else:
        url = f"wss://stream.binance.com:9443/stream?streams={streams}"
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            async with websockets.connect(url, ping_interval=20, open_timeout=10, ssl=ssl_context()) as ws:
                while time.monotonic() < end:
                    msg = await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.monotonic()))
                    sym = json.loads(msg).get("stream", "").split("@")[0].upper()
                    ev = parse(msg)
                    if ev is None or (market, sym) not in stats:
                        continue
                    kind, d = ev
                    st = stats[(market, sym)]
                    st.on_book(d, time.monotonic()) if kind == "B" else st.on_trade(d, time.monotonic())
        except asyncio.TimeoutError:
            break
        except Exception as e:
            print(f"[{market}] {type(e).__name__}: {str(e)[:120]} ; nouvelle tentative")
            await asyncio.sleep(2)


async def main_async(seconds: int):
    stats = {("spot", s): Stats("spot", s) for s in SPOT}
    stats.update({("futures", s): Stats("futures", s) for s in FUTURES})
    print(f"Écoute de {len(SPOT)} paires au comptant et {len(FUTURES)} contrats à terme pendant {seconds} s…")
    await asyncio.gather(listen("spot", SPOT, stats, seconds),
                         listen("futures", FUTURES, stats, seconds, ("bookTicker",)),
                         listen("futures", FUTURES, stats, seconds, ("aggTrade",)))
    return [r for r in (st.summary() for st in stats.values()) if r]


def show(rows: list[dict]):
    rows.sort(key=lambda r: r["score"], reverse=True)
    print(f"\n{'marché':8s} {'paire':13s} {'écart bp':>9s} {'file USDT':>11s} {'vol/min':>10s} {'rotation s':>11s}"
          f" {'exéc/min':>9s} {'signal %':>9s} {'net bp':>7s} {'score':>7s}")
    for r in rows:
        print(f"{r['marche']:8s} {r['paire']:13s} {r['ecart_bp']:>9.2f} {r['file_usdt']:>11,} {r['vol_meilleur_usdt_min']:>10,}"
              f" {str(r['rotation_s']):>11s} {r['exec_min']:>9.2f} {str(r['signal_%']):>9s} {r['net_bp']:>7.2f} {r['score']:>7.2f}"
              .replace(",", " "))
    best = rows[0] if rows and rows[0]["score"] > 0 else None
    if best:
        flag = " --market futures" if best["marche"] == "futures" else ""
        print(f"\nMeilleur candidat : {best['paire']} ({best['marche']}). Lancer :\n"
              f"  uv run python scripts/bot_micro.py live --symbol {best['paire']}{flag} --plot")
    else:
        print("\nAucune paire n'a un gain net positif après frais avec des exécutions mesurées sur cette période.")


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
