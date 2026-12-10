"""Classe les paires USDT de Binance (au comptant) selon leur intérêt pour la tenue de marché.

Idée (littérature sur la taille du tick) : sur un actif « petit tick » comme BTCUSDT (tick 0,01 pour ~47 000,
soit 0,00002 %), l'écart est quasi nul et les gains des ordres limites sont absorbés par la sélection
adverse. Un actif « grand tick » (écart bloqué à un tick qui pèse lourd dans le prix) laisse un vrai écart
à capturer, à condition d'être assez liquide pour être exécuté souvent.

Critères, calculés sur les données publiques (sans clé) :
    tick_bps     tick / prix, en points de base (1 bp = 0,01 %)
    spread_bps   écart actuel / prix, en bp
    volume       volume des 24 dernières heures, en USDT
    net_bps      tick_bps − 2 × frais maker (--fee-bp) : gain d'un aller-retour à un tick d'écart, frais payés
    score        (spread_bps − 2 × frais) × log10(volume) parmi les paires assez liquides (≥ --min-volume)
                 dont le tick couvre les frais (net_bps > 0) ; 0 sinon

Frais par défaut : 2 bp (maker des contrats à terme USDⓈ-M) ; --fee-bp 10 pour le comptant. Un tick qui ne couvre
pas deux fois les frais ne laisse aucun gain, quel que soit le volume (Albers et al. 2025 : les frais sont le premier
obstacle de la tenue de marché sur Binance). Étape suivante : scripts/scan_marche.py mesure exécutions et markout.

Usage : uv run python scripts/choisir_actif.py [--min-volume 20e6] [--top 20] [--fee-bp 2]
Écrit aussi actifs_classement.csv. Les grands écarts ont une contrepartie : volatilité et mouvements brusques.
"""
import argparse
import csv
import json
import math
import urllib.request

HOSTS = ("https://api.binance.com", "https://data-api.binance.vision")
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "BUSD", "AEUR", "USD1", "U", "XUSD", "EURI"}


def get(path: str):
    from finance_project.live.paper import ssl_context
    err = None
    for h in HOSTS:
        try:
            with urllib.request.urlopen(h + path, context=ssl_context(), timeout=20) as r:
                return json.load(r)
        except Exception as e:  # essaie l'autre adresse
            err = e
    raise SystemExit(f"Binance injoignable ({type(err).__name__}: {err})")


def rank(info: dict, tickers: list, books: list, min_volume: float, fee_bp: float = 2.0) -> list[dict]:
    meta = {}
    for s in info["symbols"]:
        if s.get("status") != "TRADING" or s.get("quoteAsset") != "USDT" or s.get("baseAsset") in STABLES:
            continue
        if "SPOT" not in s.get("permissions", ["SPOT"]) and not s.get("isSpotTradingAllowed", True):
            continue
        tick = next((float(f["tickSize"]) for f in s["filters"] if f["filterType"] == "PRICE_FILTER"), None)
        if tick:
            meta[s["symbol"]] = tick
    vol = {t["symbol"]: float(t["quoteVolume"]) for t in tickers}
    rows = []
    for b in books:
        sym = b["symbol"]
        if sym not in meta:
            continue
        bid, ask = float(b["bidPrice"]), float(b["askPrice"])
        if bid <= 0 or ask <= 0:
            continue
        mid = (bid + ask) / 2
        r = {"symbol": sym, "prix": mid, "tick": meta[sym], "tick_bps": meta[sym] / mid * 1e4,
             "spread_bps": (ask - bid) / mid * 1e4, "volume_usdt": vol.get(sym, 0.0)}
        r["liquide"] = r["volume_usdt"] >= min_volume
        r["net_bps"] = r["tick_bps"] - 2 * fee_bp
        ok = r["liquide"] and r["net_bps"] > 0
        r["score"] = (r["spread_bps"] - 2 * fee_bp) * math.log10(max(r["volume_usdt"], 10)) if ok else 0.0
        rows.append(r)
    return sorted(rows, key=lambda r: (r["liquide"], r["score"], r["tick_bps"]), reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-volume", type=float, default=20e6, help="volume 24 h minimum, en USDT")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--fee-bp", type=float, default=2.0, help="frais maker par ordre, en bp (2 futures, 10 comptant)")
    a = p.parse_args()
    rows = rank(get("/api/v3/exchangeInfo?permissions=SPOT"), get("/api/v3/ticker/24hr"),
                get("/api/v3/ticker/bookTicker"), a.min_volume, a.fee_bp)
    with open("actifs_classement.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'paire':14s} {'prix':>12s} {'tick (bp)':>10s} {'écart (bp)':>11s} {'net (bp)':>9s} {'volume 24h (M USDT)':>20s}")
    for r in [r for r in rows if r["liquide"]][:a.top]:
        flag = "" if r["net_bps"] > 0 else "  tick < 2 × frais"
        print(f"{r['symbol']:14s} {r['prix']:>12.6g} {r['tick_bps']:>10.2f} {r['spread_bps']:>11.2f} {r['net_bps']:>9.2f}"
              f" {r['volume_usdt'] / 1e6:>20.1f}{flag}")
    btc = next((r for r in rows if r["symbol"] == "BTCUSDT"), None)
    if btc:
        print(f"\nRéférence BTCUSDT : tick {btc['tick_bps']:.4f} bp, écart {btc['spread_bps']:.4f} bp, "
              f"volume {btc['volume_usdt'] / 1e6:.0f} M USDT")
    print("\nClassement complet : actifs_classement.csv. Pour lancer une session : "
          "uv run python scripts/scan_marche.py, puis scripts/bot_micro.py live --symbol <PAIRE> [--market futures]")


if __name__ == "__main__":
    main()
