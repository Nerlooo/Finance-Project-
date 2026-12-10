"""v5 / v5b — Le teneur de marché de microstructure, en direct sur Binance avec de l'argent fictif.

v5b (par défaut) = v5 + priorité dans la file : ne pas attendre en fin de longue file (--wait, en s) et
entrer seul, en tête, dans un écart qui s'ouvre (amélioration côté par côté). --policy v5 pour l'ancien bot.

    uv run python scripts/scan_marche.py                                   # 1) choisir la paire (3 min)
    uv run python scripts/bot_micro.py live --symbol ADAUSDT --market futures --plot
    uv run python scripts/bot_micro.py live --symbol 1000PEPEUSDT --market futures --fee 0.0002 --plot
    uv run python scripts/bot_micro.py live --symbol DOGEUSDT --fee 0.001 --minutes 10
    uv run python scripts/bot_micro.py replay sessions_v5/<dossier>        # rejeu hors connexion, identique
    uv run python scripts/bot_micro.py replay sessions_v5/<dossier> --latency 300 --fee 0.001   # autre hypothèse
    uv run python scripts/bot_micro.py replay sessions_v5/<dossier> --policy v5b --wait 30      # autre bot
    uv run python scripts/bot_micro.py replay sessions_v5/<dossier> --size-fills --notional 500 # ordres plus gros

Exécutions : un ordre n'est exécuté que quand le volume échangé au-delà de la file devant lui couvre toute sa
taille (size_aware_fills, activé pour toute nouvelle session ; --size-fills pour les sessions plus anciennes).
    uv run python scripts/bot_micro.py figure sessions_v5/<dossier>

Chaque exécution s'affiche dès qu'elle a lieu. Aucun ordre réel n'est envoyé, aucune clé n'est utilisée.
Session enregistrée événement par événement : events.csv (carnet + transactions), fills.csv, meta.json,
status.csv (une ligne par seconde), session.png.
"""
import argparse
import asyncio
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from finance_project.live.micro import MicroConfig, read_events, replay_events, run_live, stream_urls

POLICIES = ("v5", "v5b")


def policy_options(policy: str, wait: float | None) -> dict:
    """Réglages propres à chaque version : v5b active les règles de priorité dans la file."""
    if policy == "v5":
        return {"max_wait_s": None, "improve_one_side": False}
    return {"max_wait_s": 60.0 if wait is None else wait, "improve_one_side": True}

STATUS_FIELDS = ["t", "mid", "bid_quote", "ask_quote", "best_bid", "best_ask", "imbalance", "q", "pnl", "pnl_liq", "fills"]
TAKER_FEE = {"spot": 0.001, "futures": 0.0005}     # frais preneur standard (sortie immédiate du stock)


def p(x) -> str:
    return "—" if x is None else (f"{x:,.2f}".replace(",", " ") if abs(x) >= 100 else f"{x:.6g}")


def fill_line(f: dict, unit: str) -> str:
    t = time.strftime("%H:%M:%S", time.localtime(f["ts_ms"] / 1000)) + f".{f['ts_ms'] % 1000:03d}"
    arrow = "▲ ACHAT " if f["side"] == "achat" else "▼ VENTE "
    return (f"  ⚡ {t}  {arrow} {p(f['price'])} × {f['size']:.6g} {unit}  | attente {f['wait_ms'] / 1000:5.1f} s"
            f" | stock {f['q']:+.6g} | PnL {f['pnl']:+.4f} USDT")


def status(tr, t: int) -> dict:
    b, qt = tr.book, tr.quotes()
    return {"t": t, "mid": tr.mid, "bid_quote": qt["bid"], "ask_quote": qt["ask"], "best_bid": b["bid"],
            "best_ask": b["ask"], "imbalance": round(tr.imbalance(), 4), "q": tr.q, "pnl": round(tr.pnl(), 6),
            "pnl_liq": round(tr.pnl_liquidation(), 6),
            "fills": len(tr.fills)}


def status_line(s: dict) -> str:
    def side(q, best):
        if q is None:
            return "   retiré    "
        tag = "=meilleur" if abs(q - best) < 1e-15 + 1e-9 * abs(best) else ("+1 tick " if q != best else "")
        return f"{p(q):>11s} {tag}"
    return (f"[{s['t']:>4}s] mid {p(s['mid']):>11s} | achat {side(s['bid_quote'], s['best_bid'])} | vente "
            f"{side(s['ask_quote'], s['best_ask'])} | déséq. {s['imbalance']:.2f} | stock {s['q']:+.6g} | "
            f"PnL {s['pnl']:+.4f} (réel si tout revendu {s['pnl_liq']:+.4f}) USDT | {s['fills']} exéc.")


class LivePlot:
    def __init__(self, title):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig, self.ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
        self.fig.suptitle(title)
        self.rows, self.fills, self.t0 = [], [], None

    def add(self, s, new_fills):
        self.rows.append(s)
        self.fills += new_fills
        draw(self.ax, self.rows, self.fills, self.t0_ms)
        self.plt.pause(0.001)


def draw(ax, rows, fills, t0_ms):
    for a in ax:
        a.cla()
    t = [r["t"] for r in rows]
    nan = lambda v: np.nan if v in (None, "") else float(v)
    ax[0].plot(t, [float(r["best_bid"]) for r in rows], color="#9ab", lw=.8, label="meilleur achat du marché")
    ax[0].plot(t, [float(r["best_ask"]) for r in rows], color="#dba", lw=.8, label="meilleure vente du marché")
    ax[0].step(t, [nan(r["bid_quote"]) for r in rows], where="post", color="#2f6fd6", lw=1.4, label="notre achat")
    ax[0].step(t, [nan(r["ask_quote"]) for r in rows], where="post", color="#d9480f", lw=1.4, label="notre vente")
    fb = [((f["ts_ms"] - t0_ms) / 1000, f["price"]) for f in fills if f["side"] == "achat"]
    fa = [((f["ts_ms"] - t0_ms) / 1000, f["price"]) for f in fills if f["side"] == "vente"]
    if fb:
        ax[0].plot(*zip(*fb), "^", color="#2f6fd6", ms=9, mec="k", mew=.6, label=f"achats exécutés ({len(fb)})")
    if fa:
        ax[0].plot(*zip(*fa), "v", color="#d9480f", ms=9, mec="k", mew=.6, label=f"ventes exécutées ({len(fa)})")
    ax[0].legend(loc="upper left", fontsize=7, ncol=3)
    ax[0].set_ylabel("Prix (USDT)")
    ax[1].fill_between(t, [float(r["q"]) for r in rows], step="post", color="#888", alpha=.5)
    ax[1].axhline(0, color="k", lw=.5)
    ax[1].set_ylabel("Stock")
    ax[2].plot(t, [float(r["pnl"]) for r in rows], color="#2b8a3e", label="stock au mid")
    if rows and rows[0].get("pnl_liq") not in (None, ""):
        ax[2].plot(t, [float(r["pnl_liq"]) for r in rows], color="#c92a2a", lw=1, label="réel si tout revendu")
        ax[2].legend(loc="upper left", fontsize=7)
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set_ylabel("PnL fictif (USDT)")
    ax[2].set_xlabel("Secondes")


def figure(folder: Path):
    from matplotlib.figure import Figure
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with open(folder / "status.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fills = []
    if (folder / "fills.csv").exists() and (folder / "fills.csv").stat().st_size:
        with open(folder / "fills.csv", encoding="utf-8") as f:
            fills = [{**r, "ts_ms": int(r["ts_ms"]), "price": float(r["price"])} for r in csv.DictReader(f)]
    fig = Figure(figsize=(11, 7.5))
    ax = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    draw(ax, rows, fills, meta["t0_ms"])
    src = "Binance" if "binance" in meta["source"] else "FLUX SIMULÉ (test)"
    fig.suptitle(f"Bot {meta.get('policy', 'v5')} en direct sur {src} {meta['symbol']} ({meta['market']}), argent fictif — "
                 f"{len(fills)} exécutions, PnL final {float(rows[-1]['pnl']):+.3f} USDT (frais {meta['config']['fee'] * 1e4:g} bp)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / "session.png", dpi=130)
    print(f"Figure : {folder / 'session.png'}")


def exchange_tick(symbol: str, market: str) -> float:
    import urllib.request
    from finance_project.live.paper import ssl_context
    hosts = ["https://fapi.binance.com/fapi/v1"] if market == "futures" else \
        ["https://api.binance.com/api/v3", "https://data-api.binance.vision/api/v3"]
    for h in hosts:
        try:
            with urllib.request.urlopen(f"{h}/exchangeInfo?symbol={symbol}", context=ssl_context(), timeout=10) as r:
                info = json.load(r)
            sym = next((s for s in info["symbols"] if s["symbol"] == symbol), None)
            if sym is None:
                close = [s["symbol"] for s in info["symbols"] if s["symbol"].endswith(symbol)]
                hint = f" Essayer : --symbol {close[0]}." if close else ""
                raise SystemExit(f"{symbol} n'existe pas sur le marché « {market} » de Binance.{hint}"
                                 f" (Contrats à terme : les petites cryptos sont cotées par 1 000, ex. 1000PEPEUSDT.)")
            return float(next(f["tickSize"] for f in sym["filters"] if f["filterType"] == "PRICE_FILTER"))
        except SystemExit:
            raise
        except Exception as e:
            print(f"[tick] {h} : {type(e).__name__} {str(e)[:100]}")
    raise SystemExit(f"Impossible de lire le tick de {symbol} ({market}).")


def write_status(folder: Path, rows: list[dict]):
    with open(folder / "status.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, STATUS_FIELDS)
        w.writeheader()
        w.writerows(rows)


def summary(tr, unit: str) -> str:
    f = tr.fills
    if not f:
        return "Aucune exécution."
    buys, sells = sum(x["side"] == "achat" for x in f), sum(x["side"] == "vente" for x in f)
    wait = np.mean([x["wait_ms"] for x in f]) / 1000
    return (f"{len(f)} exécutions ({buys} achats, {sells} ventes), attente moyenne dans la file {wait:.1f} s, "
            f"stock final {tr.q:+.6g} {unit}, PnL fictif {tr.pnl():+.4f} USDT "
            f"(réel si tout revendu : {tr.pnl_liquidation():+.4f} USDT).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--symbol", default="DOGEUSDT")
    lv.add_argument("--market", default="spot", choices=["spot", "futures"])
    lv.add_argument("--minutes", type=float, default=10)
    lv.add_argument("--notional", type=float, default=50.0, help="taille d'un ordre en USDT")
    lv.add_argument("--fee", type=float, default=None, help="frais maker (défaut : 0,001 comptant, 0,0002 futures)")
    lv.add_argument("--latency", type=int, default=100, help="latence en ms (ordre et annulation)")
    lv.add_argument("--taker-fee", type=float, default=None,
                    help="frais preneur pour le PnL « réel si tout revendu » (défaut : 0,001 comptant, 0,0005 futures)")
    lv.add_argument("--policy", default="v5b", choices=POLICIES)
    lv.add_argument("--wait", type=float, default=None, help="v5b : attente maximale estimée dans la file, en s (60)")
    lv.add_argument("--plot", action="store_true")
    lv.add_argument("--url", default=None, help="flux websocket de test (scripts/fake_binance.py)")
    lv.add_argument("--out", default="sessions_v5")
    rp = sub.add_parser("replay")
    rp.add_argument("folder")
    rp.add_argument("--fee", type=float, default=None)
    rp.add_argument("--latency", type=int, default=None)
    rp.add_argument("--policy", default=None, choices=POLICIES, help="rejouer avec un autre bot que celui de la session")
    rp.add_argument("--wait", type=float, default=None)
    rp.add_argument("--notional", type=float, default=None, help="rejouer avec des ordres d'une autre taille, en USDT")
    rp.add_argument("--size-fills", action="store_true",
                    help="règle d'exécution qui tient compte de la taille (défaut des sessions récentes)")
    rp.add_argument("--quiet", action="store_true")
    fg = sub.add_parser("figure")
    fg.add_argument("folder")
    a = ap.parse_args()

    if a.cmd == "live":
        sym = a.symbol.upper()
        fee = a.fee if a.fee is not None else (0.0002 if a.market == "futures" else 0.001)
        tick = 0.01 if a.url else exchange_tick(sym, a.market)
        taker = a.taker_fee if a.taker_fee is not None else TAKER_FEE[a.market]
        cfg = MicroConfig(tick=tick, fee=fee, latency_ms=a.latency, taker_fee=taker, size_aware_fills=True,
                          **policy_options(a.policy, a.wait))
        groups = [[a.url]] if a.url else stream_urls(sym, a.market)
        folder = Path(a.out) / f"{time.strftime('%Y%m%d-%H%M%S')}_{a.policy}_{a.market}_{sym}"
        t0 = int(time.time() * 1000)
        meta = {"policy": a.policy, "symbol": sym, "market": a.market, "source": " + ".join(g[0] for g in groups), "t0_ms": t0,
                "debut": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "argent": "fictif, aucun ordre envoyé",
                "notional_usdt": a.notional}
        unit = sym[:-4]
        print(f"Session : {folder}\n{sym} ({a.market}) · tick {tick:g} · ordres de {a.notional:g} USDT · frais maker "
              f"{fee * 1e4:g} bp · latence {a.latency} ms · {a.policy} · {a.minutes:g} min. Ctrl+C pour arrêter.")
        rows, plot = [], (LivePlot(f"Bot {a.policy} en direct — {sym} ({a.market}), argent fictif") if a.plot else None)
        if plot:
            plot.t0_ms = t0
        seen = [0]

        def on_fill(f):
            print(fill_line(f, unit), flush=True)

        def on_second(tr, sec):
            if tr.book is None:
                return
            s = status(tr, sec)
            rows.append(s)
            print(status_line(s), flush=True)
            if plot:
                plot.add(s, tr.fills[seen[0]:])
                seen[0] = len(tr.fills)

        try:
            tr = asyncio.run(run_live(cfg, folder, meta, groups, int(a.minutes * 60), a.notional, on_fill, on_second))
        except KeyboardInterrupt:
            print("\nArrêt manuel : session partielle enregistrée.")
            tr = None
        write_status(folder, rows)
        m = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if tr is not None:
            m.update({"executions": len(tr.fills), "pnl_final": tr.pnl(), "pnl_final_liquide": tr.pnl_liquidation(), "fin": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
            print("\n" + summary(tr, unit))
        (folder / "meta.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        figure(folder)
        if plot:
            plot.plt.ioff()
            plot.plt.show()

    elif a.cmd == "replay":
        folder = Path(a.folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        conf = dict(meta["config"])
        if a.fee is not None:
            conf["fee"] = a.fee
        if a.latency is not None:
            conf["latency_ms"] = a.latency
        conf.setdefault("taker_fee", TAKER_FEE.get(meta.get("market", "spot"), 0.001))   # sessions plus anciennes
        if a.size_fills:
            conf["size_aware_fills"] = True
        if a.notional is not None:
            conf["size"] = conf["size"] * a.notional / meta.get("notional_usdt", 50.0)
        if a.policy is not None or a.wait is not None:
            conf.update(policy_options(a.policy or meta.get("policy", "v5"), a.wait))
        unit = meta["symbol"][:-4]
        tr = replay_events(folder, MicroConfig(**conf), on_fill=None if a.quiet else (lambda f: print(fill_line(f, unit))))
        print("\nRejeu : " + summary(tr, unit))
        if (a.fee is None and a.latency is None and a.policy is None and a.wait is None and not a.size_fills
                and a.notional is None and "pnl_final" in meta):
            print("Identique à la session en direct :", "oui" if abs(tr.pnl() - meta["pnl_final"]) < 1e-9
                  and len(tr.fills) == meta["executions"] else "NON")
    else:
        figure(Path(a.folder))


if __name__ == "__main__":
    main()
