"""P4-04 — Le bot en direct sur Binance avec 10 000 USDT fictifs (aucun ordre réel, aucune clé).

Usage :
    uv run python scripts/paper_live.py live                       # v3, 1 min de chauffe + 10 min de cotation
    uv run python scripts/paper_live.py live --plot                # + fenêtre graphique en direct
    uv run python scripts/paper_live.py live --minutes 2 --policy v1
    uv run python scripts/paper_live.py replay sessions/<dossier> --speed 20 --plot     # hors connexion
    uv run python scripts/paper_live.py replay sessions/<dossier> --policy v1           # autre bot, même marché
    uv run python scripts/paper_live.py figure sessions/<dossier>                       # figure pour l'oral

Une session est enregistrée dans sessions/AAAAMMJJ-HHMMSS_<bot>/ : market.csv, trades.csv, bot.csv, meta.json.
"""
import argparse
import asyncio
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from finance_project.live.paper import PaperConfig, load_policy, replay, run_live, stream_urls


def _p(x: float) -> str:
    """Prix lisible : 2 décimales au-dessus de 1, sinon 4 chiffres significatifs (PEPE : 3.575e-06)."""
    return f"{x:>10,.2f}" if abs(x) >= 1 else f"{x:>10.4g}"


def fmt(row, book) -> str:
    def px(p, lvl):
        if p in (None, ""):
            return "      —      "
        lv = f"{float(lvl):.1f}" if isinstance(lvl, float) and not float(lvl).is_integer() else f"{int(float(lvl))}"
        return f"{_p(float(p))} ({lv})".replace(",", " ")
    return (f"[{row['t']:>4}s] {row['phase']:<8} mid {_p(row['mid'])} | achat {px(row['bid_px'], row['bid_level'])}"
            f"  vente {px(row['ask_px'], row['ask_level'])} | stock {row['q']:+.6g} | PnL {row['pnl']:+8.3f} USDT"
            f" | {row['n_trades']} exécutions" + ("  ◀ achat exécuté" if row["bid_fill"] else "")
            + ("  ◀ vente exécutée" if row["ask_fill"] else "")).replace(",", " ")


def _collect(d: dict, row) -> None:
    d["t"].append(row["t"]); d["mid"].append(row["mid"]); d["q"].append(row["q"] * 1000); d["pnl"].append(row["pnl"])
    prev_bid = d["bid"][-1] if d["bid"] else np.nan
    prev_ask = d["ask"][-1] if d["ask"] else np.nan
    d["bid"].append(np.nan if row["bid_px"] in (None, "") else float(row["bid_px"]))
    d["ask"].append(np.nan if row["ask_px"] in (None, "") else float(row["ask_px"]))
    if row["bid_fill"]:
        d["fb"].append((row["t"], prev_bid))     # exécutée au prix affiché pendant la seconde écoulée
    if row["ask_fill"]:
        d["fa"].append((row["t"], prev_ask))


def _draw(axes, d: dict) -> None:
    a1, a2, a3 = axes
    for ax in axes:
        ax.cla()
    a1.plot(d["t"], d["mid"], color="k", lw=1, label="mid Binance")
    a1.step(d["t"], d["bid"], where="post", color="#2f6fd6", lw=.9, label="notre prix d'achat")
    a1.step(d["t"], d["ask"], where="post", color="#d9480f", lw=.9, label="notre prix de vente")
    if d["fb"]:
        a1.plot(*zip(*d["fb"]), "^", color="#2f6fd6", ms=6, label="achat exécuté")
    if d["fa"]:
        a1.plot(*zip(*d["fa"]), "v", color="#d9480f", ms=6, label="vente exécutée")
    a1.legend(loc="upper left", fontsize=7, ncol=3)
    a1.set_ylabel("Prix (USDT)")
    a2.fill_between(d["t"], d["q"], step="post", color="#888", alpha=.5)
    a2.axhline(20, color="r", ls="--", lw=.7)
    a2.axhline(-20, color="r", ls="--", lw=.7)
    a2.set_ylabel("Stock (×0,001 BTC)")
    a3.plot(d["t"], d["pnl"], color="#2b8a3e")
    a3.axhline(0, color="k", lw=.6)
    a3.set_ylabel("PnL fictif (USDT)")
    a3.set_xlabel("Secondes depuis le début de la session")


def _new_data():
    return {k: [] for k in ("t", "mid", "bid", "ask", "q", "pnl", "fb", "fa")}


class LivePlot:
    """Fenêtre matplotlib mise à jour toutes les 2 secondes : prix et cotations, stock, PnL fictif."""

    def __init__(self, title: str):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig, self.axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
        self.fig.suptitle(title)
        self.d = _new_data()

    def __call__(self, row, book):
        _collect(self.d, row)
        if row["t"] % 2 == 0:
            _draw(self.axes, self.d)
            self.plt.pause(0.001)


def session_figure(folder: Path, out: Path | None = None) -> Path:
    from matplotlib.figure import Figure   # pas de fenêtre : fonctionne aussi après une session --plot
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with open(folder / "bot.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    d = _new_data()
    for r in rows:
        _collect(d, {"t": int(r["t"]), "mid": float(r["mid"]), "q": float(r["q"]), "pnl": float(r["pnl"]),
                     "bid_px": r["bid_px"], "ask_px": r["ask_px"],
                     "bid_fill": int(r["bid_fill"]), "ask_fill": int(r["ask_fill"])})
    fig = Figure(figsize=(11, 7.5))
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    _draw(axes, d)
    where = (f"en direct sur Binance {meta.get('symbol', 'BTCUSDT')}" if "binance" in meta.get("source", "")
             else "sur un FLUX SIMULÉ (test, pas Binance)")
    fig.suptitle(f"Bot {meta['policy']} {where}, argent fictif — PnL final "
                 f"{float(rows[-1]['pnl']):+.2f} USDT, {rows[-1]['n_trades']} exécutions", fontsize=10.5)
    fig.tight_layout()
    out = out or folder / "session.png"
    fig.savefig(out, dpi=130)
    print(f"Figure : {out}")
    return out


def exchange_tick(symbol: str) -> float:
    """Pas de cotation de la paire, lu dans exchangeInfo (API publique, sans clé)."""
    import urllib.request
    from finance_project.live.paper import ssl_context
    for host in ("https://api.binance.com", "https://data-api.binance.vision"):
        try:
            with urllib.request.urlopen(f"{host}/api/v3/exchangeInfo?symbol={symbol}", context=ssl_context(), timeout=10) as r:
                info = json.load(r)
            f = next(f for f in info["symbols"][0]["filters"] if f["filterType"] == "PRICE_FILTER")
            return float(f["tickSize"])
        except Exception as e:
            print(f"[tick] {host} : {type(e).__name__} {str(e)[:100]}")
    raise SystemExit(f"Impossible de lire le tick de {symbol} chez Binance.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live", help="direct sur Binance (flux public), argent fictif")
    lv.add_argument("--policy", default="v3", choices=["v4", "v3", "v3b", "v2", "v1", "symetrique"])
    lv.add_argument("--minutes", type=float, default=10)
    lv.add_argument("--warmup", type=int, default=60, help="secondes de chauffe (mesure de σ)")
    lv.add_argument("--fee", type=float, default=0.0)
    lv.add_argument("--plot", action="store_true")
    lv.add_argument("--url", default=None, help="adresse websocket (par défaut : Binance)")
    lv.add_argument("--symbol", default="BTCUSDT", help="paire Binance, ex. PEPEUSDT (voir scripts/choisir_actif.py)")
    lv.add_argument("--notional", type=float, default=None,
                    help="taille d'ordre en USDT (défaut : 0,001 BTC pour BTCUSDT, sinon 50 USDT)")
    lv.add_argument("--fill", default=None, choices=["touche", "file", "traverse"],
                    help="règle d'exécution (défaut : touche pour BTCUSDT, file d'attente sinon)")
    lv.add_argument("--out", default="sessions")
    rp = sub.add_parser("replay", help="rejouer une session enregistrée, hors connexion")
    rp.add_argument("folder")
    rp.add_argument("--policy", default=None, help="par défaut : celle de la session")
    rp.add_argument("--speed", type=float, default=0, help="0 = instantané ; 20 = 20× le temps réel")
    rp.add_argument("--plot", action="store_true")
    rp.add_argument("--quiet", action="store_true")
    fg = sub.add_parser("figure", help="figure de la session (prix, cotations, stock, PnL)")
    fg.add_argument("folder")
    a = p.parse_args()

    if a.cmd == "live":
        policy, cont = load_policy(a.policy)
        sym = a.symbol.upper()
        btc = sym == "BTCUSDT"
        tick = 0.01 if (btc or a.url) else exchange_tick(sym)
        fill = a.fill or ("touche" if btc else "file")
        notional = a.notional if a.notional else (None if btc else 50.0)
        # hors BTC : plancher de volatilité à l'échelle de l'actif ; les annulations font avancer la file
        extra = {} if btc else {"min_sigma": tick / 2, "queue_cancels": True}
        cfg = PaperConfig(duration_s=int(a.minutes * 60), warmup_s=a.warmup, fee=a.fee, exchange_tick=tick,
                          fill_rule=fill, **extra)
        urls = [a.url] if a.url else stream_urls(sym)
        stamp = time.strftime('%Y%m%d-%H%M%S')
        folder = Path(a.out) / (f"{stamp}_{a.policy}" if btc else f"{stamp}_{a.policy}_{sym}")
        meta = {"policy": a.policy, "symbol": sym, "source": urls[0],
                "debut": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "argent": "fictif, aucun ordre envoyé"}
        src = f"Binance {sym}" if "binance" in urls[0] else "flux simulé (test)"
        plot = LivePlot(f"Bot {a.policy} en direct — {src}, 10 000 USDT fictifs") if a.plot else None

        def show(row, book):
            print(fmt(row, book), flush=True)
            if plot:
                plot(row, book)

        print(f"Session : {folder}\nChauffe {a.warmup} s (mesure de la volatilité), puis {a.minutes:g} min de cotation. Ctrl+C pour arrêter.")
        try:
            print(f"Actif {sym} · tick {tick:g} · règle d'exécution « {fill} »"
                  + (f" · ordres de {notional:g} USDT" if notional else " · ordres de 0,001 BTC"))
            tr = asyncio.run(run_live(policy, cont, cfg, folder, meta, urls=urls, on_row=show, notional=notional))
            print(f"\nFin. σ mesuré {tr.sigma:.6g} USDT/√s, unité de cotation {cfg.grid_ratio * tr.sigma:.6g} USDT. "
                  f"PnL fictif {tr.rows[-1]['pnl']:+.3f} USDT, {tr.n_trades} exécutions, stock {tr.q:+.6g} {sym[:-4]}.")
            m = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            m.update({"sigma_mesure": tr.sigma, "pnl_final": tr.rows[-1]["pnl"], "executions": tr.n_trades,
                      "fin": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
            (folder / "meta.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
            session_figure(folder)
        except KeyboardInterrupt:
            print(f"\nArrêt manuel. Session partielle enregistrée dans {folder} (rejouable).")

    elif a.cmd == "replay":
        folder = Path(a.folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        name = a.policy or meta["policy"]
        policy, cont = load_policy(name)
        plot = LivePlot(f"Rejeu : bot {name} sur la session du {meta['debut']}") if a.plot else None

        def show(row, book):
            if not a.quiet:
                print(fmt(row, book))
            if plot:
                plot(row, book)

        out = folder / ("bot.csv" if name == meta["policy"] else f"replay_{name}.csv")
        if name == meta["policy"]:
            out = folder / "replay_check.csv"
        tr = replay(folder, policy, cont, out=out, speed=a.speed, on_row=show)
        print(f"\nRejeu {name} : PnL fictif {tr.rows[-1]['pnl']:+.3f} USDT, {tr.n_trades} exécutions "
              f"(σ {tr.sigma:.3f}). Détail : {out}")
        if name == meta["policy"]:
            same = (folder / "bot.csv").read_text(encoding="utf-8") == out.read_text(encoding="utf-8")
            print("Identique à la session en direct :", "oui" if same else "NON")
        if plot:
            plot.plt.ioff(); plot.plt.show()

    else:
        session_figure(Path(a.folder))


if __name__ == "__main__":
    main()
