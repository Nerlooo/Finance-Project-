"""P4-04 — Analyse d'une session en direct : rejoue plusieurs bots sur le MÊME marché réel et décompose leur PnL.

    uv run python scripts/analyse_session.py sessions/<dossier>            # v4, v3, v1, v2, v3b, symétrique
    uv run python scripts/analyse_session.py sessions/<dossier> --sim      # + même mesure dans le simulateur

Décomposition (exacte, aux arrondis près) : PnL = Σ exécutions (prix d'exécution vs mid juste après) + Σ q·Δmid
    - « gain par exécution » : (mid à la fin de la seconde d'exécution − prix payé) pour un achat, l'inverse
      pour une vente, en USDT par BTC. Positif : on a gagné l'écart. Négatif : le prix a traversé notre
      cotation et a continué contre nous = SÉLECTION ADVERSE.
    - « PnL du stock » : variation de valeur du stock porté (q × Δmid), pari directionnel, gestion du risque.
Écrit analyse.md et analyse.png dans le dossier de session.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from finance_project.live.paper import load_policy, replay

POLICIES = ["v4", "v3", "v1", "v2", "v3b", "symetrique"]
LABELS = {"symetrique": "symétrique (2,2)"}


def decompose(rows: list[dict], size: float) -> dict:
    per_fill, inv = [], 0.0
    for i in range(1, len(rows)):
        r, p = rows[i], rows[i - 1]
        inv += float(p["q"]) * (float(r["mid"]) - float(p["mid"]))
        for side, sign in (("bid", 1), ("ask", -1)):
            if int(r[f"{side}_fill"]):
                per_fill.append(sign * (float(r["mid"]) - float(p[f"{side}_px"])))
    q = np.array([float(r["q"]) for r in rows])
    return {"pnl": float(rows[-1]["pnl"]), "executions": int(rows[-1]["n_trades"]),
            "gain_par_execution": float(np.mean(per_fill)) if per_fill else 0.0,
            "part_executions": float(np.sum(per_fill) * size), "part_stock": float(inv),
            "stock_moyen_signe": float(q.mean()), "stock_abs_moyen": float(np.abs(q).mean())}


def sim_gain_per_fill(n_episodes: int = 20) -> float:
    """Même mesure dans le simulateur d'entraînement (v3) : sans sélection adverse, elle est positive."""
    from finance_project.agents import ppo
    from finance_project.env.mm_env import MarketMakingEnv
    from finance_project.sim.stub import StubMarketSim
    # D25 : v3 a été entraîné sur le simulateur provisoire, on le mesure là
    m, env, out = ppo.load("models/v3/model.zip"), MarketMakingEnv(sim=StubMarketSim()), []
    for s in range(10000, 10000 + n_episodes):
        o, _ = env.reset(seed=s)
        done = False
        while not done:
            mid0, tick = env.sim.mid, env.sim.tick
            o, _, done, _, i = env.step(int(m.predict(o, deterministic=True)[0]))
            if i["bid_fill"]:
                out.append(env.sim.mid - (mid0 - i["bid"] * tick))
            if i["ask_fill"]:
                out.append((mid0 + i["ask"] * tick) - env.sim.mid)
    return float(np.mean(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--sim", action="store_true")
    a = p.parse_args()
    folder = Path(a.folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    size = meta["config"]["size"]
    res = {}
    for name in POLICIES:
        pol, cont = load_policy(name)
        out = folder / ("bot.csv" if name == meta["policy"] else f"replay_{name}.csv")
        if name != meta["policy"]:
            replay(folder, pol, cont, out=out)
        with open(out, encoding="utf-8") as f:
            res[name] = decompose(list(csv.DictReader(f)), size)
    with open(folder / "bot.csv", encoding="utf-8") as f:
        mids = np.array([float(r["mid"]) for r in csv.DictReader(f)])
    w = meta["config"]["warmup_s"]
    move = float(mids[-1] - mids[w])
    sim = sim_gain_per_fill() if a.sim else None

    lines = [f"# Analyse de la session {folder.name}", "",
             f"Source : {meta['source']} · début {meta['debut']} · σ mesuré pendant la chauffe "
             f"{meta.get('sigma_mesure', float('nan')):.2f} USDT/√s · mouvement du mid pendant la cotation "
             f"{move:+.2f} USDT · argent fictif.", "",
             "| Bot | PnL (USDT) | Exécutions | Gain par exécution (USDT/BTC, mid juste après) | Part exécutions | Part stock (q·Δmid) | Stock moyen signé (BTC) | \\|q\\| moyen (BTC) |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        lines.append(f"| {LABELS.get(n, n)} | {r['pnl']:+.3f} | {r['executions']} | {r['gain_par_execution']:+.2f} | "
                     f"{r['part_executions']:+.3f} | {r['part_stock']:+.3f} | {r['stock_moyen_signe']:+.4f} | {r['stock_abs_moyen']:.4f} |")
    if sim is not None:
        lines += ["", f"Même mesure dans le simulateur d'entraînement (v3, 20 épisodes de test) : gain par exécution "
                  f"**{sim:+.2f} USDT/BTC**. En simulation, une exécution arrive indépendamment du mouvement du prix ; "
                  "sur le vrai marché, on est exécuté quand le prix traverse notre cotation (sélection adverse)."]
    (folder / "analyse.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 4))
    ax1, ax2 = fig.subplots(1, 2)
    names = [LABELS.get(n, n) for n in res]
    x = np.arange(len(res))
    ax1.bar(x - 0.2, [r["part_executions"] for r in res.values()], 0.4, color="#5b8def", label="exécutions (écart − sélection adverse)")
    ax1.bar(x + 0.2, [r["part_stock"] for r in res.values()], 0.4, color="#f2a93b", label="stock porté (q·Δmid)")
    ax1.axhline(0, color="k", lw=.6)
    ax1.set_xticks(x, names, rotation=20, fontsize=8)
    ax1.set_ylabel("USDT")
    ax1.set_title("D'où vient le PnL fictif", fontsize=10)
    ax1.legend(fontsize=7)
    ax2.bar(x, [r["stock_abs_moyen"] * 1000 for r in res.values()], color="#888")
    ax2.set_xticks(x, names, rotation=20, fontsize=8)
    ax2.set_ylabel("|q| moyen (×0,001 BTC)")
    ax2.set_title("Stock porté en moyenne", fontsize=10)
    fig.suptitle(f"Session réelle {folder.name} : mêmes 10 minutes de marché, six bots", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(folder / "analyse.png", dpi=130)
    print(f"\nÉcrit : {folder / 'analyse.md'}, {folder / 'analyse.png'}")


if __name__ == "__main__":
    main()
