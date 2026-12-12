"""P4-01 et P4-02 — Tableau final, figures de comparaison et explication des décisions de v3.

    uv run python scripts/figures_finales.py            # tout (environ 5 min)
    uv run python scripts/figures_finales.py --sans-gif # sans l'animation

Écrit models/final/synthese.json et les figures figures/p4-01_*.png, figures/p4-01_v0_v3.gif,
figures/politique_v3.png, figures/p4-02_permutation.png. Lu par notebooks/04_resultats.ipynb.
Tout est mesuré sur le simulateur provisoire, où v1 à v4 ont été entraînés, avec les 100 graines de test.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from finance_project.agents import baselines, ppo
from finance_project.agents.qlearning import QConfig, QTablePolicy, train as q_train
from finance_project.env.mm_env import ACTIONS, OBS_NAMES, MarketMakingEnv
from finance_project.eval.evaluate import evaluate, load_seeds
from finance_project.eval.plots import animate, plot_episode, run_trace
from finance_project.sim.stub import StubMarketSim

OUT = Path("models/final")
FIG = Path("figures")
KEYS = ("pnl_mean", "pnl_ci95", "pnl_std", "sharpe_mean", "q_abs_mean", "q_abs_max_mean", "trades_mean", "reward_mean")
REGISTRE = [  # (clé, nom affiché, dossier, dispersion entre graines)
    ("aleatoire", "Aléatoire (contrôle)", "aleatoire", None),
    ("v0_naif1", "v0 naïf ±1", "v0/naif_1", None),
    ("v0_naif2", "v0 naïf ±2", "v0/naif_2", None),
    ("v0_as", "v0 Avellaneda-Stoikov", "v0/avellaneda_stoikov", None),
    ("v1", "v1 Q-learning", "v1", "v1"),
    ("v2", "v2 DQN", "v2", "v2"),
    ("v3", "v3 PPO", "v3", "v3"),
    ("v3b", "v3b PPO continu", "v3b", None),
]
GAMMA_AS = 0.001


def env_prov(**kw):
    return MarketMakingEnv(sim=StubMarketSim(), **kw)


def seeds_spread(folder):
    """Moyenne ± écart type entre graines d'entraînement (formats de seeds_summary.json de chaque version)."""
    p = Path("models", folder, "seeds_summary.json")
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    moy, ec = s.get("moyenne_3_graines"), s.get("ecart_type_3_graines")
    if moy is None:
        return None
    if "reference" in moy:                      # v3 : sous « reference »
        moy, ec = moy["reference"], ec["reference"]
    return {"sharpe": [moy["sharpe_mean"], ec["sharpe_mean"]], "pnl": [moy["pnl_mean"], ec["pnl_mean"]]}


# ------------------------------------------------------------------ P4-01
def final_table():
    rows = {}
    for key, label, folder, spread in REGISTRE:
        m = json.loads(Path("models", folder, "metrics.json").read_text(encoding="utf-8"))
        rows[key] = {"label": label, **{k: m[k] for k in KEYS}, "graines": seeds_spread(spread) if spread else None}
    # v4 : mesuré sur le provisoire (« ancien ») dans models/v4/evals, entraîné sur le simulateur adverse
    m = json.loads(Path("models/v4/evals/v4__ancien.json").read_text(encoding="utf-8"))
    rows["v4"] = {"label": "v4 PPO adverse", **{k: m.get(k) for k in KEYS}, "graines": None,
                  "note": "entraîné sur le simulateur adverse ; Sharpe 3,49 sur ce simulateur"}
    return rows


def v1_history():
    """v1 n'enregistrait pas sa courbe : on la refait (même graine, même table Q au bit près) et on la range."""
    p = Path("models/v1/history.json")
    if p.exists():
        return json.loads(p.read_text())
    cfg = QConfig(run_seed=load_seeds("train_runs")[0])      # comme scripts/train_v1.py
    q, h = q_train(env_prov(), cfg, verbose=False)
    if not np.array_equal(q, np.load("models/v1/q_table.npy")):
        raise RuntimeError("la table Q réentraînée diffère de models/v1/q_table.npy")
    out = {"steps": [e * 1000 for e in h["val_episode"]], "val_reward": [float(x) for x in h["val_reward"]],
           "note": "récompense gloutonne sur les graines 1000-1019, φ = 5 ; 1 épisode = 1 000 pas"}
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def plot_curves(path):
    h1 = v1_history()
    v2 = {s: json.loads(Path(f"models/v2/seed{s}/history.json").read_text()) for s in (0, 1, 2)}
    v3 = {0: json.loads(Path("models/v3/phi10/history.json").read_text()),
          1: json.loads(Path("models/v3/seed1/history.json").read_text()),
          2: json.loads(Path("models/v3/seed2/history.json").read_text())}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].plot(np.array(h1["steps"]) / 1e6, h1["val_reward"], color="#1c7ed6")
    ax[0].set_title("v1 Q-learning : stable après ≈ 1 M pas")
    ax[0].set_xlabel("millions de pas")
    for s, h in v2.items():
        ax[1].plot(np.array(h["steps"]) / 1e3, h["val_reward"], label=f"graine {s}")
    ax[1].set_title("v2 DQN : converge vite, mais bruité")
    for s, h in v3.items():
        ax[2].plot(np.array(h["steps"]) / 1e3, h["val_reward"], label=f"graine {s}")
    ax[2].set_title("v3 PPO (φ = 10, marchés variés) : très bruité")
    for a in ax[1:]:
        a.set_xlabel("milliers de pas"); a.legend(fontsize=8)
    for a in ax:
        a.set_ylabel("récompense de validation"); a.axhline(0, color="0.7", lw=.6)
    fig.suptitle("Courbes d'apprentissage : v1 lent mais stable, réseaux rapides mais dépendants de la graine", y=1.02)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def frontier(rows, path):
    """PnL moyen contre stock moyen : Avellaneda-Stoikov pour 13 γ, v3 pour φ = 2, 5, 10, et chaque version."""
    seeds = load_seeds("test")
    asp = []
    for g in baselines.GAMMA_GRID:
        e = env_prov()
        m = evaluate(baselines.AvellanedaStoikov(e, g), e, seeds)
        asp.append({"gamma": float(g), "pnl": m["pnl_mean"], "q": m["q_abs_mean"], "sharpe": m["sharpe_mean"]})
    v3phi = []
    for phi in (2, 5, 10):
        p = Path(f"models/v3/phi{phi}/model.zip")
        if p.exists():
            m = evaluate(ppo.load(p), env_prov(), seeds)
            v3phi.append({"phi": phi, "pnl": m["pnl_mean"], "q": m["q_abs_mean"], "sharpe": m["sharpe_mean"]})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([p["q"] for p in asp], [p["pnl"] for p in asp], "-", color="0.55", label="Avellaneda-Stoikov, 13 valeurs de γ")
    ax.plot([p["q"] for p in v3phi], [p["pnl"] for p in v3phi], "D--", color="#e8590c", label="v3 PPO, φ = 2, 5, 10 (graine 0)")
    for p in v3phi:
        ax.annotate(f"φ={p['phi']}", (p["q"], p["pnl"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    for k in ("v0_naif2", "v1", "v2", "v3", "v3b", "v4"):
        ax.plot(rows[k]["q_abs_mean"], rows[k]["pnl_mean"], "o", ms=7, label=rows[k]["label"])
    ax.set_xlabel("stock moyen |q| (BTC)"); ax.set_ylabel("PnL moyen par séance (USDT)")
    ax.set_title("Frontière PnL / stock : réduire le stock coûte peu de PnL,\net Avellaneda-Stoikov domine les agents")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return {"avellaneda_stoikov": asp, "v3_phi": v3phi}


def animation(gif: bool, seed: int = 10000, steps: int = 300):
    e0, e3 = env_prov(), env_prov()
    traces = [(f"v0 Avellaneda-Stoikov (γ = {GAMMA_AS:g})", run_trace(baselines.AvellanedaStoikov(e0, GAMMA_AS), e0, seed, steps)),
              ("v3 PPO", run_trace(ppo.load("models/v3/model.zip"), e3, seed, steps))]
    titre = f"v0 contre v3, même séance (graine {seed}) : les deux gardent un petit stock"
    plot_episode(traces, FIG / "p4-01_v0_v3.png", titre)
    if gif:
        animate(traces, FIG / "p4-01_v0_v3.gif", titre)
    return {n: {"executions": int(t["buy"].sum() + t["sell"].sum()), "stock_max_ordres": float(abs(t["q"]).max()),
                "pnl_final": float(t["pnl"][-1])} for n, t in traces}


# ------------------------------------------------------------------ P4-02
def skew_grid(policy_levels, n_q=21, n_t=11):
    """Décalage niveau bid − niveau ask sur la grille (stock, temps restant), autres variables à 0.
    > 0 : achat plus loin que vente, donc pousse à vendre ; NaN : ne cote pas."""
    qs, ts = np.linspace(-1, 1, n_q), np.linspace(0, 1, n_t)
    g = np.full((n_q, n_t), np.nan)
    for i, q in enumerate(qs):
        for j, t in enumerate(ts):
            b, a = policy_levels(np.array([q, t, 0, 0, 0], np.float32))
            if b is not None:
                g[i, j] = b - a
    return qs, ts, g


def explain_v3():
    model = ppo.load("models/v3/model.zip")
    e = env_prov()
    e.reset(seed=0)
    asf = baselines.AvellanedaStoikov(e, GAMMA_AS)
    v3_levels = lambda o: ACTIONS[int(model.predict(o, deterministic=True)[0])]
    qs, ts, g3 = skew_grid(v3_levels)
    _, _, gas = skew_grid(asf.levels)
    both = ~np.isnan(g3) & ~np.isnan(gas)
    same_sign = float(np.mean(np.sign(g3[both]) == np.sign(gas[both])))
    same = float(np.mean(g3[both] == gas[both]))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for a, g, t in ((ax[0], g3, "v3 PPO (appris)"), (ax[1], gas, f"Avellaneda-Stoikov (formule, γ = {GAMMA_AS:g})")):
        im = a.imshow(g, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto", origin="lower",
                      extent=[-0.05, 1.05, -1.05, 1.05])
        a.set_title(t); a.set_xlabel("temps restant (fraction de la séance)")
    ax[0].set_ylabel("stock q / q_max")
    fig.colorbar(im, ax=ax, fraction=.03, label="niveau bid − niveau ask (rouge : pousse à vendre)")
    fig.suptitle(f"v3 a appris la logique du prix de réservation : même sens de décalage que la formule "
                 f"dans {100 * same_sign:.0f} % des cases", y=1.0)
    fig.savefig(FIG / "politique_v3.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # importance par permutation sur la valeur prédite V(s) et sur l'action choisie
    states = []
    for sd in load_seeds("test")[:20]:
        o, _ = e.reset(seed=sd)
        done = False
        while not done:
            states.append(o)
            o, _, te, tr, _ = e.step(int(model.predict(o, deterministic=True)[0]))
            done = te or tr
    X = np.array(states, np.float32)
    with torch.no_grad():
        val = lambda A: model.policy.predict_values(torch.as_tensor(A)).numpy().ravel()
        v0, a0 = val(X), model.predict(X, deterministic=True)[0]
    rng = np.random.default_rng(0)
    imp = {}
    for i, name in enumerate(OBS_NAMES):
        dv, da = [], []
        for _ in range(5):
            Xp = X.copy()
            Xp[:, i] = rng.permutation(Xp[:, i])
            with torch.no_grad():
                dv.append(float(np.mean((val(Xp) - v0) ** 2) / np.var(v0)))
            da.append(float(np.mean(model.predict(Xp, deterministic=True)[0] != a0)))
        imp[name] = {"valeur": [float(np.mean(dv)), float(np.std(dv))], "action": [float(np.mean(da)), float(np.std(da))]}
    labels = {"q_norm": "stock", "time_left": "temps restant", "vol_rel": "volatilité", "imbalance": "déséquilibre", "trend": "tendance"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    names = list(imp)
    for a, k, t in ((ax[0], "valeur", "valeur prédite V(s) : erreur / variance"),
                    (ax[1], "action", "part des actions qui changent")):
        a.barh([labels[n] for n in names], [imp[n][k][0] for n in names], xerr=[imp[n][k][1] for n in names], color="#4c6ef5")
        a.invert_yaxis(); a.set_title(t)
    fig.suptitle("La valeur prédite dépend surtout du stock, mais les actions réagissent aussi à la tendance\n"
                 "et au déséquilibre, qui ne prédisent rien dans ce simulateur : sensibilité à du bruit", y=1.06)
    fig.tight_layout(); fig.savefig(FIG / "p4-02_permutation.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return {"accord_sens": same_sign, "accord_exact": same, "cases_comparees": int(both.sum()),
            "importance": imp, "etats": int(len(X))}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sans-gif", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = final_table()
    plot_curves(FIG / "p4-01_courbes.png")
    res = {"tableau": rows, "frontiere": frontier(rows, FIG / "p4-01_frontiere.png"),
           "animation_v0_v3": animation(not a.sans_gif), "explication_v3": explain_v3()}
    (OUT / "synthese.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    ex = res["explication_v3"]
    print("accord de sens v3 / A-S :", round(ex["accord_sens"], 3), "| exact :", round(ex["accord_exact"], 3))
    for n, d in ex["importance"].items():
        print(f"  {n:10s} valeur {d['valeur'][0]:.3f}  action {d['action'][0]:.3f}")
    print(json.dumps(res["animation_v0_v3"], ensure_ascii=False))


if __name__ == "__main__":
    main()
