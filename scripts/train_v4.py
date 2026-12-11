"""v4 — PPO entraîné dans le simulateur avec sélection adverse (sim/adverse.py).

Une seule chose change par rapport à v3 : le simulateur. Mêmes réglages PPO, φ = 10, marchés variés,
3 graines, meilleur point de validation.

Usage :
    uv run python scripts/train_v4.py train --seed 0      (puis 1 et 2, en parallèle si possible)
    uv run python scripts/train_v4.py select              (graine retenue : meilleur Sharpe de validation)
    uv run python scripts/train_v4.py jobs                (liste des évaluations ; chacune :)
    uv run python scripts/train_v4.py eval --policy v4 --cond adverse
    uv run python scripts/train_v4.py report              (rassemble les évaluations, figures)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from finance_project.agents import dqn as dqn_agent
from finance_project.agents import ppo as ppo_agent
from finance_project.agents.qlearning import QTablePolicy
from finance_project.env.mm_env import ACTIONS, MarketMakingEnv
from finance_project.env.mm_env import set_default_market

set_default_market("provisoire")  # D25 : cette version a été entraînée et mesurée sur le simulateur provisoire
from finance_project.eval.evaluate import RandomPolicy, evaluate, load_seeds
from finance_project.sim.adverse import AdverseMarketSim

OUT = Path("models/v4")
PHI = 10.0
KEYS = ("pnl_mean", "pnl_std", "pnl_ci95", "sharpe_mean", "q_abs_mean", "q_abs_max_mean", "reward_mean", "trades_mean")


def cfg() -> ppo_agent.PPOConfig:
    return ppo_agent.PPOConfig(phi=PHI, adverse=True)


def flow_rule(o):
    """Règle écrite à la main qui lit le flux : flux acheteur -> ne pas vendre serré, et inversement ;
    puis décale selon le stock. Référence pour juger v4."""
    b, a = 2, 2
    if o[3] > 0.4:
        b, a = 1, 3
    elif o[3] < -0.4:
        b, a = 3, 1
    if o[0] > .3:
        a = max(1, a - 1)
    if o[0] < -.3:
        b = max(1, b - 1)
    return ACTIONS.index((b, a))


def conditions():
    return {
        "adverse": lambda: MarketMakingEnv(sim=AdverseMarketSim()),
        "adverse_varies": lambda: MarketMakingEnv(sim=AdverseMarketSim(), randomize=ppo_agent.RANDOMIZE),
        "ancien": lambda: MarketMakingEnv(),
    }


def gain_per_fill(policy, make_env, seeds) -> float:
    env, g = make_env(), []
    for s in seeds:
        o, _ = env.reset(seed=s)
        done = False
        while not done:
            m0, t = env.sim.mid, env.sim.tick
            a = policy.predict(o, deterministic=True)[0] if hasattr(policy, "predict") else policy(o)
            o, _, done, _, i = env.step(a)
            if i["bid_fill"]:
                g.append(env.sim.mid - (m0 - i["bid"] * t))
            if i["ask_fill"]:
                g.append((m0 + i["ask"] * t) - env.sim.mid)
    return float(np.mean(g)) if g else 0.0


def cmd_train(seed: int):
    torch.set_num_threads(1)
    d = OUT / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    c = cfg()
    model, hist = ppo_agent.train(c, seed, tb_log="runs", run_name="v4", best_path=d / "model.zip")
    model.save(d / "model_final.zip")
    model = ppo_agent.load(d / "model.zip")
    val = evaluate(model, MarketMakingEnv(**c.env_kwargs()), load_seeds("validation"))
    hist["validation_100_varies"] = {k: val[k] for k in ("reward_mean", "pnl_mean", "sharpe_mean", "q_abs_mean")}
    (d / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"v4 graine {seed} : validation {hist['validation_100_varies']}")


def plot_policy(model, path):
    """Action selon le stock (lignes) et le flux d'ordres (colonnes), à mi-séance."""
    from matplotlib.figure import Figure
    qs, imb = np.linspace(-1, 1, 21), np.linspace(-0.95, 0.95, 21)
    obs = np.array([[q, 0.5, 0, i, 0] for q in qs for i in imb], dtype=np.float32)
    act = np.asarray(model.predict(obs, deterministic=True)[0]).reshape(len(qs), len(imb))
    skew = np.array([[np.nan if ACTIONS[a][0] is None else ACTIONS[a][0] - ACTIONS[a][1] for a in r] for r in act], float)
    fig = Figure(figsize=(6.8, 4.8))
    ax = fig.subplots()
    ax.imshow(skew, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto", origin="lower", extent=[-1.05, 1.05, -1.05, 1.05])
    for i, q in enumerate(qs):
        for j, x in enumerate(imb):
            if i % 2 == 0 and j % 2 == 0:
                b, k = ACTIONS[act[i, j]]
                ax.text(x, q, "rien" if b is None else f"{b},{k}", ha="center", va="center", fontsize=6.5)
    ax.set_xlabel("Flux d'ordres (déséquilibre) : vendeur ← → acheteur")
    ax.set_ylabel("Stock q / q_max")
    ax.set_title("v4 : rouge = pousse à vendre, bleu = pousse à acheter", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_compare(table: dict, path: Path):
    from matplotlib.figure import Figure
    names = list(table)
    x = np.arange(len(names))
    fig = Figure(figsize=(9.5, 4))
    ax = fig.subplots()
    w = 0.27
    for k, (cond, label, color) in enumerate((("ancien", "ancien simulateur", "#bbb"),
                                              ("adverse", "simulateur adverse", "#5b8def"),
                                              ("adverse_varies", "adverse + marchés variés", "#f2a93b"))):
        ax.bar(x + (k - 1) * w, [table[n][cond]["sharpe_mean"] for n in names], w, color=color, label=label)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("Sharpe moyen (100 graines de test)")
    ax.set_title("Avec la sélection adverse, seuls les bots qui lisent le flux d'ordres restent rentables", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


POLICY_NAMES = ["aléatoire", "v1", "v2", "v3", "règle flux", "v4"]
SLUG = {"aléatoire": "aleatoire", "règle flux": "regle_flux"}
OLD_METRICS = {"aléatoire": "models/aleatoire", "v1": "models/v1", "v2": "models/v2", "v3": "models/v3"}


def _policy(name):
    if name == "aléatoire":
        return RandomPolicy()
    if name == "v1":
        return QTablePolicy.load("models/v1/q_table.npy")
    if name == "v2":
        return dqn_agent.load("models/v2/model.zip")
    if name == "v3":
        return ppo_agent.load("models/v3/model.zip")
    if name == "règle flux":
        return flow_rule
    return ppo_agent.load(OUT / "model.zip")


def jobs() -> list[tuple[str, str]]:
    """Évaluations nécessaires (chacune = 100 graines de test, quelques minutes)."""
    out = [(n, "adverse") for n in POLICY_NAMES]
    out += [(n, "adverse_varies") for n in ("v3", "règle flux", "v4")]
    out += [(n, "ancien") for n in ("règle flux", "v4")]
    return out


def cmd_eval(name: str, cond: str):
    """Une évaluation, enregistrée dans models/v4/evals/ (relançable, parallélisable)."""
    torch.set_num_threads(1)
    pol, mk = _policy(name), conditions()[cond]
    out_dir = OUT if (name == "v4" and cond == "adverse") else None
    r = evaluate(pol, mk(), out_dir=out_dir, name="v4 PPO, simulateur adverse")
    res = {k: r[k] for k in KEYS}
    if cond == "adverse":
        res["gain_par_execution"] = gain_per_fill(pol, mk, load_seeds("test")[:20])
    d = OUT / "evals"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{SLUG.get(name, name)}__{cond}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(name, cond, round(res["sharpe_mean"], 2))


def cmd_select():
    seeds = load_seeds("train_runs")
    hists = {s: json.loads((OUT / f"seed{s}" / "history.json").read_text()) for s in seeds}
    best = max(seeds, key=lambda s: hists[s]["validation_100_varies"]["sharpe_mean"])
    shutil.copy(OUT / f"seed{best}" / "model.zip", OUT / "model.zip")
    (OUT / "graine_retenue.txt").write_text(str(best), encoding="utf-8")
    print("graine retenue", best)


def cmd_report():
    seeds = load_seeds("train_runs")
    hists = {s: json.loads((OUT / f"seed{s}" / "history.json").read_text()) for s in seeds}
    best = int((OUT / "graine_retenue.txt").read_text())
    table = {}
    for n in POLICY_NAMES:
        table[n] = {}
        for c in ("adverse", "adverse_varies", "ancien"):
            f = OUT / "evals" / f"{SLUG.get(n, n)}__{c}.json"
            if f.exists():
                table[n][c] = json.loads(f.read_text())
            elif c == "ancien" and n in OLD_METRICS:   # déjà mesuré sur les mêmes 100 graines de test
                m = json.loads((Path(OLD_METRICS[n]) / "metrics.json").read_text())
                table[n][c] = {k: m[k] for k in KEYS}
        table[n]["gain_par_execution_adverse"] = table[n]["adverse"].get("gain_par_execution")
    per_seed = {s: json.loads((OUT / f"seed{s}" / "metrics.json").read_text()) for s in seeds}  # condition adverse
    mean = {k: float(np.mean([per_seed[s][k] for s in seeds])) for k in KEYS if k != "pnl_ci95"}
    sd = {k: float(np.std([per_seed[s][k] for s in seeds], ddof=1)) for k in KEYS if k != "pnl_ci95"}

    ppo_agent.save_config(cfg(), OUT / "config.yaml", extra={"graines_entrainement": seeds, "graine_retenue": best,
                                                             "critere": "meilleur Sharpe de validation (adverse, marchés variés)"})
    import sys
    sys.path.insert(0, "scripts")
    from train_v3 import plot_curves
    plot_curves({f"graine {s}": hists[s] for s in seeds}, OUT / "learning_curve.png", "v4 PPO, simulateur adverse : 3 graines")
    plot_policy(ppo_agent.load(OUT / "model.zip"), OUT / "policy_map.png")
    plot_compare({n: {c: table[n].get(c, {"sharpe_mean": np.nan}) for c in ("ancien", "adverse", "adverse_varies")}
                  for n in POLICY_NAMES}, OUT / "comparaison.png")
    summary = {"graine_retenue": best, "adverse_par_graine": {s: {k: per_seed[s][k] for k in KEYS} for s in seeds},
               "adverse_moyenne_3_graines": mean, "adverse_ecart_type_3_graines": sd, "comparaison": table}
    (OUT / "seeds_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    for n, r in table.items():
        print(f"{n:11s} " + " | ".join(f"{c} sh {r[c]['sharpe_mean']:+.2f} pnl {r[c]['pnl_mean']:+.3f} q {r[c]['q_abs_mean']:.4f}"
                                       for c in ("ancien", "adverse", "adverse_varies") if c in r)
              + (f" | gain/exéc {r['gain_par_execution_adverse']:+.3f}" if r["gain_par_execution_adverse"] is not None else ""))
    print("v4 adverse, 3 graines : Sharpe", round(mean["sharpe_mean"], 2), "±", round(sd["sharpe_mean"], 2),
          "| PnL", round(mean["pnl_mean"], 3), "±", round(sd["pnl_mean"], 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").add_argument("--seed", type=int, required=True)
    sub.add_parser("select")
    e = sub.add_parser("eval")
    e.add_argument("--policy", required=True)
    e.add_argument("--cond", required=True, choices=["adverse", "adverse_varies", "ancien"])
    sub.add_parser("jobs")
    sub.add_parser("report")
    a = p.parse_args()
    if a.cmd == "train":
        cmd_train(a.seed)
    elif a.cmd == "select":
        cmd_select()
    elif a.cmd == "eval":
        cmd_eval(a.policy, a.cond)
    elif a.cmd == "jobs":
        for n, c in jobs():
            print(f"{n}\t{c}")
    else:
        cmd_report()
