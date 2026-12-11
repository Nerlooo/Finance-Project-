"""P3-02 — Bot v3 : PPO, φ réglé sur la validation, marchés variés ; variante v3b à actions continues.

Usage (dans l'ordre) :
    uv run python scripts/train_v3.py sweep --phi 2     (puis --phi 5 et --phi 10 ; graine 0)
    uv run python scripts/train_v3.py train --seed 1    (puis --seed 2 ; utilise le φ retenu)
    uv run python scripts/train_v3.py v3b               (actions continues, φ retenu, graine 0)
    uv run python scripts/train_v3.py report            (choix de φ, tests, robustesse, figures)

Choix de φ : meilleur Sharpe moyen sur les 100 graines de VALIDATION en marchés variés
(la récompense dépend de φ, elle ne permet pas de comparer des φ différents).
Les tests se font sur les 100 graines de test, dans deux conditions :
    - marché de référence (σ = 1, k = 1, φ = 5 pour la récompense) : comparable à v1 et v2 ;
    - marchés variés (σ ∈ [0,5 ; 2], k ∈ [0,6 ; 1,6], tirés par graine) : robustesse.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from finance_project.agents import dqn as dqn_agent
from finance_project.agents import ppo as ppo_agent
from finance_project.agents.qlearning import QTablePolicy
from finance_project.env.mm_env import ACTIONS, MarketMakingEnv
from finance_project.env.mm_env import set_default_market

set_default_market("provisoire")  # D25 : cette version a été entraînée et mesurée sur le simulateur provisoire
from finance_project.eval.evaluate import evaluate, load_seeds

OUT, OUT_B = Path("models/v3"), Path("models/v3b")
PHIS = (2.0, 5.0, 10.0)
KEYS = ("pnl_mean", "pnl_std", "pnl_ci95", "sharpe_mean", "q_abs_mean", "q_abs_max_mean", "reward_mean", "trades_mean")


def _fit(cfg, seed, d: Path, name: str):
    torch.set_num_threads(1)
    d.mkdir(parents=True, exist_ok=True)
    model, hist = ppo_agent.train(cfg, seed, tb_log="runs", run_name=name, best_path=d / "model.zip")
    model.save(d / "model_final.zip")
    model = ppo_agent.load(d / "model.zip")
    val = evaluate(model, MarketMakingEnv(**cfg.env_kwargs()), load_seeds("validation"))
    hist["validation_100_varies"] = {k: val[k] for k in ("reward_mean", "pnl_mean", "sharpe_mean", "q_abs_mean")}
    hist["phi"], hist["seed"] = cfg.phi, seed
    (d / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"{name} graine {seed} φ={cfg.phi} : validation {hist['validation_100_varies']}")


def chosen_phi() -> float:
    res = {phi: json.loads((OUT / f"phi{phi:g}" / "history.json").read_text()) for phi in PHIS}
    return max(PHIS, key=lambda p: res[p]["validation_100_varies"]["sharpe_mean"])


def seed_dir(seed: int) -> Path:
    """La graine 0 du φ retenu est celle du balayage ; les graines 1 et 2 sont dans seed1/, seed2/."""
    return OUT / f"phi{chosen_phi():g}" if seed == 0 else OUT / f"seed{seed}"


def cmd_sweep(phi: float):
    _fit(ppo_agent.PPOConfig(phi=phi), 0, OUT / f"phi{phi:g}", f"v3_phi{phi:g}")


def cmd_train(seed: int):
    _fit(ppo_agent.PPOConfig(phi=chosen_phi()), seed, OUT / f"seed{seed}", "v3")


def cmd_v3b():
    _fit(ppo_agent.PPOConfig(phi=chosen_phi(), continuous_actions=True), 0, OUT_B, "v3b")


def _eval_both(policy, name, out_dir=None):
    ref = evaluate(policy, MarketMakingEnv(continuous_actions=getattr(policy, "_continuous", False)),
                   out_dir=out_dir, name=name)
    var = evaluate(policy, MarketMakingEnv(randomize=ppo_agent.RANDOMIZE,
                                           continuous_actions=getattr(policy, "_continuous", False)))
    return {"reference": {k: ref[k] for k in KEYS}, "marches_varies": {k: var[k] for k in KEYS}}


class _Cont:
    """Marque un modèle à actions continues pour construire l'environnement adapté."""
    def __init__(self, m):
        self.m, self._continuous = m, True

    def predict(self, obs, deterministic=True):
        return self.m.predict(obs, deterministic=deterministic)


def plot_curves(hists: dict, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label, h in hists.items():
        ax.plot(np.array(h["steps"]) / 1000, h["val_reward"], "o-", ms=3, label=label)
        ax.plot(h["best_step"] / 1000, h["best_val_reward"], "k*", ms=10)
    ax.plot([], [], "k*", ms=9, label="point retenu (meilleure validation)")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("Pas d'entraînement (milliers)")
    ax.set_ylabel("Récompense par épisode (validation, marchés variés)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_policy(model, path):
    grid = dqn_agent.policy_grid(model)
    skew = np.array([[np.nan if ACTIONS[a][0] is None else ACTIONS[a][0] - ACTIONS[a][1] for a in row]
                     for row in grid], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.imshow(skew, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto", origin="lower",
              extent=[-0.05, 1.05, -1.05, 1.05])
    for i, q in enumerate(np.linspace(-1, 1, grid.shape[0])):
        for j, t in enumerate(np.linspace(0, 1, grid.shape[1])):
            if i % 2 == 0 and j % 2 == 0:
                b, k = ACTIONS[grid[i, j]]
                ax.text(t, q, "rien" if b is None else f"{b},{k}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Temps restant (fraction de la séance)")
    ax.set_ylabel("Stock q / q_max")
    ax.set_title("v3 : long → vente serrée (rouge), court → achat serré (bleu)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_robustness(table: dict, path: Path):
    names = list(table)
    ref = [table[n]["reference"]["sharpe_mean"] for n in names]
    var = [table[n]["marches_varies"]["sharpe_mean"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, ref, 0.4, color="#5b8def", label="Marché de référence (σ = 1, k = 1)")
    ax.bar(x + 0.2, var, 0.4, color="#f2a93b", label="Marchés variés (σ, k tirés par graine)")
    ax.set_xticks(x, names)
    ax.set_ylabel("Sharpe moyen (100 graines de test)")
    ax.set_title("Robustesse : Sharpe sur le marché de référence et sur des marchés variés")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_report():
    phi = chosen_phi()
    sweep = {f"φ = {p:g}": json.loads((OUT / f"phi{p:g}" / "history.json").read_text()) for p in PHIS}
    seeds = load_seeds("train_runs")
    hists = {s: json.loads((seed_dir(s) / "history.json").read_text()) for s in seeds}

    # tests de chaque graine
    per_seed = {s: _eval_both(ppo_agent.load(seed_dir(s) / "model.zip"), f"v3 PPO, graine {s}",
                              out_dir=seed_dir(s)) for s in seeds}
    best = max(seeds, key=lambda s: hists[s]["validation_100_varies"]["sharpe_mean"])  # choix sur la validation
    shutil.copy(seed_dir(best) / "model.zip", OUT / "model.zip")
    v3 = ppo_agent.load(OUT / "model.zip")
    res_v3 = _eval_both(v3, f"v3 PPO (φ = {phi:g}, graine {best})", out_dir=OUT)

    # v3b
    v3b = _Cont(ppo_agent.load(OUT_B / "model.zip"))
    res_v3b = _eval_both(v3b, f"v3b PPO actions continues (φ = {phi:g})", out_dir=OUT_B)

    # comparaison de robustesse avec v1 et v2 (mêmes graines de test)
    table = {"aléatoire": None, "v1": QTablePolicy.load("models/v1/q_table.npy"),
             "v2": dqn_agent.load("models/v2/model.zip")}
    from finance_project.eval.evaluate import RandomPolicy
    table["aléatoire"] = RandomPolicy()
    rob = {n: _eval_both(p, n) for n, p in table.items()}
    rob["v3"], rob["v3b"] = res_v3, res_v3b

    ppo_agent.save_config(ppo_agent.PPOConfig(phi=phi), OUT / "config.yaml",
                          extra={"phi_essayes": list(PHIS), "phi_retenu": phi,
                                 "critere_phi": "meilleur Sharpe moyen, 100 graines de validation, marchés variés",
                                 "graines_entrainement": seeds, "graine_retenue": best})
    ppo_agent.save_config(ppo_agent.PPOConfig(phi=phi, continuous_actions=True), OUT_B / "config.yaml")
    plot_curves(sweep, OUT / "phi_sweep.png", "v3 : récompense de validation selon φ (graine 0)")
    plot_curves({f"graine {s}": hists[s] for s in seeds}, OUT / "learning_curve.png",
                f"v3 PPO (φ = {phi:g}) : 3 graines d'entraînement")
    plot_curves({"v3b": json.loads((OUT_B / "history.json").read_text())}, OUT_B / "learning_curve.png",
                "v3b PPO actions continues")
    plot_policy(v3, OUT / "policy_map.png")
    plot_robustness(rob, OUT / "robustesse.png")

    summary = {
        "phi_retenu": phi,
        "balayage_phi_validation": {k: v["validation_100_varies"] for k, v in sweep.items()},
        "graine_retenue": best,
        "par_graine": per_seed,
        "moyenne_3_graines": {cond: {k: float(np.mean([per_seed[s][cond][k] for s in seeds]))
                                     for k in KEYS if k != "pnl_ci95"} for cond in ("reference", "marches_varies")},
        "ecart_type_3_graines": {cond: {k: float(np.std([per_seed[s][cond][k] for s in seeds], ddof=1))
                                        for k in KEYS if k != "pnl_ci95"} for cond in ("reference", "marches_varies")},
        "robustesse": rob,
    }
    (OUT / "seeds_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                            encoding="utf-8")
    print(json.dumps({"phi": phi, "graine": best, "moyenne": summary["moyenne_3_graines"],
                      "ecart": summary["ecart_type_3_graines"],
                      "robustesse_sharpe": {n: (r["reference"]["sharpe_mean"], r["marches_varies"]["sharpe_mean"])
                                            for n, r in rob.items()}}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sweep").add_argument("--phi", type=float, required=True)
    sub.add_parser("train").add_argument("--seed", type=int, required=True)
    sub.add_parser("v3b")
    sub.add_parser("report")
    a = p.parse_args()
    {"sweep": lambda: cmd_sweep(a.phi), "train": lambda: cmd_train(a.seed),
     "v3b": cmd_v3b, "report": cmd_report}[a.cmd]()
