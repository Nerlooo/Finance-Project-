"""P3-01 — Bot v2 : DQN sur l'état continu, 3 graines d'entraînement de 300 000 pas.

Usage :
    uv run python scripts/train_v2.py train --seed 0     (une graine ; lancer 0, 1 et 2, en parallèle si possible)
    uv run python scripts/train_v2.py report             (rassemble les 3 graines dans models/v2/)
    uv run tensorboard --logdir runs                     (suivi de l'entraînement)

Réglages retenus (config.yaml) : choisis sur les graines de validation, 150 000 pas, graine 0 ;
voir models/v2/notes.md.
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

from finance_project.agents.dqn import DQNConfig, load, policy_grid, save_config, train
from finance_project.env.mm_env import ACTIONS, MarketMakingEnv
from finance_project.env.mm_env import set_default_market

set_default_market("provisoire")  # D25 : cette version a été entraînée et mesurée sur le simulateur provisoire
from finance_project.eval.evaluate import evaluate, load_seeds

OUT = Path("models/v2")


def cmd_train(seed: int):
    torch.set_num_threads(1)
    cfg = DQNConfig()
    d = OUT / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    model, hist = train(cfg, seed, tb_log="runs", run_name="v2", best_path=d / "model.zip")
    model.save(d / "model_final.zip")   # gardé pour comparaison ; la version retenue est model.zip
    model = load(d / "model.zip")       # meilleur point selon la validation
    val = evaluate(model, MarketMakingEnv(), load_seeds("validation"))
    hist["validation_100"] = {k: val[k] for k in ("reward_mean", "pnl_mean", "sharpe_mean", "q_abs_mean")}
    (d / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    evaluate(model, MarketMakingEnv(), out_dir=d, name=f"v2 DQN, graine {seed}")
    print(f"graine {seed} : validation {hist['validation_100']}")


def plot_curves(hists, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for seed, h in hists.items():
        ax.plot(np.array(h["steps"]) / 1000, h["val_reward"], "o-", ms=3, label=f"graine {seed}")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("Pas d'entraînement (milliers)")
    ax.set_ylabel("Récompense par épisode (validation, 30 graines)")
    for seed, h in hists.items():
        ax.plot(h["best_step"] / 1000, h["best_val_reward"], "k*", ms=11)
    ax.plot([], [], "k*", ms=9, label="point retenu (meilleure validation)")
    ax.set_title("v2 DQN : la validation monte puis devient instable ; on garde le meilleur point")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_policy(model, path):
    grid = policy_grid(model)
    skew = np.array([[np.nan if ACTIONS[a][0] is None else ACTIONS[a][0] - ACTIONS[a][1] for a in row]
                     for row in grid], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.imshow(skew, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto", origin="lower",
              extent=[-0.05, 1.05, -1.05, 1.05])
    for i, q in enumerate(np.linspace(-1, 1, grid.shape[0])):
        if i % 2 == 0:
            for j, t in enumerate(np.linspace(0, 1, grid.shape[1])):
                if j % 2 == 0:
                    b, k = ACTIONS[grid[i, j]]
                    ax.text(t, q, "rien" if b is None else f"{b},{k}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Temps restant (fraction de la séance)")
    ax.set_ylabel("Stock q / q_max")
    ax.set_title("v2 : long → vente serrée (rouge), court → achat serré (bleu)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_report():
    seeds = load_seeds("train_runs")
    hists = {s: json.loads((OUT / f"seed{s}" / "history.json").read_text()) for s in seeds}
    tests = {s: json.loads((OUT / f"seed{s}" / "metrics.json").read_text()) for s in seeds}

    # version retenue : meilleure récompense sur la VALIDATION (jamais choisie sur le test)
    best = max(seeds, key=lambda s: hists[s]["validation_100"]["reward_mean"])
    shutil.copy(OUT / f"seed{best}" / "model.zip", OUT / "model.zip")
    model = load(OUT / "model.zip")
    evaluate(model, MarketMakingEnv(), out_dir=OUT, name=f"v2 DQN (graine {best})")
    save_config(DQNConfig(), OUT / "config.yaml",
                extra={"graines_entrainement": seeds, "graine_retenue": best,
                       "critere_choix": "meilleure récompense moyenne sur les 100 graines de validation"})
    plot_curves(hists, OUT / "learning_curve.png")
    plot_policy(model, OUT / "policy_map.png")

    keys = ["pnl_mean", "pnl_ci95", "sharpe_mean", "q_abs_mean", "q_abs_max_mean", "reward_mean"]
    summary = {"graine_retenue": best,
               "par_graine": {s: {k: tests[s][k] for k in keys} for s in seeds},
               "moyenne_3_graines": {k: float(np.mean([tests[s][k] for s in seeds])) for k in keys if k != "pnl_ci95"},
               "ecart_type_3_graines": {k: float(np.std([tests[s][k] for s in seeds], ddof=1)) for k in keys if k != "pnl_ci95"}}
    (OUT / "seeds_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    sub.add_parser("report")
    a = p.parse_args()
    cmd_train(a.seed) if a.cmd == "train" else cmd_report()
