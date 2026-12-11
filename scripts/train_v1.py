"""P2-02 — Entraîne le bot v1 (Q-learning tabulaire), l'évalue et range tout dans models/v1/.

Usage :
    uv run python scripts/train_v1.py                    # simulateur provisoire -> models/v1/ (version d'origine)
    uv run python scripts/train_v1.py --marche calibre   # marché calibré sur Binance -> models/v1_calibre/
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finance_project.agents.qlearning import (ACTIONS_LABELS, N_T, N_V, Q_LABELS, T_LABELS, V_LABELS,
                                              QConfig, QTablePolicy, discretize, save_config, train)
from finance_project.env.mm_env import MarketMakingEnv, set_default_market
from finance_project.eval.evaluate import evaluate, load_seeds

OUT = Path("models/v1")


def plot_learning(hist, cfg, path):
    r = np.array(hist["episode_reward"])
    nb = len(r) // cfg.block
    blocks = r[: nb * cfg.block].reshape(nb, cfg.block).mean(axis=1)
    x = (np.arange(nb) + 1) * cfg.block
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x, blocks, color="#5b8def", label=f"Entraînement (moyenne par bloc de {cfg.block} épisodes)")
    ax.plot(hist["val_episode"], hist["val_reward"], "o-", color="#d9480f", ms=3,
            label="Validation, politique gloutonne (20 graines)")
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(r)) + 1, hist["epsilon"], color="#999", lw=.8, ls="--")
    ax2.set_ylabel("ε (exploration)", color="#777")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("Épisode")
    ax.set_ylabel("Récompense par épisode")
    ax.set_title("v1 Q-learning : la récompense monte pendant que l'exploration baisse, puis se stabilise")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_policy(q, visits, path):
    """Carte de la politique : action choisie selon le stock et le temps restant.
    Couleur = asymétrie (niveau bid − niveau ask) : rouge = pousse à vendre, bleu = pousse à acheter.
    Cases visitées moins de 1 % du temps : en blanc (peu fiables)."""
    from finance_project.env.mm_env import ACTIONS
    share = visits / max(1, visits.sum())
    fig, axes = plt.subplots(1, N_V, figsize=(10.5, 4), sharey=True)
    for iv, ax in enumerate(axes):
        skew = np.full((len(Q_LABELS), N_T), np.nan)
        for iq in range(len(Q_LABELS)):
            for it in range(N_T):
                s = (iq * N_T + it) * N_V + iv
                a = int(np.argmax(q[s]))
                b, k = ACTIONS[a]
                rare = share[s] < 0.01
                if b is not None and not rare:
                    skew[iq, it] = b - k
                ax.text(it, iq, ACTIONS_LABELS[a] + ("\npeu visité" if rare else ""), ha="center",
                        va="center", fontsize=8.5, color="#888" if rare else "k")
        ax.imshow(skew, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_xticks(range(N_T), [T_LABELS[i] for i in range(N_T)])
        ax.set_yticks(range(len(Q_LABELS)), Q_LABELS)
        ax.set_title(f"Marché {V_LABELS[iv]}")
        ax.set_xlabel("Temps restant")
    axes[0].set_ylabel("Stock")
    fig.suptitle("v1 : long → prix de vente serré (rouge) ; court → prix d'achat serré (bleu)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Entraîne et évalue le bot v1 (Q-learning tabulaire).")
    p.add_argument("--marche", choices=("provisoire", "calibre"), default="provisoire",
                   help="provisoire : version d'origine (models/v1/) ; calibre : réentraînement (models/v1_calibre/)")
    a = p.parse_args()
    global OUT
    set_default_market(a.marche)  # D25
    if a.marche == "calibre":
        OUT = Path("models/v1_calibre")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = QConfig(run_seed=load_seeds("train_runs")[0])
    env = MarketMakingEnv()
    q, hist = train(env, cfg)

    QTablePolicy(q).save(OUT / "q_table.npy")
    save_config(cfg, env, OUT / "config.yaml")
    plot_learning(hist, cfg, OUT / "learning_curve.png")
    plot_policy(q, hist["visits"], OUT / "policy_map.png")
    np.save(OUT / "visits.npy", hist["visits"])

    m = evaluate(QTablePolicy(q), MarketMakingEnv(), out_dir=OUT, name="v1 Q-learning" + (" (marché calibré)" if a.marche == "calibre" else ""))
    print(json.dumps({k: m[k] for k in ("pnl_mean", "pnl_ci95", "sharpe_mean", "q_abs_mean",
                                        "q_abs_max_mean", "fill_rate", "reward_mean")}, indent=2))


if __name__ == "__main__":
    main()
