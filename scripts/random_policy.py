"""P1-03, étape 5 : 10 épisodes avec une politique aléatoire.

Attendu : la politique aléatoire PERD de l'argent (frais + stock non maîtrisé).
Usage : uv run python scripts/random_policy.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finance_project.env.mm_env import MarketMakingEnv

SEEDS = range(10)


def run_episode(env, seed):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    pnl, q, rew, done = [0.0], [0.0], 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(env.action_space.sample())
        pnl.append(info["pnl"]); q.append(info["q"]); rew += r
        done = term or trunc
    return np.array(pnl), np.array(q), rew, info.get("breached", False), info


def main():
    env = MarketMakingEnv()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    finals = []
    for s in SEEDS:
        pnl, q, rew, breached, info = run_episode(env, s)
        finals.append(pnl[-1])
        ax1.plot(pnl, lw=1)
        ax2.plot(q * 1000, lw=1)  # en millièmes de BTC = nombre d'ordres
        print(f"graine {s}: PnL final {pnl[-1]:+8.3f} USDT | récompense {rew:+8.3f} | "
              f"{len(pnl)-1:4d} pas | |q| max {np.abs(q).max():.3f} BTC"
              + f" | {info['n_trades']} transactions"
              + ("  (limite franchie)" if breached else ""))
    finals = np.array(finals)
    print(f"\nPnL moyen {finals.mean():+.3f} USDT, écart type {finals.std(ddof=1):.3f}")

    ax1.axhline(0, color="k", lw=.6); ax1.set_ylabel("PnL (USDT)")
    ax1.set_title("Politique aléatoire, 10 épisodes : elle perd de l'argent, comme attendu")
    lim = env.q_max * 1000
    for y in (lim, -lim):
        ax2.axhline(y, color="r", ls="--", lw=.8)
    ax2.set_ylabel("Stock (×0,001 BTC)"); ax2.set_xlabel("Pas (s)")
    fig.tight_layout()
    import os; os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/p1-03_politique_aleatoire.png", dpi=130)


if __name__ == "__main__":
    main()
