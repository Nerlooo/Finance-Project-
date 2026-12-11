"""P1-03, étape 5 : 10 épisodes avec une politique aléatoire.

Sans frais, la politique aléatoire gagne un peu d'écart mais porte un stock non maîtrisé.
Usage : uv run python scripts/random_policy.py [--provisoire] [--out figures/....png]
    par défaut : marché calibré (configs/market.yaml) -> figures/p1-03_politique_aleatoire_calibre.png
    --provisoire : simulateur provisoire sim/stub.py -> figures/p1-03_politique_aleatoire.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finance_project.env.mm_env import MarketMakingEnv
from finance_project.sim.stub import StubMarketSim

SEEDS = range(10)


def run_episode(env, seed):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    pnl, q, rew, done = [0.0], [0.0], 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(env.action_space.sample())
        pnl.append(info["pnl"]); q.append(info["q"]); rew += r
        done = term or trunc
    return np.array(pnl), np.array(q), rew, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--provisoire", action="store_true", help="simulateur provisoire (stub.py)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    out = a.out or ("figures/p1-03_politique_aleatoire.png" if a.provisoire
                    else "figures/p1-03_politique_aleatoire_calibre.png")
    env = MarketMakingEnv(sim=StubMarketSim()) if a.provisoire else MarketMakingEnv()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    finals = []
    for s in SEEDS:
        pnl, q, rew, info = run_episode(env, s)
        finals.append(pnl[-1])
        ax1.plot(pnl, lw=1)
        ax2.plot(q * 1000, lw=1)  # en millièmes de BTC = nombre d'ordres
        print(f"graine {s}: PnL final {pnl[-1]:+8.3f} USDT | récompense {rew:+8.3f} | "
              f"{len(pnl)-1:4d} pas | |q| max {np.abs(q).max():.3f} BTC"
              + f" | {info['n_trades']} transactions")
    finals = np.array(finals)
    print(f"\nPnL moyen {finals.mean():+.3f} USDT, écart type {finals.std(ddof=1):.3f}")

    ax1.axhline(0, color="k", lw=.6); ax1.set_ylabel("PnL (USDT)")
    marche = "simulateur provisoire" if a.provisoire else "marché calibré sur Binance"
    ax1.set_title(f"Politique aléatoire, 10 épisodes ({marche}) : le PnL dépend surtout du stock porté")
    lim = env.q_max * 1000
    for y in (lim, -lim):
        ax2.axhline(y, color="r", ls="--", lw=.8)
    ax2.set_ylabel("Stock (×0,001 BTC)"); ax2.set_xlabel("Pas (s)")
    fig.tight_layout()
    import os; os.makedirs("figures", exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Figure : {out}")


if __name__ == "__main__":
    main()
