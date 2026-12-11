"""P2-04 — Le bot en action : v0 Avellaneda-Stoikov contre v1 Q-learning, même graine, même marché.

    uv run python scripts/plot_episode.py                     # simulateur provisoire (v1 y a été entraîné)
    uv run python scripts/plot_episode.py --seed 10003 --steps 300

Écrit figures/episode_v0_v1.png (figure fixe) et figures/episode_v0_v1.gif (animation, plan B de la démo).
"""
import argparse

import yaml

from finance_project.agents.baselines import AvellanedaStoikov
from finance_project.agents.qlearning import QTablePolicy
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.plots import animate, plot_episode, run_trace
from finance_project.sim.stub import StubMarketSim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", default="figures/episode_v0_v1")
    a = p.parse_args(argv)

    gamma = yaml.safe_load(open("models/v0/config.yaml", encoding="utf-8"))["gamma_retenu"]
    env0 = MarketMakingEnv(sim=StubMarketSim())
    env1 = MarketMakingEnv(sim=StubMarketSim())
    traces = [
        (f"v0 Avellaneda-Stoikov (γ = {gamma:g})", run_trace(AvellanedaStoikov(env0, gamma), env0, a.seed, a.steps)),
        ("v1 Q-learning", run_trace(QTablePolicy.load("models/v1/q_table.npy"), env1, a.seed, a.steps)),
    ]
    titre = f"Même séance (graine {a.seed}), simulateur provisoire : {a.steps} premières secondes"
    png = plot_episode(traces, a.out + ".png", titre)
    gif = animate(traces, a.out + ".gif", titre)
    for nom, tr in traces:
        print(f"{nom:32s} exécutions {int(tr['buy'].sum() + tr['sell'].sum()):4d}  "
              f"stock max {abs(tr['q']).max():3.0f} ordres  PnL final {tr['pnl'][-1]:+.3f} USDT")
    print(f"Figures : {png}, {gif}")


if __name__ == "__main__":
    main()
