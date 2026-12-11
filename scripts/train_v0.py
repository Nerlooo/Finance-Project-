"""P2-01 — Bot v0 : règle γ d'Avellaneda-Stoikov sur la validation, évalue les trois références
sur les 100 graines de test et range tout.

    uv run python scripts/train_v0.py                      # les deux marchés
    uv run python scripts/train_v0.py --marche provisoire  # models/v0/        (comparable à v1–v4)
    uv run python scripts/train_v0.py --marche calibre     # models/v0_calibre/ (marché calibré, P1-01)

Dans chaque dossier : naif_1/, naif_2/, avellaneda_stoikov/ (metrics.json, episodes.csv,
pnl_distribution.png), config.yaml (γ essayés et retenu), gamma_validation.png, validation.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from finance_project.agents.baselines import GAMMA_GRID, AvellanedaStoikov, naive, tune_gamma
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate, load_seeds, market_info
from finance_project.sim.stub import StubMarketSim

MARCHES = {
    "provisoire": (Path("models/v0"), lambda: MarketMakingEnv(sim=StubMarketSim()), "simulateur provisoire"),
    "calibre": (Path("models/v0_calibre"), lambda: MarketMakingEnv(), "marché calibré"),
}


def plot_gamma(res: dict, best: float, path: Path, titre: str) -> None:
    g = sorted(res)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.semilogx(g, [res[x]["reward_mean"] for x in g], "o-", color="#d9480f", label="récompense moyenne")
    ax.set_xlabel("γ (aversion au risque par ordre, 1/USDT)")
    ax.set_ylabel("Récompense moyenne (validation)")
    ax2 = ax.twinx()
    ax2.semilogx(g, [res[x]["sharpe_mean"] for x in g], "s--", color="#5b8def", ms=4, label="Sharpe")
    ax2.set_ylabel("Sharpe de séance", color="#5b8def")
    ax.axvline(best, color="k", lw=.8, ls=":")
    ax.set_title(f"v0 Avellaneda-Stoikov, {titre} : γ retenu = {best:.2g}")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run(marche: str) -> dict:
    out, make_env, titre = MARCHES[marche]
    out.mkdir(parents=True, exist_ok=True)
    best, res = tune_gamma(make_env, GAMMA_GRID, load_seeds("validation"))
    plot_gamma(res, best, out / "gamma_validation.png", titre)
    (out / "validation.json").write_text(json.dumps(
        {f"{g:.3g}": {k: res[g][k] for k in ("reward_mean", "pnl_mean", "sharpe_mean", "q_abs_mean", "trades_mean")}
         for g in sorted(res)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    env = make_env()
    u = env.unwrapped
    (out / "config.yaml").write_text(yaml.safe_dump({
        "version": "v0 (références)",
        "politiques": {
            "naif_1": "cotation symétrique fixe (1, 1), action 0",
            "naif_2": "cotation symétrique fixe (2, 2), action 4",
            "avellaneda_stoikov": "prix de réservation et écart optimal, stock compté en ordres, niveaux arrondis à [1, 3]",
        },
        "gamma_essayes": [float(f"{g:.3g}") for g in GAMMA_GRID],
        "gamma_retenu": float(f"{best:.3g}"),
        "critere_gamma": "plus forte récompense moyenne, 100 graines de validation (1000–1099)",
        "env": {"T": u.T, "q_max": u.q_max, "phi": u.phi},
        "marche": market_info(u),
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")

    res_test = {}
    for nom, pol, label in (("naif_1", naive(1), "v0 naïf ±1"), ("naif_2", naive(2), "v0 naïf ±2"),
                            ("avellaneda_stoikov", None, f"v0 Avellaneda-Stoikov (γ = {best:.2g})")):
        e = make_env()
        pol = pol or AvellanedaStoikov(e, best)
        res_test[nom] = evaluate(pol, e, out_dir=out / nom, name=f"{label}, {titre}")
    print(f"== {titre} : γ = {best:.3g}")
    for nom, m in res_test.items():
        print(f"  {nom:20s} PnL {m['pnl_mean']:7.3f} {m['pnl_ci95']}  Sharpe {m['sharpe_mean']:6.2f}  "
              f"|q| {m['q_abs_mean']:.4f}  récompense {m['reward_mean']:7.3f}")
    return {"gamma": best, "test": res_test}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--marche", choices=["provisoire", "calibre", "les-deux"], default="les-deux")
    a = p.parse_args(argv)
    for m in (["provisoire", "calibre"] if a.marche == "les-deux" else [a.marche]):
        run(m)


if __name__ == "__main__":
    main()
