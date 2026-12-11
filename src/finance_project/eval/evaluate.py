"""P1-04 — Fonction d'évaluation commune à toutes les versions du bot.

    evaluate(policy, env, seeds, out_dir="models/vX", name="vX") -> dict

Toutes les versions (v0 à v3) passent par cette fonction, sur les mêmes 100 graines
de test (configs/seeds.yaml) : c'est ce qui rend le registre comparable.

Politique acceptée :
    - une fonction obs -> action ;
    - un modèle Stable-Baselines3 (méthode predict, utilisée en mode déterministe) ;
    - si la politique a une méthode reset(seed), elle est appelée au début de chaque
      épisode avec la graine de l'épisode (politiques aléatoires reproductibles).

Métriques par épisode (USDT pour l'argent, BTC pour le stock) :
    pnl           valeur finale cash + q·mid (stock restant valorisé au mid, non liquidé)
    reward        somme des récompenses (inclut la pénalité φ·q²)
    sharpe        moyenne(ΔV) / écart type(ΔV) · √(nombre de pas)  — Sharpe de séance,
                  non annualisé ; 0 si la valeur ne bouge pas
    q_abs_max     max |q| sur l'épisode
    q_abs_mean    moyenne de |q| sur l'épisode
    n_trades      nombre d'exécutions
    n_quotes      nombre de cotations posées (un côté coté pendant un pas = 1)
    fill_rate     n_trades / n_quotes (0 si aucune cotation)
    max_drawdown  plus forte baisse de la valeur depuis son plus haut, en USDT (≥ 0)

Fichiers écrits dans out_dir :
    metrics.json            agrégats + intervalle de confiance bootstrap (déterministe)
    episodes.csv            une ligne par graine (pour recalculer à la main)
    pnl_distribution.png    histogramme des PnL
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
SEEDS_FILE = REPO / "configs" / "seeds.yaml"
EPISODE_FIELDS = ["seed", "pnl", "reward", "sharpe", "q_abs_max", "q_abs_mean",
                  "n_trades", "n_quotes", "fill_rate", "max_drawdown", "steps"]


# ----------------------------------------------------------------------------- graines
def load_seeds(kind: str = "test", path: Path | str = SEEDS_FILE) -> list[int]:
    """kind = "test", "validation" ou "train_runs"."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    v = cfg[kind]
    return list(v) if isinstance(v, list) else list(range(v["start"], v["start"] + v["count"]))


def bootstrap_seed(path: Path | str = SEEDS_FILE) -> int:
    return int(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["bootstrap"])


# ----------------------------------------------------------------------------- politiques
class RandomPolicy:
    """Référence de contrôle : action tirée au hasard, reproductible par graine."""

    def __init__(self, n_actions: int = 10):
        self.n = n_actions
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs) -> int:
        return int(self.rng.integers(self.n))


def _act(policy, obs):
    """Action discrète (int) ou continue (tableau, v3b)."""
    if hasattr(policy, "predict"):  # modèle Stable-Baselines3
        action, _ = policy.predict(obs, deterministic=True)
    else:
        action = policy(obs)
    action = np.asarray(action)
    return action.astype(np.float32) if action.size > 1 else int(action)


# ----------------------------------------------------------------------------- épisode
def run_episode(policy, env, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    values, qs = [info["pnl"]], [info["q"]]
    reward, n_quotes, done = 0.0, 0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(_act(policy, obs))
        reward += r
        n_quotes += (info["bid"] is not None) + (info["ask"] is not None)
        values.append(info["pnl"])
        qs.append(info["q"])
        done = terminated or truncated
    return episode_metrics(np.array(values), np.array(qs), reward, info["n_trades"], n_quotes, seed)


def episode_metrics(values, qs, reward, n_trades, n_quotes, seed) -> dict:
    dv = np.diff(values)
    sd = dv.std(ddof=1) if len(dv) > 1 else 0.0
    sharpe = float(dv.mean() / sd * math.sqrt(len(dv))) if sd > 1e-12 else 0.0
    drawdown = float((np.maximum.accumulate(values) - values).max())
    return dict(
        seed=int(seed),
        pnl=float(values[-1] - values[0]),
        reward=float(reward),
        sharpe=sharpe,
        q_abs_max=float(np.abs(qs).max()),
        q_abs_mean=float(np.abs(qs).mean()),
        n_trades=int(n_trades),
        n_quotes=int(n_quotes),
        fill_rate=float(n_trades / n_quotes) if n_quotes else 0.0,
        max_drawdown=drawdown,
        steps=int(len(dv)),
    )


# ----------------------------------------------------------------------------- agrégats
def bootstrap_ci(x: np.ndarray, seed: int, n_boot: int = 10_000, level: float = 0.95):
    """Intervalle de confiance du MOYEN par bootstrap percentile (rééchantillonnage des épisodes)."""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def aggregate(eps: list[dict], boot_seed: int, n_boot: int = 10_000) -> dict:
    col = lambda k: np.array([e[k] for e in eps], dtype=float)
    pnl = col("pnl")
    lo, hi = bootstrap_ci(pnl, boot_seed, n_boot)
    total_quotes = col("n_quotes").sum()
    return {
        "pnl_mean": pnl.mean(),
        "pnl_std": pnl.std(ddof=1) if len(pnl) > 1 else 0.0,
        "pnl_ci95": [lo, hi],
        "sharpe_mean": col("sharpe").mean(),
        "sharpe_std": col("sharpe").std(ddof=1) if len(eps) > 1 else 0.0,
        "q_abs_max_mean": col("q_abs_max").mean(),
        "q_abs_max_worst": col("q_abs_max").max(),
        "q_abs_mean": col("q_abs_mean").mean(),
        "trades_mean": col("n_trades").mean(),
        "fill_rate": col("n_trades").sum() / total_quotes if total_quotes else 0.0,
        "max_drawdown_mean": col("max_drawdown").mean(),
        "max_drawdown_worst": col("max_drawdown").max(),
        "reward_mean": col("reward").mean(),
    }


def _round(x, nd=6):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    return x


def market_info(u) -> dict:
    """Simulateur et paramètres de marché (valeurs de base si marchés variés) : scripts/compare.py
    s'en sert pour ne jamais comparer des résultats obtenus sur deux marchés différents.
    Les metrics.json écrits avant le 11 décembre n'ont pas cette clé : ils viennent tous de StubMarketSim."""
    sim, base = u.sim, getattr(u, "_base", {})
    info = {"simulateur": type(sim).__name__}
    for k in ("sigma", "A", "k", "tick", "dt", "fee", "size"):
        if hasattr(sim, k):
            info[k] = float(base.get(k, getattr(sim, k)))
    if getattr(sim, "mid_path", None) is not None:
        info["rejeu"] = True
    if getattr(u, "randomize", None):
        info["randomize"] = {k: [float(lo), float(hi)] for k, (lo, hi) in u.randomize.items()}
    return info


# ----------------------------------------------------------------------------- point d'entrée
def evaluate(policy, env, seeds=None, out_dir=None, name: str = "", n_boot: int = 10_000,
             boot_seed: int | None = None) -> dict:
    seeds = load_seeds("test") if seeds is None else list(seeds)
    boot_seed = bootstrap_seed() if boot_seed is None else boot_seed
    eps = [run_episode(policy, env, s) for s in seeds]
    u = env.unwrapped
    metrics = {
        "name": name,
        "n_episodes": len(eps),
        "seeds": {"first": seeds[0], "last": seeds[-1], "count": len(seeds)},
        "env": {"T": u.T, "q_max": u.q_max, "phi": u.phi},
        "market": market_info(u),
        "units": {"pnl": "USDT", "q": "BTC", "sharpe": "par séance, non annualisé"},
        "bootstrap": {"seed": boot_seed, "n_boot": n_boot, "level": 0.95},
        **aggregate(eps, boot_seed, n_boot),
    }
    metrics = _round(metrics)
    if out_dir is not None:
        save(metrics, eps, Path(out_dir))
    return metrics


def save(metrics: dict, eps: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        w.writeheader()
        w.writerows(_round(e) for e in eps)
    plot_pnl(metrics, np.array([e["pnl"] for e in eps]), out / "pnl_distribution.png")


def plot_pnl(metrics: dict, pnl: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = metrics["pnl_ci95"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(pnl, bins=25, color="#5b8def", alpha=.85)
    ax.axvspan(lo, hi, color="#f2a93b", alpha=.3, label=f"IC 95 % du PnL moyen [{lo:.2f} ; {hi:.2f}]")
    ax.axvline(metrics["pnl_mean"], color="#d9480f", lw=2, label=f"PnL moyen {metrics['pnl_mean']:.2f} USDT")
    ax.axvline(0, color="k", lw=.7)
    ax.set_xlabel("PnL de l'épisode (USDT)")
    ax.set_ylabel("Nombre d'épisodes")
    ax.set_title(f"{metrics['name'] or 'Politique'} : PnL sur {metrics['n_episodes']} graines de test")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    from finance_project.env.mm_env import MarketMakingEnv

    p = argparse.ArgumentParser(description="Évalue une politique sur les graines de test.")
    p.add_argument("--policy", choices=["random"], default="random")
    p.add_argument("--provisoire", action="store_true", help="simulateur provisoire (stub.py) au lieu du marché calibré")
    p.add_argument("--out", default=None, help="défaut : models/aleatoire_calibre (ou models/aleatoire avec --provisoire)")
    a = p.parse_args(argv)
    if a.provisoire:
        from finance_project.sim.stub import StubMarketSim
        env, out, name = MarketMakingEnv(sim=StubMarketSim()), a.out or "models/aleatoire", "Aléatoire"
    else:
        env, out, name = MarketMakingEnv(), a.out or "models/aleatoire_calibre", "Aléatoire (marché calibré)"
    m = evaluate(RandomPolicy(), env, out_dir=out, name=name)
    print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
