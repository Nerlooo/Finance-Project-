"""P3-04 (option) — Exécution optimale : PPO contre TWAP et Almgren-Chriss, mêmes graines.

    uv run python scripts/train_exec.py train --seed 0     # une graine d'entraînement (environ 3 min)
    uv run python scripts/train_exec.py report             # choisit la graine, mesure tout, figure

Graines : entraînement 0, 1, 2 ; validation 1000–1999 (choix du meilleur point et de la graine) ;
test 10000–14999 (les 100 graines de test habituelles + 4 900 autres : un épisode ne dure que 20 pas,
et le bruit du prix est 6 fois plus grand que l'écart de coût entre stratégies).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from finance_project.env.exec_env import (ExecConfig, ExecutionEnv, FixedSchedule, ac_kappa, ac_trajectory,
                                          expected_cost, fractions_from_path, run, twap_fractions)

OUT = Path("models/execution")
VAL = range(1000, 2000)
TEST = range(10000, 15000)
STEPS = 200_000
EVAL_EVERY = 20_000


def make_model(seed: int):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    venv = make_vec_env(lambda: ExecutionEnv(ExecConfig()), n_envs=4, seed=seed)
    return PPO("MlpPolicy", venv, seed=seed, verbose=0, device="cpu", n_steps=512, batch_size=256,
               learning_rate=3e-4, gamma=1.0, gae_lambda=0.95, ent_coef=0.0,
               policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0))


def cmd_train(seed: int):
    torch.set_num_threads(1)
    d = OUT / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    model, env, hist, best = make_model(seed), ExecutionEnv(ExecConfig()), [], -np.inf
    for k in range(STEPS // EVAL_EVERY):
        model.learn(EVAL_EVERY, reset_num_timesteps=False)
        r = run(model, env, VAL)
        hist.append({"pas": (k + 1) * EVAL_EVERY, "objectif_validation": r["objectif_sans_bruit_usdt"],
                     "recompense_validation": r["recompense_moyenne"], "is_bp": r["is_moyen_bp"]})
        print(seed, hist[-1], flush=True)
        if r["recompense_moyenne"] > best:          # récompense sans le bruit du prix : estimateur à faible variance
            best = r["recompense_moyenne"]
            model.save(d / "model.zip")
    (d / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")


def cmd_report():
    from stable_baselines3 import PPO
    import matplotlib.pyplot as plt
    cfg = ExecConfig()
    env = ExecutionEnv(cfg)                               # agent
    env_f = ExecutionEnv(cfg, action_mode="fraction")     # références (même marché, mêmes graines)
    seeds = [0, 1, 2]
    hists = {s: json.loads((OUT / f"seed{s}" / "history.json").read_text()) for s in seeds}
    best = max(seeds, key=lambda s: max(h["recompense_validation"] for h in hists[s]))
    ppo = PPO.load(OUT / f"seed{best}" / "model.zip", device="cpu")

    twap_x = cfg.X * (1 - np.arange(cfg.N + 1) / cfg.N)
    ac_x = ac_trajectory(cfg)
    pols = {"Vente immédiate": FixedSchedule(np.ones(cfg.N), cfg.N),
            "TWAP": FixedSchedule(twap_fractions(cfg.N), cfg.N),
            "Almgren-Chriss": FixedSchedule(fractions_from_path(ac_x), cfg.N),
            f"PPO (graine {best})": ppo}
    envs = {n: (env if n.startswith("PPO") else env_f) for n in pols}
    res = {n: run(p, envs[n], TEST) for n, p in pols.items()}
    for s in seeds:                                     # les 3 graines, pour la dispersion
        res[f"PPO graine {s}"] = run(PPO.load(OUT / f"seed{s}" / "model.zip", device="cpu"), env, TEST)
    theory = {}
    for n, x in (("TWAP", twap_x), ("Almgren-Chriss", ac_x), ("Vente immédiate", np.r_[cfg.X, np.zeros(cfg.N)])):
        e, v = expected_cost(cfg, x)
        theory[n] = {"E_usdt": e, "ecart_type_usdt": v ** 0.5, "objectif_usdt": e + cfg.lam * v}
    # écart apparié avec TWAP (même bruit de prix) : beaucoup plus précis que les moyennes seules
    def per_episode(p, e):
        out = []
        for s in TEST:
            o, _ = e.reset(seed=s)
            done = False
            while not done:
                a = p(o) if callable(p) else p.predict(o, deterministic=True)[0]
                o, _, done, _, _ = e.step(a)
            out.append(e.cost)
        return np.array(out)
    base = per_episode(pols["TWAP"], env_f)
    for n, p in pols.items():
        d = per_episode(p, envs[n]) - base
        res[n]["ecart_is_vs_twap_usdt"] = [float(d.mean()), float(1.96 * d.std(ddof=1) / len(d) ** 0.5)]

    summary = {"config": cfg.to_dict(), "kappa": ac_kappa(cfg), "graine_retenue": best,
               "graines_test": [TEST.start, TEST.stop - 1], "graines_validation": [VAL.start, VAL.stop - 1],
               "theorie": theory, "mesures": res, "historique": hists}

    # frontière efficace d'Almgren-Chriss (λ de 0 à 10× la valeur retenue) + points mesurés
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    j = np.arange(cfg.N + 1)
    ax[0].plot(j, twap_x, "o-", ms=3, label="TWAP (vitesse constante)")
    ax[0].plot(j, ac_x, "s-", ms=3, label=f"Almgren-Chriss (κN = {ac_kappa(cfg) * cfg.N:.1f})")
    ax[0].plot(j, res[f"PPO (graine {best})"]["trajectoire_moyenne"], "^-", ms=3, label="PPO (moyenne sur le test)")
    ax[0].set_xlabel("pas (30 s)"); ax[0].set_ylabel("BTC restant à vendre")
    ax[0].set_title("PPO retrouve la vente plus rapide au début d'Almgren-Chriss"); ax[0].legend()
    lams = cfg.lam * np.r_[0, np.geomspace(0.05, 10, 30)]
    fr = [expected_cost(cfg, ac_trajectory(cfg, l)) for l in lams]
    ax[1].plot([v ** 0.5 for _, v in fr], [e for e, _ in fr], "-", color="0.6", label="frontière d'Almgren-Chriss")
    for n, mk in (("TWAP", "o"), ("Almgren-Chriss", "s"), (f"PPO (graine {best})", "^")):
        e, v = expected_cost(cfg, np.array(res[n]["trajectoire_moyenne"]))   # mêmes formules pour les trois
        res[n]["E_usdt_trajectoire"], res[n]["ecart_type_usdt_trajectoire"] = e, v ** 0.5
        ax[1].plot(v ** 0.5, e, mk, ms=8, label=n)
    ax[1].set_xlabel("écart type du coût (USDT)"); ax[1].set_ylabel("coût moyen attendu (USDT)")
    ax[1].set_title("Coût contre risque : PPO se place sur la frontière"); ax[1].legend()
    fig.tight_layout(); Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/p3-04_execution.png", dpi=130)
    (OUT / "resultats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for n, r in res.items():
        print(f"{n:22s} IS {r['is_moyen_bp']:+6.2f} bp  écart type {r['is_ecart_type_bp']:5.2f} bp  "
              f"objectif {r['objectif_sans_bruit_usdt']:7.1f} USDT (bruité {r['objectif_usdt']:6.1f})" + (f"  écart vs TWAP {r['ecart_is_vs_twap_usdt'][0]:+.1f} ± {r['ecart_is_vs_twap_usdt'][1]:.1f}"
                                                            if "ecart_is_vs_twap_usdt" in r else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").add_argument("--seed", type=int, required=True)
    sub.add_parser("report")
    a = p.parse_args()
    cmd_train(a.seed) if a.cmd == "train" else cmd_report()
