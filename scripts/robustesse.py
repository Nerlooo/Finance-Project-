"""P3-03 — Calcule le tableau version × scénario et le rejeu réel, écrit models/robustesse/resultats.json.

    uv run python scripts/robustesse.py                              # tout (environ 10 min sur 2 cœurs)
    uv run python scripts/robustesse.py --session sessions/<dossier> # autre session réelle à rejouer
    uv run python scripts/robustesse.py --jour data/binance/BTCUSDT-1s-2026-12-09.zip   # + journée hors échantillon

Chaque mesure est gardée dans models/robustesse/cache/ : une relance reprend là où le calcul s'est arrêté
(--refaire pour tout recalculer). Le notebook notebooks/03_robustesse.ipynb lit resultats.json.
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from finance_project.eval import robustness as R
from finance_project.eval.evaluate import load_seeds

OUT = Path("models/robustesse/resultats.json")
CACHE = Path("models/robustesse/cache")
SESSION = "sessions/20261206-162923_v3"


def _job(args):
    """Une mesure (bloc, version, scénario) ; résultat écrit dans le cache."""
    block, vname, market, scenario, session, path = args
    overrides = {}
    if block == "jour_recale":                      # A, k mesurés sur la journée elle-même
        overrides = {k: v for k, v in _day_fit(session).items() if k in ("A", "k")}
    versions = {"provisoire": R.VERSIONS_PROVISOIRE, "calibre": R.VERSIONS_CALIBRE, "rejeu": R.VERSIONS_REJEU,
                "jour_calibre": R.VERSIONS_REJEU, "jour_recale": R.VERSIONS_REJEU,
                "stock_provisoire": R.VERSIONS_PROVISOIRE, "stock_calibre": R.VERSIONS_CALIBRE}
    v = next(x for x in versions[block] if x.name == vname)
    if block.startswith("stock_"):
        m = R.inventory_profile(v, market, load_seeds("test"))
        Path(path).write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        return block, vname, scenario, {"pnl_mean": m["effet_moyen_choc"], "sharpe_mean": m["q_signe_moyen_au_choc"] * 1000}
    if block in ("rejeu", "jour_calibre", "jour_recale"):
        env = R.make_replay_env(session, v.continuous, **overrides)
    else:
        env = R.make_env(market, scenario, v.continuous)
    m = R.measure(v, env, load_seeds("test"))
    Path(path).write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return block, vname, scenario, m


_FIT: dict = {}


def _day_fit(path) -> dict:
    """Calibration refaite sur la journée hors échantillon (pour comparer, jamais pour régler les bots)."""
    if path not in _FIT:
        from finance_project.sim.calibration import calibrate
        _FIT[path] = calibrate(R.load_real(path))
    return _FIT[path]


def day_checks(path) -> dict:
    """σ et probabilités d'exécution de la journée, comparées au marché calibré (configs/market.yaml)."""
    import numpy as np
    from finance_project.sim.calibration import estimate_sigma, fill_curve, variance_ratio
    from finance_project.sim.market import load_market_config
    md, cfg = R.load_real(path), load_market_config()
    lv = np.array([1, 2, 3]) * cfg["tick"]
    pb, pa = fill_curve(md, lv)
    hours = [estimate_sigma(md.mid[i * 3600:(i + 1) * 3600]) for i in range(len(md.mid) // 3600)]
    fit = _day_fit(path)
    return {"source": md.source, "secondes": int(len(md.mid)), "prix_min": float(md.mid.min()), "prix_max": float(md.mid.max()),
            "sigma_jour": estimate_sigma(md.mid), "sigma_calibre": cfg["sigma"],
            "sigma_par_heure": [round(h, 3) for h in hours], "variance_ratio": variance_ratio(md.mid),
            "niveaux_usdt": lv.tolist(), "p_execution_mesuree": ((pb + pa) / 2).round(4).tolist(),
            "p_execution_modele": (1 - np.exp(-cfg["A"] * np.exp(-cfg["k"] * lv) * cfg["dt"])).round(4).tolist(),
            "recalibration_jour": {k: fit[k] for k in ("sigma", "A", "k", "tick")},
            "calibre": {k: cfg[k] for k in ("sigma", "A", "k", "tick")}}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", default=SESSION, help="dossier de session réelle à rejouer")
    p.add_argument("--jour", default=None, help="journée de bougies 1 s à rejouer (hors échantillon)")
    p.add_argument("--refaire", action="store_true", help="ignore le cache et recalcule tout")
    p.add_argument("--processus", type=int, default=2)
    a = p.parse_args()
    if a.refaire and CACHE.exists():
        shutil.rmtree(CACHE)
    CACHE.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds("test")
    tag = Path(a.session).name
    jobs = [(b, v.name, b, sc, a.session, str(CACHE / f"{b}__{v.name}__{sc.replace('/', '')}.json"))
            for b, vs in (("provisoire", R.VERSIONS_PROVISOIRE), ("calibre", R.VERSIONS_CALIBRE))
            for v in vs for sc in R.SCENARIOS]
    jobs += [("rejeu", v.name, "calibre", "rejeu", a.session, str(CACHE / f"rejeu_{tag}__{v.name}.json"))
             for v in R.VERSIONS_REJEU]
    jobs += [(f"stock_{b}", v.name, b, "stock", a.session, str(CACHE / f"stock_{b}__{v.name}.json"))
             for b, vs in (("provisoire", R.VERSIONS_PROVISOIRE), ("calibre", R.VERSIONS_CALIBRE)) for v in vs]
    if a.jour:
        jtag = Path(a.jour).stem
        jobs += [(b, v.name, "calibre", b, a.jour, str(CACHE / f"{b}_{jtag}__{v.name}.json"))
                 for b in ("jour_calibre", "jour_recale") for v in R.VERSIONS_REJEU]
    todo = [j for j in jobs if not Path(j[-1]).exists()]
    print(f"{len(jobs) - len(todo)} mesures en cache, {len(todo)} à calculer")
    t0 = time.time()
    with ProcessPoolExecutor(a.processus) as ex:
        for block, vname, sc, m in ex.map(_job, todo):
            print(f"{block:10s} {vname:12s} {sc:13s} PnL {m['pnl_mean']:+.3f}  Sharpe {m['sharpe_mean']:.2f}", flush=True)
    load = lambda j: json.loads(Path(j[-1]).read_text(encoding="utf-8"))
    res = {"provisoire": {}, "calibre": {}}
    for j in jobs:
        if j[0] in res:
            res[j[0]].setdefault(j[1], {})[j[3]] = load(j)
    meta = json.loads(Path(a.session, "meta.json").read_text(encoding="utf-8"))
    out = {
        "date": date.today().isoformat(),
        "graines": {"premiere": seeds[0], "derniere": seeds[-1], "nombre": len(seeds)},
        "scenarios": R.SCENARIOS,
        "marches": R.market_summary(),
        "versions": {v.name: {"label": v.label, "marche_entrainement": v.market}
                     for v in R.VERSIONS_PROVISOIRE + R.VERSIONS_CALIBRE},
        **res,
        "stock_au_choc": {b: {j[1]: load(j) for j in jobs if j[0] == f"stock_{b}"} for b in ("provisoire", "calibre")},
        "rejeu": {"session": a.session, "symbole": meta.get("symbol"), "T": R.T_REPLAY,
                  "resultats": {j[1]: load(j) for j in jobs if j[0] == "rejeu"}},
    }
    if a.jour:
        out["hors_echantillon"] = {"jour": a.jour, "T": R.T_REPLAY, "controles": day_checks(a.jour),
                                   **{b: {j[1]: load(j) for j in jobs if j[0] == b} for b in ("jour_calibre", "jour_recale")}}
    R.save(out, OUT)
    print(f"écrit {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
