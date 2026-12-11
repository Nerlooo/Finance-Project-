"""P3-03 — Calcule le tableau version × scénario et le rejeu réel, écrit models/robustesse/resultats.json.

    uv run python scripts/robustesse.py                              # tout (environ 10 min sur 2 cœurs)
    uv run python scripts/robustesse.py --session sessions/<dossier> # autre session réelle à rejouer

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
    versions = {"provisoire": R.VERSIONS_PROVISOIRE, "calibre": R.VERSIONS_CALIBRE, "rejeu": R.VERSIONS_REJEU,
                "stock_provisoire": R.VERSIONS_PROVISOIRE, "stock_calibre": R.VERSIONS_CALIBRE}
    v = next(x for x in versions[block] if x.name == vname)
    if block.startswith("stock_"):
        m = R.inventory_profile(v, market, load_seeds("test"))
        Path(path).write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        return block, vname, scenario, {"pnl_mean": m["effet_moyen_choc"], "sharpe_mean": m["q_signe_moyen_au_choc"] * 1000}
    env = R.make_replay_env(session, v.continuous) if block == "rejeu" else R.make_env(market, scenario, v.continuous)
    m = R.measure(v, env, load_seeds("test"))
    Path(path).write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return block, vname, scenario, m


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", default=SESSION, help="dossier de session réelle à rejouer")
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
    R.save(out, OUT)
    print(f"écrit {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
