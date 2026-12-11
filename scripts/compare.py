"""P2-03 — Tableau de toutes les versions du bot, groupées par marché, et règle de passage.

    uv run python scripts/compare.py                       # versions rangées, un tableau par marché
    uv run python scripts/compare.py --tout                # avec les sous-dossiers (graines, φ…)
    uv run python scripts/compare.py --regle v0/avellaneda_stoikov v1   # applique la règle de passage
    uv run python scripts/compare.py --ecrire              # écrit aussi models/registre.md

Ne compare jamais deux résultats obtenus sur des marchés différents : chaque metrics.json porte son
marché (clé "market", ajoutée par evaluate() le 11 décembre). Les fichiers plus anciens n'ont pas cette
clé : ils viennent tous de StubMarketSim, sauf ceux de v4 (« simulateur adverse » dans le nom),
mesurés sur AdverseMarketSim.

Règle de passage (docs/protocole.md) : B remplace A si, sur le même marché et les mêmes graines de test,
    1. le Sharpe moyen de B est plus élevé ;
    2. le stock maximal moyen de B ne dépasse pas 1,25 fois celui de A ;
    3. l'IC 95 % du PnL moyen de B n'est pas entièrement sous celui de A.
Sinon, notes.md de B doit expliquer pourquoi on la garde quand même.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODELS = Path("models")
SOUS_DOSSIERS = ("seed", "phi", "evals")       # résultats intermédiaires, montrés avec --tout
STOCK_TOLERANCE = 1.25


def marche(m: dict) -> str:
    """Étiquette du marché d'un metrics.json."""
    mk = m.get("market")
    if mk is None:
        return "AdverseMarketSim" if "adverse" in m.get("name", "").lower() else "StubMarketSim"
    label = mk["simulateur"]
    if mk.get("rejeu"):
        label += " (rejeu)"
    if mk.get("fee"):
        label += f", frais {mk['fee']:g}"
    if mk.get("randomize"):
        label += ", marchés variés"
    return label


def resume_graines(s: dict) -> dict | None:
    """Sharpe moyen et écart type entre graines, quel que soit le format de seeds_summary.json
    (v1, v2 : à plat ; v3 : sous « reference » ; v4 : préfixe « adverse_ »)."""
    for moy_k, ec_k in (("moyenne_3_graines", "ecart_type_3_graines"),
                        ("adverse_moyenne_3_graines", "adverse_ecart_type_3_graines")):
        if moy_k in s:
            moy, ec = s[moy_k], s.get(ec_k, {})
            if "reference" in moy:
                moy, ec = moy["reference"], ec.get("reference", {})
            return {"sharpe_mean": moy.get("sharpe_mean"), "sharpe_std": ec.get("sharpe_mean")}
    return None


def charger(tout: bool = False) -> list[dict]:
    rows = []
    for f in sorted(MODELS.rglob("metrics.json")):
        rel = f.parent.relative_to(MODELS)
        parts = rel.parts
        if not tout and any(p.startswith(SOUS_DOSSIERS) for p in parts[1:]):
            continue
        if not tout and len(parts) > 1 and not parts[0].startswith("v0"):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        seeds = f.parent / "seeds_summary.json"
        moy = resume_graines(json.loads(seeds.read_text(encoding="utf-8"))) if seeds.exists() else None
        rows.append({"id": str(rel).replace("\\", "/"), "name": m.get("name", ""), "marche": marche(m),
                     "phi": m["env"]["phi"], "m": m, "graines": moy})
    return rows


def fmt(x, nd=3):
    return "" if x is None else f"{x:.{nd}f}".replace(".", ",")


def tableau(rows: list[dict]) -> str:
    out = []
    for mk in dict.fromkeys(r["marche"] for r in rows):
        grp = [r for r in rows if r["marche"] == mk]
        phis = sorted({r["phi"] for r in grp})
        out.append(f"### {mk} — φ d'évaluation : {', '.join(f'{p:g}' for p in phis)}\n")
        out.append("| Dossier | Version | PnL moyen | IC 95 % | Sharpe | Sharpe 3 graines | \\|q\\| moyen | \\|q\\| max moyen | Exécutions | Récompense |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in grp:
            m, g = r["m"], r["graines"]
            lo, hi = m["pnl_ci95"]
            sg = ""
            if g and "sharpe_mean" in g:
                sd = g.get("sharpe_std")
                sg = fmt(g["sharpe_mean"], 2) + (f" ± {fmt(sd, 2)}" if sd is not None else "")
            out.append(f"| {r['id']} | {r['name']} | {fmt(m['pnl_mean'])} | [{fmt(lo)} ; {fmt(hi)}] | "
                       f"{fmt(m['sharpe_mean'], 2)} | {sg} | {fmt(m['q_abs_mean'], 4)} | {fmt(m['q_abs_max_mean'], 4)} | "
                       f"{fmt(m.get('trades_mean'), 0)} | {fmt(m['reward_mean'])} |")
        out.append("")
    return "\n".join(out)


def regle(a: dict, b: dict) -> tuple[bool, list[str]]:
    """Règle de passage : B remplace-t-elle A ? Renvoie (verdict, raisons)."""
    if a["marche"] != b["marche"]:
        raise ValueError(f"Marchés différents : {a['marche']} / {b['marche']} — comparaison refusée.")
    ma, mb = a["m"], b["m"]
    raisons, ok = [], True
    if mb["sharpe_mean"] > ma["sharpe_mean"]:
        raisons.append(f"Sharpe {fmt(mb['sharpe_mean'], 2)} > {fmt(ma['sharpe_mean'], 2)} : oui")
    else:
        ok = False
        raisons.append(f"Sharpe {fmt(mb['sharpe_mean'], 2)} ≤ {fmt(ma['sharpe_mean'], 2)} : NON")
    lim = STOCK_TOLERANCE * ma["q_abs_max_mean"]
    if mb["q_abs_max_mean"] <= lim:
        raisons.append(f"stock max moyen {fmt(mb['q_abs_max_mean'], 4)} ≤ {fmt(lim, 4)} : oui")
    else:
        ok = False
        raisons.append(f"stock max moyen {fmt(mb['q_abs_max_mean'], 4)} > {fmt(lim, 4)} : NON")
    if mb["pnl_ci95"][1] >= ma["pnl_ci95"][0]:
        raisons.append("PnL : IC de B pas entièrement sous celui de A : oui")
    else:
        ok = False
        raisons.append(f"PnL : IC de B [{fmt(mb['pnl_ci95'][0])} ; {fmt(mb['pnl_ci95'][1])}] entièrement sous "
                       f"celui de A [{fmt(ma['pnl_ci95'][0])} ; {fmt(ma['pnl_ci95'][1])}] : NON")
    return ok, raisons


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tout", action="store_true")
    p.add_argument("--regle", nargs=2, metavar=("A", "B"), help="dossiers sous models/, ex. v0/avellaneda_stoikov v1")
    p.add_argument("--ecrire", action="store_true", help="écrit models/registre.md")
    a = p.parse_args(argv)

    rows = charger(tout=a.tout or bool(a.regle))
    texte = "# Registre des versions (100 graines de test)\n\n" + tableau(
        [r for r in rows if a.tout or "/" not in r["id"] or r["id"].startswith("v0")])
    if a.regle:
        idx = {r["id"]: r for r in rows}
        ra, rb = idx[a.regle[0]], idx[a.regle[1]]
        ok, raisons = regle(ra, rb)
        texte += f"\n## Règle de passage : {rb['id']} remplace-t-elle {ra['id']} ? ({ra['marche']})\n\n"
        texte += "\n".join(f"- {x}" for x in raisons)
        texte += f"\n\n**Verdict : {'passe' if ok else 'ne passe pas'}.**\n"
    print(texte)
    if a.ecrire:
        (MODELS / "registre.md").write_text(texte, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
