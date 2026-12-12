# Bot de tenue de marché par apprentissage par renforcement — Groupe 1

UE Finance et analyse de données (ESIEE Paris, E5FD). Un bot de micro-transactions apprend à coter un prix
d'achat et un prix de vente autour du prix moyen de BTCUSDT, à gagner l'écart sans porter trop de stock,
et s'améliore de version en version. **Tout tourne en simulation, avec de l'argent fictif : aucun ordre réel
n'est envoyé.**

- A = Quentin DOMON (marché et évaluation) · B = Lorenzo COUZINET (agent et entraînement)
- Document de référence : `docs/etat_du_projet.md` (décisions, contrats, registre des résultats)
- MDP : `docs/mdp.md`

## Installation

Il faut [uv](https://docs.astral.sh/uv/) ; Python 3.12 est installé par uv.

```bash
uv sync            # crée .venv et installe les versions exactes de uv.lock
uv run pytest      # tous les tests doivent passer
```

Ajouter une dépendance : `uv add <paquet>` (jamais `pip install`), puis committer `pyproject.toml` et `uv.lock`.

## Lancer

```bash
uv run python -m finance_project.eval.evaluate          # contrôle aléatoire sur les 100 graines de test
uv run python scripts/random_policy.py                  # 10 épisodes aléatoires et leur figure
uv run python scripts/train_v0.py                       # références v0 (naïf, Avellaneda-Stoikov) sur les deux marchés
uv run python scripts/train_v1.py                       # entraîne, évalue et range le bot v1
uv run python scripts/train_v1.py --marche calibre      # le même sur le marché calibré -> models/v1_calibre/
uv run python scripts/compare.py --regle v0/avellaneda_stoikov v1   # registre par marché + règle de passage
uv run python scripts/plot_episode.py                   # v0 contre v1 sur la même séance (PNG + GIF)
uv run python scripts/robustesse.py                      # P3-03 : tests de stress et rejeu réel (environ 10 min)
uv run python scripts/robustesse.py --jour data/binance/BTCUSDT-1s-2026-12-09.zip   # + journée hors échantillon
uv run python scripts/train_exec.py train --seed 0      # P3-04 : exécution optimale (puis seeds 1, 2, puis « report »)
uv run python scripts/figures_finales.py                # P4-01, P4-02 : tableau final et figures (environ 5 min)
uv run python scripts/paper_live.py replay sessions/20261206-162923_v3 --speed 20 --plot   # démo hors connexion
uv run --with nbconvert --with ipykernel jupyter nbconvert --execute --to notebook --inplace notebooks/01_calibration.ipynb
```

## Le marché simulé

`src/finance_project/sim/market.py` (`MarketSim`, P1-02) suit le modèle d'Avellaneda-Stoikov avec les
paramètres de `configs/market.yaml`, calibrés sur des données Binance réelles par
`notebooks/01_calibration.ipynb` (P1-01). C'est le simulateur par défaut de `MarketMakingEnv`.
`MarketSim.replay(...)` rejoue une série réelle seconde par seconde.

Le simulateur provisoire `sim/stub.py`, sur lequel v1 à v4 ont été entraînés, reste disponible :
`MarketMakingEnv(sim=StubMarketSim())`.

Vitesse mesurée : 578 000 pas/s pour le simulateur seul, 39 000 pas/s pour l'environnement complet.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/finance_project/` | sim (marché), env (Gymnasium), agents, eval, live |
| `configs/` | `market.yaml` (calibration), `seeds.yaml` (graines de test, validation, entraînement) |
| `models/vX/` | une version du bot : config, poids, métriques, figures, notes |
| `notebooks/` | calibration, puis notebook de soutenance |
| `scripts/` | entraînement, évaluation, direct |
| `sessions/`, `sessions_v5/` | sessions réelles enregistrées (argent fictif) |
| `docs/` | état du projet, MDP, relectures |

`data/`, `.venv/` et `runs/` restent hors de Git.
