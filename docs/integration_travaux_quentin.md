# Intégration des travaux de Quentin — ce qu'il faudra reprendre côté agent

Liste de contrôle à suivre quand les tâches de Quentin (fil A : marché et évaluation) arrivent dans `main`.
Pour chaque livrable : ce qu'il faut vérifier, puis ce qu'il faut refaire dans le code de Lorenzo
(fil B : environnement, évaluation commune, agents). Les décisions D1 à D9 sont celles de
`docs/etat_du_projet.md`, section 3.

**État au 11 décembre 2026 :** P0-05, P1-01 et P1-02 intégrés (sections 1 à 3 cochées). `MarketSim` calibré est le
simulateur par défaut ; v1 à v4 restent sur `sim/stub.py` en attendant leur réentraînement (section 4).

---

## Ordre de travail recommandé

1. `git pull` dans GitHub Desktop, puis `uv sync` et `uv run pytest` **avant toute modification** :
   noter quels tests cassent, c'est la liste des incompatibilités.
2. Traiter les livrables dans l'ordre ci-dessous (chacun dépend du précédent).
3. Un commit par livrable intégré, message `Intégration Pxx-yy : ...`.
4. Mettre à jour `docs/etat_du_projet.md` (sections 2, 3, 9, 11, 12) et cocher ici ce qui est fait.

---

## 1. P0-05 — `docs/mdp.md`

**Vérifier** que le MDP écrit reprend D1 à D9. Pour chaque écart, l'endroit du code à modifier :

| Si mdp.md change… | Fichier | Endroit |
|---|---|---|
| les variables d'état ou leur normalisation | `env/mm_env.py` | `OBS_NAMES`, `_obs()` ; puis `agents/qlearning.py` → `discretize()` lit `obs[0]` (stock), `obs[1]` (temps), `obs[2]` (volatilité) |
| la grille d'actions | `env/mm_env.py` | `ACTIONS` ; `agents/qlearning.py` → `ACTIONS_LABELS` ; `tests/test_env.py` (`ACTIONS[9]`) |
| la récompense | `env/mm_env.py` | `step()`, ligne `reward = ...` |
| la limite d'inventaire ou la fin d'épisode | `env/mm_env.py` | blocs `bid_blocked/ask_blocked` et `terminated` ; `tests/test_env.py` |
| T, q_max, φ | `env/mm_env.py` | valeurs par défaut de `__init__` |

- [x] mdp.md lu et conforme à D1–D9, ou écarts reportés dans le code (aucun écart : mdp.md décrit le code)
- [x] `uv run pytest` vert

## 2. P1-01 — `configs/market.yaml` (calibration)

**Vérifier :**
- [x] Clés présentes : `s0, sigma, A, k, tick, dt, fee, size` (+ source et date).
- [x] Unités : `sigma` en USDT/√s, `k` en 1/USDT, `A` en 1/s.
- [x] **D7** : `tick` (pas de la grille) ≈ 1/(2k). Si Quentin a mis le tick de la bourse (0,01 ou 0,1),
      le remplacer par 1/(2k) arrondi et garder l'autre sous `exchange_tick`.
- [x] **D6** : `fee: 0.0` ; la valeur 0,0002 sous `fee_stress`.
- [x] Test de cohérence rapide (doit donner : « rien » = 0 exactement, (2,2) légèrement positif,
      règle « long → (3,1), court → (1,3) » meilleure que (2,2) en récompense) — rempli avec φ = 45 (D23),
      échouait avec φ = 5 ; refait dans la section 6 du notebook :

```bash
uv run python -c "
import yaml
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.sim.stub import StubMarketSim
from finance_project.eval.evaluate import evaluate, load_seeds
p = {k: v for k, v in yaml.safe_load(open('configs/market.yaml')).items() if k in ('s0','sigma','A','k','tick','dt','fee','size')}
skew = lambda o: 6 if o[0] > .3 else (2 if o[0] < -.3 else 4)   # (3,1) / (1,3) / (2,2)
for nom, pol in [('rien', lambda o: 9), ('(2,2)', lambda o: 4), ('décalage', skew)]:
    m = evaluate(pol, MarketMakingEnv(sim=StubMarketSim(**p)), load_seeds('validation'))
    print(nom, round(m['pnl_mean'], 3), round(m['reward_mean'], 3), round(m['sharpe_mean'], 2))
"
```

Si « rien » est meilleur que tout le reste en récompense : la grille est trop serrée ou φ trop fort
pour cette calibration (même problème que D6/D7/D8) → ajuster `tick` puis φ avant d'aller plus loin.

## 3. P1-02 — `src/finance_project/sim/market.py` (`MarketSim`)

**Vérifier le contrat** (`docs/etat_du_projet.md`, section 4) :
- [x] `reset(rng)` utilise le `rng` reçu pour tous les tirages (sinon les graines ne servent à rien).
- [x] `step(bid_level, ask_level)` accepte `None` et renvoie `bid_fill`, `ask_fill`, `fees`.
- [x] Attributs `mid, cash, q, value, imbalance, spread, tick, sigma, dt, size, A, k, fee`.
- [x] Ordre : exécutions au mid courant → frais → le mid bouge.
- [x] `q` arrondi à 9 décimales.

**Brancher :**
- [x] Dans `env/mm_env.py`, `__init__` : remplacer `StubMarketSim()` par défaut par
      `MarketSim` construit depuis `configs/market.yaml`. **Garder `stub.py`** : les tests en ont besoin
      pour rester rapides et indépendants des données.
- [x] `uv run pytest` : les 8 tests de `test_env.py` doivent passer avec `MarketSim`
      (au besoin, les paramétrer pour tourner sur les deux simulateurs).
- [x] Vitesse : ≥ 15 000 pas/s pour l'env complet (v1 = 1,5 M pas ; v2 = 3 × 300 000 pas). Mesuré : 39 000 pas/s
      (simulateur seul : 578 000 pas/s).
- [ ] Si `MarketSim` rejoue une journée réelle : `spread` et `imbalance` deviennent informatifs →
      décider de remettre l'écart du marché dans l'état (D1). Si oui : `Box` à 6 variables,
      `discretize()` inchangé (il ne lit que les 3 premières), `check_env` à relancer.

## 4. Refaire ce qui dépend du simulateur (côté Lorenzo)

Tous les chiffres actuels viennent de `stub.py`. Une fois `MarketSim` branché :

- [x] `uv run python scripts/random_policy.py` → nouvelle figure P1-03 (`figures/p1-03_politique_aleatoire_calibre.png` ;
      `--provisoire` refait l'ancienne).
- [x] `uv run python -m finance_project.eval.evaluate` → nouveau contrôle dans `models/aleatoire_calibre/`
      (`--provisoire` refait `models/aleatoire/` à l'identique, vérifié octet par octet).
- [ ] `uv run python scripts/train_v1.py` → nouveau v1. **Vérifier la courbe d'apprentissage** :
  - si elle ne se stabilise plus : essayer dans l'ordre plus d'épisodes (2 000–3 000),
    `alpha_end` plus bas, γ entre 0,8 et 0,95 ;
  - si σ varie maintenant (journée réelle), le bit de volatilité de `discretize()` devient utile :
    vérifier que les deux moitiés de la carte de politique diffèrent ;
  - si le stock se concentre dans peu de cases, revoir `Q_EDGES`.
- [ ] Mettre à jour `models/v1/notes.md` (tableau, lecture, limites : retirer « simulateur provisoire »).
- [ ] v2 : relancer `uv run python scripts/train_v2.py train --seed 0` (puis 1 et 2, ~10 min chacune),
      puis `report`. Regarder si v2 bat maintenant v1 : avec une journée réelle, déséquilibre et tendance
      peuvent devenir informatifs. Mettre à jour `models/v2/notes.md` (section « Lecture »).
      Si les courbes restent instables : lr 1e-4, réseau cible tous les 5 000 pas.
- [ ] v3 et v3b : `scripts/train_v3.py` dans l'ordre `sweep --phi 2/5/10`, `train --seed 1/2`, `v3b`, `report`
      (~20 min sur 2 cœurs). Vérifier que les plages de randomisation (`ppo.RANDOMIZE`) encadrent les σ et k
      calibrés : centrées sur les valeurs de `market.yaml`, de ÷2 à ×2 pour σ ; 1/k dans la grille pour k.
      Si `MarketSim` rejoue une journée réelle, la randomisation de σ et k peut ne pas s'appliquer :
      garder alors le simulateur brownien calibré pour l'entraînement de v3 et la journée réelle pour le test.
- [ ] Registre du site : modifier les lignes v1, v2, v3 et v3b avec les nouveaux chiffres.
- [ ] Étiquettes Git : `v1`, `v2`, `v3`, `v3b` désignent les versions sur simulateur provisoire. Pour les versions
      calibrées, ajouter le suffixe `-calibre` (ne pas déplacer les étiquettes déjà poussées).
- [ ] Mettre à jour les chiffres de `docs/p1-03_relecture.md`, `docs/p1-04_relecture.md`
      et `docs/etat_du_projet.md` (section 9).

- [ ] v4 : si `MarketSim` reproduit la sélection adverse (exécutions liées au mouvement du prix), réentraîner
      v4 dessus (`scripts/train_v4.py`, en remplaçant `AdverseMarketSim` dans `PPOConfig.env_kwargs`) ; sinon,
      recaler ρ, β, A_u de `sim/adverse.py` sur les données calibrées.
- [ ] Direct (P4-04) : avec la calibration réelle, le rapport pas de grille / σ peut changer (D7 : pas ≈ 1/(2k)).
      Reporter ce rapport dans `PaperConfig.grid_ratio` (aujourd'hui 0,5 = 0,5 USDT / σ 1,0) pour que les
      cotations en direct gardent les proportions de l'entraînement.

## 5. P2-01 — références v0 (`agents/baselines.py`, `models/v0/`)

- [x] Les politiques sont bien des fonctions `obs -> action` évaluées avec `evaluate()` sur les graines
      de **test**, et γ d'A-S choisi sur les graines de **validation**.
- [x] Contrôle de la conversion A-S → niveaux (testé dans `tests/test_baselines.py`, signes compris) ; **écart :
      le stock est compté en ordres (q/size), pas en BTC**, car la formule suppose une unité par exécution.
      Spécification d'origine : q = obs[0]·q_max, T−t = obs[1]·T·dt,
      δ_bid = (s − r) + demi-écart, δ_ask = (r − s) + demi-écart, niveau = arrondi(δ/tick) borné à [1, 3].
      Erreur fréquente : signes de δ inversés → A-S achète quand il est déjà long.
- [x] Remplir la ligne v0 dans `models/v1/notes.md` → c'est le critère d'acceptation de P2-02
      (« v1 est comparé à v0 au registre »).
- [x] Si v1 < A-S : c'est un résultat acceptable (le site le prévoit), l'écrire dans les notes avec
      l'explication (état discrétisé à 30 cases, pas de σ ni de k dans l'état).

## 6. P2-03 — protocole et `scripts/compare.py` (à deux)

- [x] Contenu de `models/vX/` décidé : comparer avec ce que contient déjà `models/v1/`
      (config.yaml, q_table.npy, metrics.json, episodes.csv, notes.md, figures) et ajouter ce qui manque.
- [x] `compare.py` lit bien `models/aleatoire/` et `models/v1/` sans modification.
- [x] Règle de passage appliquée à v1 contre v0.

## 7. P2-04 — `plot_episode` (animation)

- [x] Pour l'appliquer à v1 : `QTablePolicy.load("models/v1/q_table.npy")` ; à v2 : `dqn.load("models/v2/model.zip")` ;
      à v3 : `ppo.load("models/v3/model.zip")`. La démo finale (P4-01) est v0 contre v3.
- [x] Clés disponibles dans `info` : `t, mid, q, cash, pnl, n_trades, bid_fill, ask_fill, bid, ask,
      bid_blocked, ask_blocked` ; prix cotés = mid − bid·tick et mid + ask·tick.

## 8. P3-03 — hors échantillon et stress

- [x] Les scénarios passent par les paramètres du simulateur (`fee=0.0002`, `sigma×2`, `A/2`), pas par des
      changements dans `mm_env.py` ; la chute de 1 % enveloppe `sim.step` (`eval/robustness.py`, `add_shock`).
- [x] v0 à v4 évalués dans tous les scénarios avec `evaluate()` et les mêmes graines de test ; le scénario de
      référence redonne le registre au bit près (contrôlé dans le notebook).
- [x] Deuxième journée réelle (9 décembre, bougies 1 s, `data/binance/`, hors Git) : `load_binance_klines`,
      `scripts/robustesse.py --jour data/binance/BTCUSDT-1s-2026-12-09.zip` ; notebook 03, section 5.

---

## Fichiers du fil B touchés par ces intégrations

`src/finance_project/env/mm_env.py` · `src/finance_project/agents/qlearning.py` · `src/finance_project/agents/dqn.py` · `src/finance_project/agents/ppo.py` ·
`scripts/train_v1.py` · `scripts/train_v2.py` · `scripts/train_v3.py` · `src/finance_project/live/paper.py` · `src/finance_project/sim/adverse.py` · `scripts/train_v4.py` ·
`tests/test_env.py` · `models/v1/*` · `models/v2/*` · `models/v3/*` · `models/v3b/*` · `models/aleatoire/*` · `docs/etat_du_projet.md`
