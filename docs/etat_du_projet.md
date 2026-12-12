# État du projet — bot de tenue de marché (groupe 1)

Document de référence pour reprendre le travail : ce qui existe dans le dépôt, les choix arrêtés
et ce que chaque tâche restante doit respecter. Mis à jour à chaque modification.

**Dernière mise à jour :** 11 décembre 2026 (après-midi), sprint 2 : références v0 (P2-01), protocole et `scripts/compare.py` (P2-03), visualisation d'un épisode (P2-04), relecture de v1 (P2-02). Matin : intégration du sprint 1 du fil A : MDP écrit (P0-05), marché calibré sur Binance (P1-01), simulateur `MarketSim` (P1-02), désormais simulateur par défaut. Précédente : 10 décembre, v5b — détail pour Quentin : `docs/v5b_pour_quentin.md`.
**Membres :** A = Quentin (marché et évaluation), B = Lorenzo (agent et entraînement).

---

## 1. Règles de travail (obligatoires)

- **Une seule branche : `main`.** Pas de branche par tâche (la règle du site est abandonnée).
- **Commits locaux, push manuel** par le membre concerné, via GitHub Desktop.
- Message de commit : `Pxx-yy : titre court`, puis une description en liste à tirets.
- **Étiquette Git annotée par version du bot** (`v0`, `v1`, …), sur le commit qui range `models/vX/`.
- Environnement : **uv**, Python **3.12**. Installation : `uv sync`. Tests : `uv run pytest`.
  Lancer un script : `uv run python scripts/<nom>.py`. Ajouter une dépendance : `uv add <paquet>`
  (pas de `requirements.txt`, c'est `pyproject.toml` + `uv.lock` qui font foi).
- Le code vit dans le paquet **`src/finance_project/`** (imposé par uv) :
  imports en `from finance_project.<module> import ...`, jamais `from src...`.
- `data/`, `.venv/`, `runs/` et les fichiers macOS `._*` sont exclus de Git.

## 2. Arborescence actuelle

```
configs/seeds.yaml                     graines fixes (test, validation, entraînement)
configs/market.yaml                    marché calibré (P1-01) : s0, sigma, A, k, tick, dt, fee, size, phi + diagnostics
docs/etat_du_projet.md                 ce document
docs/mdp.md                            spécification du MDP (P0-05), conforme à D1–D9
docs/protocole.md                      protocole de versionnage et règle de passage (P2-03)
models/registre.md                     registre écrit par scripts/compare.py --ecrire
docs/integration_travaux_quentin.md    ce que le fil B reprend quand les livrables du fil A arrivent
docs/p1-03_relecture.md                relecture P1-03 (env)
docs/p1-04_relecture.md                relecture P1-04 (évaluation)
docs/v5b_pour_quentin.md               v5b : recherche bibliographique, changements, résultats (note pour Quentin)
src/finance_project/sim/market.py      MarketSim calibré, brownien ou rejeu d'une série réelle — P1-02 ✔ (simulateur par défaut)
src/finance_project/sim/calibration.py estimation de σ, A, k, tick sur session enregistrée ou journée Binance — P1-01 ✔
notebooks/01_calibration.ipynb         calibration commentée, figures p1-01_*, écrit configs/market.yaml — P1-01 ✔
src/finance_project/sim/stub.py        simulateur PROVISOIRE, conservé : v1 à v4 ont été entraînés dessus
src/finance_project/sim/adverse.py     v4 : sélection adverse + flux d'ordres informatif (hérite de stub)
src/finance_project/live/micro.py      v5 : teneur de marché de microstructure, par événements, latence
src/finance_project/env/mm_env.py      MarketMakingEnv (Gymnasium)            — P1-03 ✔
src/finance_project/eval/evaluate.py   evaluate() commune à toutes les versions — P1-04 ✔
src/finance_project/agents/baselines.py  bot v0 : naïf ±1, ±2, Avellaneda-Stoikov — P2-01 ✔
src/finance_project/env/exec_env.py    P3-04 : environnement d'exécution optimale (Almgren-Chriss), références — ✔
src/finance_project/eval/robustness.py scénarios de stress, rejeu réel, stock au moment du choc — P3-03 ✔
src/finance_project/eval/plots.py      trace, figure et animation d'un épisode — P2-04 ✔
src/finance_project/agents/qlearning.py  bot v1 Q-learning                    — P2-02 ✔ (relu le 11 décembre)
src/finance_project/agents/dqn.py      bot v2 DQN (Stable-Baselines3)          — P3-01 ✔
src/finance_project/agents/ppo.py      bots v3 / v3b PPO, marchés variés       — P3-02 ✔
src/finance_project/live/paper.py      simulation en direct, argent fictif    — P4-04 ✔
scripts/random_policy.py               10 épisodes aléatoires + figure
scripts/train_v0.py                    v0 : règle γ (validation), évalue les 3 références ; `--marche provisoire|calibre`
scripts/compare.py                     tableau de toutes les versions par marché ; `--regle A B` ; `--ecrire`
scripts/train_exec.py                  P3-04 : exécution optimale, PPO contre TWAP et Almgren-Chriss -> models/execution/
scripts/figures_finales.py             P4-01, P4-02 : tableau final, courbes, frontière, animation v0/v3, carte et permutation de v3
scripts/robustesse.py                  P3-03 : version × scénario de stress + rejeu réel -> models/robustesse/resultats.json (reprend son cache)
scripts/plot_episode.py                v0 contre v1 sur la même séance : figures/episode_v0_v1.png et .gif
scripts/train_v1.py                    entraîne, évalue et range v1
scripts/train_v2.py                    v2 : `train --seed s` (0, 1, 2) puis `report`
scripts/train_v3.py                    v3 : `sweep --phi` (2, 5, 10), `train --seed` (1, 2), `v3b`, `report`
scripts/paper_live.py                  `live` (Binance, argent fictif), `replay` (hors connexion), `figure`
scripts/fake_binance.py                faux flux au format Binance, pour tester sans connexion (marché simulé)
scripts/analyse_session.py             rejoue 6 bots sur une session réelle et décompose leur PnL (sélection adverse)
scripts/train_v4.py                    v4 : `train --seed`, `select`, `eval --policy --cond` (parallélisable), `report`
scripts/choisir_actif.py               classe les paires USDT de Binance (tick, écart, volume) pour la tenue de marché
scripts/scan_marche.py                 mesure en direct (3 min) file, exécutions/min, signal, tick relatif, markout à 5 s ; score en bp/min
scripts/bot_micro.py                   v5 / v5b (`--policy`) : `live` (comptant ou futures), `replay` (autre bot possible), `figure`
sessions_v5/                           sessions v5 enregistrées événement par événement
sessions/20261206-162923_v3/           session réelle de 10 min (v3) + analyse.md, analyse.png, notes.md
sessions/20261206-185921_v4_PEPEUSDT/  session réelle PEPE (v4) : 0 exécution, file d'attente ; notes.md
sessions/                              sessions en direct enregistrées (sessions_test/ : hors Git)
tests/test_env.py, test_evaluate.py, test_qlearning.py, test_dqn.py, test_ppo.py, test_paper.py, test_adverse.py, test_micro.py,
test_market.py, test_calibration.py, test_baselines.py, test_compare.py, test_plots.py, test_robustness.py, test_exec_env.py   132 tests
models/aleatoire/                      politique aléatoire (contrôle), simulateur provisoire
models/aleatoire_calibre/              politique aléatoire (contrôle), marché calibré
models/v0/                             références v0 sur le simulateur provisoire : naif_1/, naif_2/, avellaneda_stoikov/
models/v0_calibre/                     références v0 sur le marché calibré
models/execution/                      P3-04 : 3 graines PPO, resultats.json, notes.md
models/final/synthese.json             P4-01, P4-02 (lu par notebooks/04_resultats.ipynb)
models/robustesse/resultats.json      P3-03 : tableau version × scénario (lu par notebooks/03_robustesse.ipynb)
models/v1_calibre/                     v1 réentraîné sur le marché calibré (train_v1.py --marche calibre)
models/v1/                             bot v1 (étiquette Git v1) ; seeds_summary.json = v1 sur 3 graines
models/v2/                             bot v2 (étiquette Git v2) ; seed0/ seed1/ seed2/ + version retenue à la racine
models/v3/                             bot v3 (étiquette v3) ; phi2/ phi5/ phi10/ (= graine 0), seed1/ seed2/, robustesse.png
models/v3b/                            bot v3b, actions continues (étiquette v3b)
models/v4/                             bot v4, simulateur adverse (étiquette v4) ; evals/, comparaison.png
runs/                                  journaux TensorBoard (hors Git) : uv run tensorboard --logdir runs
figures/p1-03_politique_aleatoire.png           simulateur provisoire ; _calibre.png : marché calibré
figures/p1-01_session.png, p1-01_execution.png  calibration
```

## 3. Décisions de modélisation (à reporter dans `docs/mdp.md`, P0-05)

| # | Décision | Raison |
|---|---|---|
| D1 | **État** : `Box(-1, 1, shape=(5,))` = [q/q_max, (T−t)/T, tanh(vol_récente/σ − 1), déséquilibre du flux, tanh(Δmid sur 10 pas / (σ√10))] | conforme à la fiche P1-03 ; l'écart du marché est retiré tant que le simulateur est brownien (constant, sans information) |
| D2 | **Actions** : `Discrete(10)` ; 0–8 = (niveau bid, niveau ask) ∈ {1,2,3}², ordre `itertools.product((1,2,3),(1,2,3))` ; 9 = ne pas coter. Table `ACTIONS` dans `mm_env.py` | fiche P1-03 |
| D3 | **Récompense** : R = (V_t − V_{t−1}) − φ·q_t², V = cash + q·mid. Les frais sont déjà déduits du cash par le simulateur : **ne pas les soustraire une seconde fois** | MDP du site |
| D4 | **Limite d'inventaire** : \|q\| ≤ 0,02 BTC toujours respecté. Au plafond, l'env **retire le côté** qui ferait dépasser (bid à +0,02, ask à −0,02) ; l'agent garde ses 10 actions. **Pas de pénalité, pas de fin anticipée** | contrainte de Guéant–Lehalle–Fernandez-Tapia (2013) et règle de Spooner et al. (2018) ; une pénalité se règle mal (Huang et Ontañón, 2020) ; finir tôt arrêtait les pertes et pouvait être appris |
| D5 | **Fin d'épisode** : uniquement à t = T = 1 000 pas (`terminated=True`, jamais `truncated`) | le temps restant est dans l'état ; tous les épisodes ont la même durée, les métriques sont comparables |
| D6 | **Frais maker = 0** dans le modèle de base. 0,02 % devient un **scénario de stress** (P3-03) | avec 0,02 %, chaque exécution coûte 0,0192 USDT, ~100× le gain d'un demi-écart : tout bot qui cote perd, le meilleur choix est de ne jamais coter. Cohérent avec Avellaneda-Stoikov (sans frais) |
| D7 | **Pas de la grille de cotation** (`tick` du simulateur) ≈ **1/(2k)** : les niveaux 1, 2, 3 encadrent le demi-écart optimal d'A-S (≈ 1/k) | avec la grille au tick réel de Binance (0,01–0,1 USDT) et σ ≈ 8 USDT/√s, le gain d'écart est noyé dans le bruit de prix : rien à apprendre |
| D8 | **φ = 5** USDT/BTC²/pas par défaut | avec φ = 100, la pénalité (~10/épisode) écrasait le gain d'écart (~0,5) : ne pas coter devenait optimal. φ sera re-balayé en P3-02 |
| D9 | Taille d'ordre 0,001 BTC, q_max 0,02 BTC, T = 1 000 pas de 1 s | site |
| D10 | **Volatilité de l'état normalisée par `sigma_ref`** (σ du simulateur à la création, fixe), plus par le σ courant | avec des marchés variés (v3), σ change à chaque épisode : normaliser par le σ courant cacherait à l'agent que le marché est agité. Sans effet quand σ est fixe |
| D11 | **Marchés variés** : `MarketMakingEnv(randomize={"sigma": (0.5, 2.0), "k": (0.6, 1.6)})`, tirage log-uniforme à chaque `reset`, avec le générateur de l'épisode (reproductible). σ et k sont renvoyés dans `info` | P3-02 ; plages : σ de ÷2 à ×2 ; k tel que 1/k reste dans la grille |
| D13 | **Simulateur avec sélection adverse** (v4, `sim/adverse.py`) : flux AR(1) ρ = 0,8 visible dans l'état, prix qui dérive dans le sens du flux (β = 0,4), exécution par traversée du chemin intra-seconde (10 sous-pas) + flux innocent A_u = 0,5 | session réelle : en simulation une exécution rapportait +1,03 USDT/BTC, en réel −0,3 à −2,3 ; déséquilibre réel → prix à 1 s : corrélation +0,24 |
| D14 | **Mode direct multi-actifs** : `--symbol`, tick lu chez Binance, taille en USDT (`--notional`, 50 par défaut), q_max = 20 × taille, règle d'exécution **`file`** par défaut hors BTC (on se place derrière la quantité affichée au meilleur prix ; exécuté quand le volume échangé à notre prix l'a dépassée ; place conservée si le prix ne change pas ; annulations ignorées), plancher de σ = ½ tick | actifs « grand tick » : écart bloqué à un tick, la file d'attente décide des exécutions ; « touche » serait trop optimiste, « traverse » trop pessimiste (exécuté seulement quand tout le niveau est mangé, donc toujours au pire moment) |
| D15 | **Annulations dans la file** (`queue_cancels`, par défaut hors BTC pour les nouvelles sessions) : la baisse de la quantité affichée non expliquée par les transactions fait avancer notre place au prorata de notre position (modèle probabiliste linéaire, comme le ProbQueueModel de hftbacktest) | session PEPE : sans annulations, la file (~114 000 USDT) ne se vidait jamais ; ignorer les annulations est trop pessimiste |
| D16 | **v5 : stratégie de microstructure par événements** (pas d'apprentissage) : se place au meilleur prix et garde sa place ; retire un côté quand le déséquilibre des files I = q_bid/(q_bid+q_ask) passe sous 0,25 (achat) ou au-dessus de 0,75 (vente), le remet au-delà de 0,35 / 0,65 (hystérésis) ; seuils durcis au-delà de 3 ordres de stock, plafond 10 ordres ; améliore d'un tick si l'écart ≥ 2 ticks et couvre les frais | littérature : déséquilibre des files = prédicteur du prochain tick (Gould & Bonart), microprice (Stoikov), OFI (Cont, Kukanov, Stoikov) ; sessions réelles : décider à la seconde fait perdre la file (PEPE) et expose à la sélection adverse (BTC) |
| D17 | **Latence simulée** (`latency_ms`, 100 par défaut) : un ordre n'entre dans la file qu'après la latence ; un ordre annulé reste exécutable pendant la latence | depuis Paris, les ordres mettent de l'ordre de 100 ms à atteindre Binance ; sans latence, la simulation serait trop optimiste |
| D18 | **Frais réels par marché** : comptant 0,1 % par ordre (utilisateur standard), contrats à terme USDⓈ-M 0,02 % (maker) | v5 doit gagner après frais ; seuls les marchés où l'écart dépasse 2 × frais peuvent l'être |
| D19 | **v5b : priorité dans la file** (`max_wait_s`, `improve_one_side`, désactivés dans `MicroConfig`, activés par `bot_micro.py --policy v5b`) : ne pas rejoindre / quitter une file dont l'attente estimée (devant nous / débit au meilleur prix, moyenne exp. 60 s) dépasse 60 s, sauf pour le côté qui réduit le stock ; quand l'écart s'ouvre, améliorer côté par côté (le mieux protégé d'abord) si l'écart restant couvre les frais | Albers et al. 2025 (Binance) : exécution en fin de file −0,78 bp contre −0,06 bp en tête ; Moallemi & Yuan : la place vaut l'ordre de l'écart. Désactivé par défaut pour rejouer les sessions v5 à l'identique |
| D20 | **Choix de l'actif par markout** : score du scan = exécutions/min × (markout à 5 s − frais), et 0 si tick relatif ≤ 2 × frais | grand tick nécessaire (Dayri & Rosenbaum ; Wyart et al.) ; « écart − frais » ignorait la sélection adverse |
| D21 | **Exécution selon la taille** (`size_aware_fills`, activé par `bot_micro.py live` ; `replay --size-fills` pour les anciennes sessions) : le volume échangé à notre prix sert d'abord la file devant nous ; le surplus s'accumule sur notre ordre, exécuté quand il couvre toute sa taille (ou si une transaction traverse notre prix). PnL « réel si tout revendu » (`pnl_liquidation`, frais preneur 0,05 % futures, 0,1 % comptant) affiché chaque seconde | l'ancienne règle exécutait tout l'ordre dès 1 unité au-delà de la file : négligeable à 50 USDT, trop optimiste pour de gros ordres (`--notional`) |
| D22 | **Marchés variés relatifs** : les plages de `randomize` sont des **facteurs** de la valeur de base du simulateur (celle de sa création) | sur le marché calibré (σ = 10,96), des plages absolues (0,5 ; 2,0) auraient ramené σ à l'échelle du simulateur provisoire. Sur `StubMarketSim` (σ = k = 1), facteur = valeur : v3 et v4 sont inchangés au bit près |
| D23 | **φ par marché** : `MarketMakingEnv(phi=None)` prend la clé `phi` de `configs/market.yaml` (**45**) avec `MarketSim`, et **5** avec `StubMarketSim` | φ = 45 redonne sur le marché calibré le même équilibre que φ = 5 sur le provisoire (pénalité = 88 % du PnL de (2,2)) ; avec φ = 5, la règle de décalage ne battait plus (2,2) en récompense |
| D24 | **Simulateur par défaut = `MarketSim.from_config()`** ; `StubMarketSim` reste disponible et sert aux tests rapides et à reproduire v1–v4 | P1-02 ; liste d'intégration, section 3 |
| D26 | **Tests de stress (P3-03)** : le marché est modifié après la création de l'environnement (σ_ref reste nominal, l'agent voit la volatilité monter) ; Avellaneda-Stoikov garde ses σ et k calibrés (`AvellanedaStoikov(env, γ, sigma=, k=)`) ; rejeu réel par épisodes de 300 s (`MarketSim(horizon=)`) | toutes les versions passent par les mêmes scénarios et graines ; le scénario de référence redonne le registre au bit près |
| D25 | **Marché par défaut réglable** : `mm_env.set_default_market("provisoire" \| "calibre")`. `train_v2.py`, `train_v3.py`, `train_v4.py` et `analyse_session.py` fixent `"provisoire"` ; `train_v1.py` prend `--marche` (défaut `provisoire` → `models/v1/`, `calibre` → `models/v1_calibre/`) | relu le 11 décembre : depuis D24, relancer un script d'entraînement réentraînait sur le marché calibré et **écrasait** le dossier de la version d'origine. Vérifié : `train_v1.py` redonne la même table Q au bit près |
| D12 | **Actions continues** (v3b) : `continuous_actions=True` → `Box(-1, 1, (2,))`, niveau = 2 + a ∈ [1, 3], pas d'action « ne pas coter » | P3-02 |

## 4. Contrat du simulateur (`src/finance_project/sim/market.py`, livré le 11 décembre)

`MarketSim` respecte ce contrat (`tests/test_market.py`). Constructeurs : `MarketSim.from_config(**surcharges)`
(brownien calibré ; surcharges pour le stress, par ex. `fee=0.0002`, `sigma=2*σ`) et
`MarketSim.replay(dossier_de_session | MarketData)` (rejeu d'une série réelle ; la série doit couvrir les T pas).

L'environnement accepte n'importe quel simulateur passé par `MarketMakingEnv(sim=MarketSim(...))`
qui respecte cette interface (celle de `sim/stub.py`) :

```python
sim.reset(rng)                       # rng = np.random.Generator fourni par l'env : l'utiliser pour TOUS les tirages
sim.step(bid_level, ask_level) -> {"bid_fill": bool, "ask_fill": bool, "fees": float}
                                     # niveaux 1..3 ou None (pas de cotation) ; delta = niveau * sim.tick
sim.mid, sim.cash, sim.q, sim.value  # USDT, USDT, BTC, cash + q*mid
sim.imbalance                        # dans [-1, 1]
sim.spread                           # USDT
sim.tick, sim.sigma, sim.dt, sim.size, sim.A, sim.k, sim.fee
```

Points à respecter :
- **Ordre dans `step`** : exécutions au mid courant, frais retirés du cash, **puis** le mid bouge
  (le stock porté subit le risque de prix).
- Exécution d'une cotation à δ : probabilité `1 − exp(−A·exp(−k·δ)·dt)`.
- `q` arrondi (`round(q, 9)`) pour éviter 0,019999… au lieu de 0,02.
- Reproductibilité : même `rng` → mêmes résultats (testé par `test_meme_graine_meme_episode`).
- Les tests de `tests/test_env.py` doivent passer avec le nouveau simulateur.

Paramètres de `stub.py` (simulateur provisoire, conservés) :
s0 = 96 000, σ = 1,0 USDT/√s, A = 1,0 /s, k = 1,0 /USDT, tick (pas de grille) = 0,5 USDT, dt = 1 s, fee = 0, size = 0,001 BTC.

## 5. Calibration (P1-01, `configs/market.yaml`, livrée le 11 décembre)

Source : session réelle BTCUSDT du 6 décembre 2026 (`sessions/20261206-162923_v3`, 660 s, 25 744 transactions) ;
Binance n'était pas joignable depuis l'espace d'exécution. **s0 = 46 768,26 ; σ = 10,957 USDT/√s ; A = 1,054 /s ;
k = 0,1419 /USDT ; tick = 3,5 USDT (= 1/(2k)) ; fee = 0 ; φ = 45.** Probabilité d'exécution aux niveaux 1, 2, 3 :
mesurée 0,475 / 0,325 / 0,212, modèle 0,474 / 0,323 / 0,212. Contrôle de cohérence (validation) : rien = 0 ;
(2,2) PnL 5,30, récompense 0,74 ; décalage PnL 4,69, récompense 3,87. À refaire sur une journée complète
(dernière cellule du notebook) depuis un ordinateur connecté.

Spécification d'origine :

Clés attendues, mêmes noms que ci-dessus : `s0, sigma, A, k, tick, dt, fee, size`, plus la source et la date.
- `sigma` en USDT/√s, `k` en 1/USDT, `A` en 1/s, mesurés sur la journée Binance.
- `tick` = **pas de la grille de cotation**, à fixer à ≈ 1/(2k) (D7), et non le tick de cotation de la bourse
  (le garder à part sous une autre clé, par ex. `exchange_tick`, s'il est utile).
- `fee: 0.0` (D6) ; noter 0.0002 sous `fee_stress`.
- Vérification de cohérence : avec ces valeurs, une politique symétrique (2,2) doit gagner un peu,
  et ne pas coter doit donner exactement 0.

## 6. Graines (`configs/seeds.yaml`)

| Usage | Graines | Règle |
|---|---|---|
| Test (registre) | 10000–10099 | **jamais** pour entraîner ni régler |
| Validation (réglages : γ d'A-S, φ, hyperparamètres) | 1000–1099 | |
| Lancements d'entraînement | 0, 1, 2 | épisodes d'entraînement : 100000·(graine+1) + i |
| Bootstrap de l'IC | 0 | |

Lecture : `from finance_project.eval.evaluate import load_seeds` → `load_seeds("test" | "validation" | "train_runs")`.

## 7. Évaluation commune (`evaluate`)

```python
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate
m = evaluate(politique, MarketMakingEnv(), out_dir="models/v0/as", name="v0 Avellaneda-Stoikov")
```

- `politique` : fonction `obs -> action` (int 0–9), ou modèle SB3 (`predict`, déterministe).
  Méthode `reset(seed)` optionnelle, appelée à chaque épisode.
- Sans `seeds` : les 100 graines de test. Écrit `metrics.json` (déterministe, octet par octet),
  `episodes.csv`, `pnl_distribution.png`.
- Métriques : `pnl_mean`, `pnl_std`, `pnl_ci95` (bootstrap), `sharpe_mean` (par séance, non annualisé),
  `q_abs_max_mean`, `q_abs_max_worst`, `q_abs_mean`, `trades_mean`, `fill_rate`, `max_drawdown_mean`,
  `max_drawdown_worst`, `reward_mean`. Le PnL valorise le stock restant au mid (non liquidé).
- `info` renvoyé par `env.step` : `t, mid, q, cash, pnl, n_trades, sigma, k, bid_fill, ask_fill, fees,
  bid, ask` (niveaux réellement cotés après la limite ; réels pour v3b), `bid_blocked, ask_blocked`.
- `evaluate()` accepte aussi les politiques à actions continues (tableau de 2 valeurs).

## 8. Contenu d'un dossier `models/vX/` (appliqué à v1, à reprendre en P2-03)

`config.yaml` (tous les réglages + paramètres de marché), poids (`q_table.npy`, ou `.zip` SB3),
`metrics.json`, `episodes.csv`, `pnl_distribution.png`, `learning_curve.png`, `notes.md`
(ce qui change, hypothèse, réglages et pourquoi, tableau comparatif, lecture, limites).

## 9. Registre des résultats (100 graines de test, simulateur provisoire, frais 0)

| Version | PnL moyen (USDT) | IC 95 % | Sharpe | \|q\| moyen | \|q\| max moyen | Récompense |
|---|---|---|---|---|---|---|
| Aléatoire (contrôle) | 0,512 | [0,447 ; 0,574] | 1,80 | 0,0084 | 0,0183 | −0,009 |
| v0 naïf ±1 | 0,457 | [0,393 ; 0,520] | 1,54 | 0,0089 | 0,0192 | −0,111 |
| v0 naïf ±2 | 0,638 | [0,572 ; 0,702] | 2,32 | 0,0082 | 0,0184 | 0,131 |
| **v0 Avellaneda-Stoikov (γ = 0,001)** | 0,580 | [0,569 ; 0,591] | **10,19** | **0,0011** | **0,0071** | **0,565** |
| **v1 Q-learning** | 0,609 | [0,588 ; 0,630] | 5,91 | 0,0026 | 0,0095 | 0,552 |
| v1, moyenne 3 graines | 0,609 ± 0,003 | | 6,22 ± 0,60 | 0,0025 | 0,0088 | 0,557 ± 0,010 |
| v2 DQN (graine 0, retenue) | 0,600 | [0,575 ; 0,626] | 4,84 | 0,0032 | 0,0115 | 0,507 |
| v2, moyenne 3 graines | 0,600 ± 0,040 | | 4,15 ± 1,05 | 0,0041 | 0,0133 | 0,450 ± 0,083 |
| **v3 PPO φ = 10 (graine 2, retenue)** | 0,594 | [0,574 ; 0,614] | **6,08** | **0,0024** | 0,0088 | 0,546 |
| v3, moyenne 3 graines | 0,604 ± 0,014 | | 5,00 ± 1,03 | 0,0032 | 0,0108 | 0,511 ± 0,041 |
| v3b PPO continu (1 graine) | **0,622** | [0,601 ; 0,643] | 5,82 | 0,0027 | 0,0095 | 0,564 |

Marché calibré (P1-01), φ = 45 — **ne pas comparer aux lignes ci-dessus** (autre marché, autre échelle de PnL) :

| Version | PnL moyen (USDT) | IC 95 % | Sharpe | \|q\| moyen | \|q\| max moyen | Récompense |
|---|---|---|---|---|---|---|
| Aléatoire (contrôle) | 3,769 | [3,057 ; 4,470] | 1,27 | 0,0086 | 0,0183 | −1,136 |
| v0 naïf ±1 | 3,239 | [2,581 ; 3,904] | 1,00 | 0,0089 | 0,0189 | −1,830 |
| v0 naïf ±2 | 4,705 | [4,017 ; 5,391] | 1,42 | 0,0090 | 0,0187 | −0,527 |
| **v0 Avellaneda-Stoikov (γ = 3,2·10⁻⁵)** | 4,350 | [4,210 ; 4,491] | **6,00** | 0,0015 | 0,0083 | **4,140** |

| v1-calibre Q-learning | 4,186 | [3,879 ; 4,514] | 3,29 | 0,0032 | 0,0110 | 3,356 |

**Règle de passage (P2-03)** : v1 (et v1-calibre) remplace le naïf ±2, pas Avellaneda-Stoikov ; aucune version apprise ne
bat Avellaneda-Stoikov sur le simulateur provisoire, qui est exactement son modèle (`docs/protocole.md`, section 6).

Marchés variés (mêmes 100 graines de test, σ et k tirés) — Sharpe : aléatoire 2,08 ; v1 6,21 ; v2 5,00 ;
v3 6,39 ; v3b 6,41 (`models/v3/robustesse.png`). Toutes les récompenses ci-dessus sont calculées avec φ = 5.

v1, v2, v3 et v3b sont saisis dans le registre du site. **v2 ne bat pas v1** (section 10 bis) ;
**v3 retenu bat v1 de peu, mais pas en moyenne sur 3 graines** (section 10 ter). Repère utile pour v0 : une règle écrite à la main
« long → (3,1), court → (1,3), sinon (2,2) » obtient environ 0,60 de PnL, Sharpe 4,5, récompense 0,51
(graines de validation) ; A-S devrait faire au moins aussi bien.

## 10. Bot v1 — choix retenus (P2-02)

- État discrétisé 5 × 3 × 2 = 30 cases : stock (bornes −0,6/−0,2/0,2/0,6 de q/q_max),
  temps restant (1/3, 2/3), volatilité (vol_rel > 0).
- α : 0,05 → 0,005 linéaire ; **γ = 0,9** (0,99 donnait une courbe instable : ~100 pas de bruit de prix
  par valeur Q) ; ε : 1 → 0,05 sur 70 % de 1 500 épisodes.
- Politique apprise : long → prix de vente serré, court → prix d'achat serré, neutre → (2,2) :
  la logique du prix de réservation d'A-S (`models/v1/policy_map.png`).

## 10 bis. Bot v2 — choix retenus (P3-01)

- DQN de Stable-Baselines3, `MlpPolicy` 64×64, sur les 5 variables continues ; mêmes 10 actions.
- lr 3e-4 constant, tampon 100 000, batch 128, γ = 0,9, ε 1 → 0,02 sur 30 %, réseau cible tous les 2 000 pas,
  300 000 pas par graine (0, 1, 2). Réglages choisis sur la validation (7 essais, `models/v2/notes.md`).
- **Récompense × 1 000 pendant l'entraînement seulement** (`TrainingEnv`) ; évaluation en USDT.
- **Choix du modèle : meilleur point de validation** (30 graines, tous les 25 000 pas). Sans cela, le DQN
  se dégrade en fin d'entraînement : le bruit q·Δmid vaut ~10× le gain moyen par pas.
- Résultat : même PnL que v1, Sharpe plus faible, 8× plus de dispersion entre graines. Raison : dans le
  simulateur provisoire, déséquilibre et tendance sont du bruit par construction. À retester sur données
  réelles (P1-02) : c'est là que l'hypothèse de v2 peut se vérifier.
- Charger le modèle : `from finance_project.agents.dqn import load` → `load("models/v2/model.zip")`,
  utilisable directement par `evaluate()`.
  **Toujours passer par ce `load()`, jamais par `DQN.load` directement** : sur macOS, torch 2.15 n'arrive pas
  à lire les poids en flux depuis le zip (« PytorchStreamReader failed reading file .data/serialization_id ») ;
  `load()` les lit d'abord en mémoire. Même règle pour les modèles PPO de v3.

## 10 ter. Bots v3 et v3b — choix retenus (P3-02)

- PPO de Stable-Baselines3, 4 environnements parallèles × 1 024 pas par mise à jour, lr 3e-4, 10 epochs,
  batch 256, γ = 0,9, λ = 0,95, entropie 0,01, réseau 64×64, 300 000 pas par graine.
- **Récompense normalisée par `VecNormalize`** (récompense seule, pas l'état) : seul réglage qui a aidé PPO
  parmi 8 essais (`models/v3/notes.md`). Rien à recharger à l'inférence.
- Entraînement **et** validation sur marchés variés (D11) ; meilleur point de validation conservé.
- **φ = 10** retenu parmi {2, 5, 10} au **Sharpe** de validation (la récompense dépend de φ, elle ne compare
  pas des φ différents). L'évaluation de toutes les versions garde φ = 5 pour que la colonne récompense
  reste comparable.
- Version retenue : graine 2 (meilleure en validation). Charger : `from finance_project.agents.ppo import load`.
- v3b : mêmes réglages, actions continues (D12), graine 0. Charger avec `ppo.load`, évaluer avec
  `MarketMakingEnv(continuous_actions=True)`.
- Lecture : v3 retenu a le meilleur Sharpe et le plus petit stock, v3b le meilleur PnL ; mais PPO est
  sensible à la graine (Sharpe 4,02 / 4,90 / 6,08) et v1 reste le plus régulier. Toutes les politiques qui
  gèrent leur stock restent robustes sur marchés variés.

## 10 quater. Simulation en direct avec argent fictif (P4-04)

- `uv run python scripts/paper_live.py live [--plot] [--policy v3]` : flux public Binance
  (`btcusdt@bookTicker` + `btcusdt@aggTrade`, sans clé, sans compte, **aucun ordre envoyé**), 10 000 USDT fictifs.
  Dépendances ajoutées : `websockets`, et `truststore` pour que Python utilise les certificats du système
  (sur macOS, le Python de uv ne les lit pas : `SSLCertVerificationError`). La vérification TLS reste active.
- Une seconde = un pas, comme à l'entraînement. L'état est construit exactement comme dans `MarketMakingEnv`
  (test `test_etat_identique_a_l_environnement`) ; le déséquilibre vient des quantités au meilleur prix.
- **Exécution simulée** : le bid affiché pendant une seconde est exécuté si une transaction réelle
  vendeuse (`m = true`) a lieu à un prix ≤ bid ; l'ask si une transaction acheteuse a lieu à un prix ≥ ask ;
  au plus 1 exécution de 0,001 BTC par côté et par seconde, au prix affiché. Limite ±0,02 BTC (D4), frais 0 (D6).
- **Mise à l'échelle** : chauffe de 60 s pour mesurer σ_réel (écart type des variations du mid sur 1 s) ;
  ensuite unité de cotation = σ_réel/2 (même proportion qu'à l'entraînement : 0,5 pour σ = 1) et l'état
  est normalisé par σ_réel (D10). Prix arrondis au tick de la bourse (0,01).
- Session enregistrée dans `sessions/<date>_<bot>/` : `market.csv`, `trades.csv`, `bot.csv`, `meta.json`,
  `session.png`. `replay <dossier>` la rejoue **à l'identique** hors connexion (vérifié) ; `--policy v1`
  rejoue un autre bot sur le même marché ; `--speed 20 --plot` pour la démo.
- Limites (à dire à l'oral, P4-03) : pas de file d'attente (une exécution dès qu'un prix traverse, même
  si d'autres ordres étaient devant), pas d'impact de nos ordres, latence ignorée, quantité des
  transactions ignorée. Le PnL fictif est donc **optimiste**.
- **Session réelle du 6 décembre 2026, 16:29–16:40** (`sessions/20261206-162923_v3/`) : BTC ≈ 46 700 USDT,
  σ mesuré 15,3 USDT/√s, 25 744 transactions réelles. v3 : **−0,21 USDT**, 80 exécutions, stock maîtrisé
  (|q| moyen 0,0022 BTC). Rejeu hors connexion identique (critère de P4-04 rempli).
- **Résultat principal : la sélection adverse, chiffrée.** Gain par exécution mesuré contre le mid juste après :
  **+1,03 USDT/BTC dans le simulateur, −0,3 à −2,3 USDT/BTC sur le vrai marché** pour les 5 bots. Dans le
  simulateur, l'exécution est indépendante du mouvement du prix ; en réel, on est exécuté parce que le prix
  traverse la cotation. Une cotation symétrique (2,2) finit à +2,39 USDT, mais uniquement grâce à un stock
  vendeur ≈ 0,013 BTC tenu pendant une baisse de 70 USDT (pari directionnel). Une session = un tirage.

## 10 quinquies. Bot v4 — sélection adverse (après P4-04)

- PPO avec les réglages de v3 (φ = 10, marchés variés), entraîné dans `AdverseMarketSim` ; 3 graines, choix au
  Sharpe de validation (graine 2). Charger : `ppo.load("models/v4/model.zip")` ; `paper_live.py --policy v4`.
- Test, simulateur adverse : **v4 Sharpe 3,49** (3 graines : 2,84 ± 0,62) ; règle « flux » à la main 3,23 ;
  v3 0,93 ; v1 0,27 ; v2 0,04. Ancien simulateur : v4 4,15 (v3 6,08).
- Session Binance rejouée : v4 +0,86 USDT, perte par exécution divisée par deux (−0,77 contre −1,67 pour v3) ;
  son décalage suit le flux (corrélation −0,88). Le PnL positif vient surtout du stock : à confirmer.
- Carte de politique stock × flux (`models/v4/policy_map.png`) : frontière en diagonale = prix de réservation
  corrigé du flux. **Figure la plus parlante pour l'oral (P4-02).**

## 10 sexies. Changer d'actif (recherche du 6 décembre)

- BTCUSDT est un actif « petit tick » (0,01 pour ~47 000) : pas d'écart à capturer, sélection adverse forte,
  concurrence des teneurs de marché les plus rapides. Les actifs « grand tick » (écart bloqué à un tick qui pèse
  lourd dans le prix) laissent un écart réel, mais la priorité dans la file d'attente compte.
- `scripts/choisir_actif.py` classe les paires USDT liquides par écart relatif ; `paper_live.py live --symbol X`
  lance une session (file d'attente, ordres de 50 USDT).
- **Classement réel du 6 décembre 2026 vers 17 h** (`docs/actifs_classement_20261206.csv`), paires ≥ 20 M USDT/24 h :
  PEPEUSDT tick 28 bp, écart 28 bp (1 tick), 98 M ; ENAUSDT 10,7 bp ; ADAUSDT 7,7 bp ; ALGOUSDT 7,6 bp ;
  NEARUSDT 3,3 bp (89 M) ; DOGEUSDT 2,0 bp ; SOLUSDT 1,6 bp (369 M) ; **BTCUSDT 0,002 bp** (2 316 M).
  L'écart relatif de PEPE est ~14 000 fois celui de BTC.
- **Session réelle PEPE (v4, 18:59–19:10)** : 0 exécution. Écart toujours 1 tick ; file au meilleur prix
  ≈ 114 000 USDT par côté pour un ordre de 50 USDT ; v4 alterne ses niveaux et perd sa place.
  Rejeu avec annulations (D15) : 1 à 19 exécutions selon le bot, PnL de −1,4 à +0,3 USDT (bruit).
  **Le déséquilibre des files annonce le sens du prochain mouvement dans 96 % des cas à 1 s** (92 % à 5 s) :
  le signal existe, mais en profiter demande la priorité dans la file, donc la vitesse.
- **Conclusion pour l'oral** : BTC (petit tick) → la sélection adverse mange l'écart ; PEPE (grand tick) →
  l'écart est réel mais réservé aux premiers de la file. Un bot qui décide chaque seconde ne gagne ni l'un
  ni l'autre ; les deux sessions montrent ce qu'il faudrait (vitesse, priorité, signal de file). Les frais maker à 0 (D6) existent :
  Binance.US les applique sur toutes ses paires au comptant depuis avril 2026.

## 10 septies. Bot v5 — teneur de marché de microstructure (après les sessions réelles)

- `src/finance_project/live/micro.py` (`MicroTrader`) : réagit à chaque mise à jour du meilleur prix et à chaque
  transaction ; file d'attente avec annulations (D15) et latence (D17) ; frais (D18). Stratégie D16.
- Choix du marché : `scripts/scan_marche.py` écoute 11 paires au comptant et 9 contrats à terme pendant 3 min et
  classe par exécutions/min × gain net après frais. Les contrats à terme (0,02 % de frais maker) sont a priori
  plus favorables que le comptant (0,1 %).
- `scripts/bot_micro.py live --symbol X [--market futures] --plot` : chaque exécution s'affiche à la milliseconde
  (sens, prix, attente dans la file, stock, PnL) ; session dans `sessions_v5/` ; `replay` identique hors connexion,
  avec possibilité de changer frais et latence pour tester la robustesse.
- **Flux des contrats à terme (migration Binance 2026)** : le carnet (`@bookTicker`) passe par
  `wss://fstream.binance.com/public/…` et les transactions (`@aggTrade`) par `wss://fstream.binance.com/market/…` ;
  une connexion sans chemin ne reçoit plus les transactions. v5 et `scan_marche.py` ouvrent les deux.
- Premier scan (7 décembre, 8 h 40, comptant seulement fiable) : seul PEPEUSDT a un gain net positif après frais
  au comptant (écart 27 bp − 20 bp de frais = +7 bp, ~2 exécutions/min estimées) ; le signal de déséquilibre est
  juste dans 66 à 95 % des cas selon la paire ; ADAUSDT en contrats à terme : écart 7,7 bp − 4 bp de frais = +3,7 bp
  (volume à remesurer après correction).
- Limite connue : un rejeu des sessions enregistrées à la seconde ne permet pas de juger v5 (ses ordres y restent
  figés une seconde) ; seules les sessions par événements comptent.

## 10 octies. Bot v5b — priorité dans la file, choix de l'actif par markout (10 décembre)

- Recherche bibliographique et détail des changements : `docs/v5b_pour_quentin.md`. Décisions D19, D20.
- Scan du 10 décembre (3 min, 24 marchés) : **seul ADAUSDT futures** a un score positif (tick 7,6 bp, markout
  +3,8 bp, +1,8 bp par exécution après frais, ~0,1–0,2 exécution/min) ; PEPE comptant a un bon markout (+13,8 bp)
  mais une file de 175 000 USDT qui ne tourne pas. Sur les petits ticks, markout ≈ 0 ou négatif.
- Correctif : le scan n'affichait aucune paire au comptant (`stream.binance.com:9443` injoignable, échec pris pour
  la fin de l'écoute) ; adresse de secours `data-stream.binance.vision`.
- Session réelle ADAUSDT futures (15 min, `sessions_v5/20261210-085705_v5b_futures_ADAUSDT/`) : la 1re version de
  v5b a fini à −0,28 USDT, bloquée avec son stock (la règle d'attente coupait aussi la vente) → **exception : le côté
  qui réduit le stock reste toujours en file** (D19). Rejeu des mêmes événements : v5 46 exéc., −0,12 USDT ;
  v5b 60 s 12 exéc., stock 0, +0,03 ; v5b 300 s 41 exéc., +0,18 (gros stock). Une session : pas de conclusion.
- Point ouvert : le seuil `--wait` (60 s) est à régler par rejeu sur plusieurs sessions ADA futures.
- D21 (exécution selon la taille) : rejeu de la session ADA avec `--size-fills` : 10 exéc. au lieu de 12,
  +0,05 USDT à 50 USDT par ordre ; `replay --notional N` rejoue avec des ordres plus gros. Une seule session :
  ne pas augmenter la taille avant d'avoir montré un gain positif sur plusieurs sessions.

## 11. Ce que les tâches restantes doivent en tenir compte

- **P0-05, P1-01, P1-02 : faits** (11 décembre). Voir `docs/integration_travaux_quentin.md` pour ce qui reste
  à refaire côté agent.
- **Réentraîner sur le marché calibré** (versions `-calibre`) : **v1 fait** (`train_v1.py --marche calibre`,
  `models/v1_calibre/`, Sharpe 3,29). Pour v2 à v4, retirer d'abord la ligne `set_default_market("provisoire")`
  du script (D25) et changer son dossier de sortie, sinon le dossier d'origine est écrasé ; φ = 45 est alors pris
  automatiquement ; pour v3, **multiplier le balayage de φ par 9** (`sweep --phi 18`, `45`, `90` au lieu de 2, 5, 10) ;
  v4 reste sur `AdverseMarketSim` (échelle du provisoire) tant qu'il n'est pas recalé.
  Attention : les sous-commandes `report` réévaluent les modèles sur le simulateur par défaut ; les lancer
  **après** le réentraînement, sinon un modèle du provisoire est évalué sur le marché calibré.
- **Direct (P4-04)** : après réentraînement, `PaperConfig.grid_ratio` = tick/σ = 3,5/10,96 ≈ 0,32 (0,5 aujourd'hui).
- **P2-01 (v0)** : `src/finance_project/agents/baselines.py`, politiques `obs -> action` :
  - naïf ±1 = action 0 ; naïf ±2 = action 4 (constantes) ;
  - A-S : q = obs[0]·q_max, T−t = obs[1]·T·dt ; r = s − q·γ·σ²·(T−t) ;
    demi-écart = ½[γσ²(T−t) + (2/γ)ln(1+γ/k)] ; δ_bid = (s − r) + demi-écart, δ_ask = (r − s) + demi-écart ;
    niveaux = arrondi(δ/tick) borné à [1, 3] ; σ, k, tick lus sur `env.unwrapped.sim`.
  - γ choisi sur les graines de **validation** ; évaluer avec `evaluate`, ranger dans `models/v0/<variante>/`,
    saisir au registre du site.
- **P2-03** : `scripts/compare.py` peut lire tous les `models/*/metrics.json` ; format section 8.
- **P2-04 (plot_episode)** : tout ce qu'il faut est dans `info` (section 7).
- **P3-03 (stress)** : scénarios via les paramètres du simulateur : `fee=0.0002`, `sigma×2`, `k` ou `A` réduits.
  Politiques à passer : v1 (`QTablePolicy.load("models/v1/q_table.npy")`), v2 (`dqn.load("models/v2/model.zip")`),
  v3 (`ppo.load("models/v3/model.zip")`), v3b (`ppo.load("models/v3b/model.zip")` avec `continuous_actions=True`).
  Hors échantillon : la deuxième journée réelle doit passer par le simulateur de rejeu (P1-02).
- **P4-01 (tableau final)** : lire `models/*/metrics.json` et `models/*/seeds_summary.json` (moyenne ± écart
  entre graines) ; montrer aussi `models/v3/robustesse.png`.
- **P4-04, étape 5 (relecture)** : rejouer `sessions/20261206-162923_v3` (`paper_live.py replay`) : la ligne
  « Identique à la session en direct : oui » valide le critère ; `analyse_session.py` refait la comparaison.
- **P4-03 (limites)** : la limite « sélection adverse » est chiffrée sur données réelles
  (`sessions/20261206-162923_v3/notes.md`, `analyse.png`) : à reprendre telle quelle dans la diapositive.
- **P5-03 (démo)** : la session enregistrée se rejoue hors connexion (`replay … --speed 20 --plot`) : plan B prêt.
- **P4-01 / P4-02** : ajouter v4 au tableau final et montrer `models/v4/comparaison.png` et `policy_map.png`
  (stock × flux), plus parlants que la carte de v3.
- **P1-01 / P1-02** : la calibration devrait aussi estimer la corrélation flux → prix (D13 : β) et la part
  d'exécutions par traversée, pour remplacer les valeurs choisies de `sim/adverse.py`.
- **P4-02 (carte de politique de v3)** : déjà faite, `models/v3/policy_map.png` ; `dqn.policy_grid(model)` marche
  aussi pour un modèle PPO discret. À comparer à la logique du prix de réservation.

## 12. Points ouverts

- Les chiffres de v1 à v4 viennent de `stub.py` ; le marché calibré est livré mais ces versions n'y sont pas
  encore réentraînées. La calibration repose sur 11 minutes de données : à refaire sur une journée complète.
- Le bit de volatilité de v1 est inutile tant que σ est constant dans le simulateur.
- **Hors échantillon (9 décembre, 24 h)** : σ 7,3 au lieu de 11,0 USDT/√s ; **le modèle d'exécution calibré surestime les
  exécutions de 2,3 à 3,4 fois** (0,20 / 0,11 / 0,06 mesurées contre 0,47 / 0,32 / 0,21) ; classement des bots inchangé
  (A-S, v3, v1 en tête), PnL divisé par 2,2 à 3,1 avec les exécutions réelles. Recalibrer sur plusieurs journées.
- **P3-04 (option, exécution optimale, `models/execution/`)** : PPO retrouve la trajectoire d'Almgren-Chriss (objectif
  302,5 USDT, identique à l'optimum) ; TWAP 327,9 ; vente immédiate 1 870. Impact choisi, non calibré.
- **P4-01, P4-02, P4-03** : `notebooks/04_resultats.ipynb`, `scripts/figures_finales.py`, `docs/limites.md`. v3 a le même sens
  de décalage que la formule dans 84 % des cases ; sa politique réagit à la tendance et au déséquilibre (bruit).
- **Relecture P4-04, v4, v5b** : `docs/relecture_p4_lorenzo.md` (tout se reproduit ; le +0,86 de v4 en réel vient du stock).
- **P3-03 (robustesse, `notebooks/03_robustesse.ipynb`)** : classement stable sous volatilité ×2 et liquidité ÷ 2 ;
  **avec 0,02 % de frais, toutes les versions perdent** (−10 à −12 USDT par séance sur le provisoire, −1 à −2 sur le
  calibré) ; la chute de 1 % révèle que **v2 et v3b sont en moyenne à découvert** (−0,0017 et −0,0015 BTC sur l'épisode),
  pari directionnel caché ; rejeu de la session du 6 décembre : toutes positives, non départageables (une session de
  11 minutes). Deuxième journée réelle : faite (ligne ci-dessus).
- v0 livré : sur les deux simulateurs browniens, Avellaneda-Stoikov a le meilleur Sharpe. L'intérêt de
  l'apprentissage reste à montrer là où la formule perd ses hypothèses (simulateur adverse, rejeu réel) :
  évaluer v0 sur `AdverseMarketSim` et sur la session rejouée serait la comparaison la plus parlante.
- v3b n'a qu'une graine et sa courbe monte encore : plus de pas ou 3 graines si le temps le permet.
