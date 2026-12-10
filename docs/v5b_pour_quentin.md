# v5b — ce qui a changé et pourquoi (note pour Quentin)

**Date :** 10 décembre 2026 · **Auteur :** Lorenzo (avec Claude)

Résumé en une phrase : la littérature dit que la tenue de marché ne rapporte que sur les actifs à **grand tick
relatif**, à condition de **payer peu de frais** et d'être **en tête de file** ; le scan mesure maintenant le
gain réel par exécution (markout) au lieu de l'écart, et le bot v5b évite les fins de longues files.

---

## 1. Ce que dit la recherche (sources en bas)

| Constat | Source | Conséquence pour nous |
|---|---|---|
| La concurrence réduit l'écart jusqu'à un gain nul pour le teneur de marché, **sauf si le tick l'en empêche**. Petit tick : gain ≈ 0 ; grand tick : il reste une rente. | Dayri & Rosenbaum (1207.6325) ; Wyart et al. ; 1506.02507 | BTC, ETH (tick 0,002–0,07 bp) sont à exclure. Garder les actifs dont le tick relatif est grand. |
| Le déséquilibre des files prédit le prochain tick **beaucoup mieux sur les actifs à grand tick**. | Gould & Bonart (1512.03492) ; Bieganowski & Ślepaczuk (2602.00776, Binance Futures) | Le signal de v5 (D16) est le bon, sur les bons actifs. |
| Sur les actifs à grand tick, **la place dans la file vaut autant que l'écart**. | Moallemi & Yuan (valeur de la place dans la file) | Il faut chercher la tête de file, pas seulement le meilleur prix. |
| Expérience réelle sur Binance (233 000 ordres) : exécuté en **tête** de file −0,06 bp, en **fin** de file −0,78 bp. Plus un ordre a de chances d'être exécuté, plus il perd ensuite (sélection adverse). Tenue de marché naïve : −0,44 bp par aller-retour même avec rabais maker. | Albers et al. 2025 (2502.18625) | Les frais puis la sélection adverse sont les deux obstacles ; l'écart seul ne dit rien. |
| La rémunération de la liquidité est plus forte sur les petites paires peu liquides, mais les makers y perdent beaucoup lors des krachs. | Riksbank WP 413 ; 2602.00776 | Pas de petites paires sans coupe-circuit (non fait). |

Les chiffres d'Albers et al. ont été lus sur la page HTML de l'article ; à vérifier dans le PDF avant de les
mettre sur une diapositive.

## 2. Changements dans le code

### `scripts/scan_marche.py` — le score devient « bp gagnés par minute »
Nouvelles colonnes (les anciennes sont gardées) :
- `tick_bp` : tick de la bourse / prix (lu dans `exchangeInfo`, comptant et futures) ;
- `tick_ok` : `tick_bp > 2 × frais`. Sinon, même un écart d'un tick ne paie pas les frais d'un aller-retour :
  score forcé à 0 ;
- `markout_bp` : **gain réel** d'un teneur de marché exécuté au meilleur prix, 5 s après
  (achat à p → (mid futur − p)/p ; vente → (p − mid futur)/p, pondéré par le montant). C'est le demi-écart
  capturé **moins** la sélection adverse, ce que « écart − frais » ne voyait pas ;
- `gain_exec_bp = markout_bp − frais` ; `score = exéc/min × gain_exec_bp` (bp par minute), si positif et `tick_ok`.

Ajouts : ALGO, TRX, LTC, CKB en contrats à terme ; les paires absentes de Binance sont ignorées.
**Correctif** : l'adresse `stream.binance.com:9443` ne répond plus depuis notre réseau ; le scan s'arrêtait
alors sans rien dire (en Python 3.12, l'échec de connexion et la fin d'écoute sont la même exception) et
n'affichait **aucune paire au comptant**. Il passe maintenant à `data-stream.binance.vision`, comme le bot.

### `scripts/choisir_actif.py` — filtre des frais
`--fee-bp` (2 par défaut = maker des contrats à terme ; 10 pour le comptant). Nouvelle colonne `net_bps =
tick_bps − 2 × frais` ; score à 0 si négatif.

### `src/finance_project/live/micro.py` — bot v5b (deux règles, désactivées par défaut)
Elles sont **désactivées dans `MicroConfig`** pour que les sessions v5 déjà enregistrées se rejouent à l'identique ;
`bot_micro.py` les active (`--policy v5b`, par défaut).
1. `max_wait_s` (60 s) : attente estimée = quantité devant nous / volume échangé à ce prix par seconde
   (moyenne exponentielle sur `rate_tau_s` = 60 s, règle inactive pendant ce préchauffage). Au-delà, on ne
   rejoint pas la file, ou on la quitte. Raison : en fin de longue file, on n'est exécuté que quand tout le
   niveau est balayé, juste avant un mouvement contre nous. **Exception : le côté qui réduit le stock reste
   toujours en file** (ajoutée après la session ADA, voir § 3 : sans elle, le bot restait bloqué avec son stock).
2. `improve_one_side` : quand l'écart s'ouvre à ≥ 2 ticks, on améliore **côté par côté**, en commençant par le
   côté le mieux protégé par le déséquilibre, si l'écart restant couvre les frais. Avec 2 ticks d'écart (le
   cas fréquent sur un grand tick), v5 ne faisait rien ; v5b entre seul au nouveau niveau, donc **en tête**.

### `scripts/bot_micro.py`
`live --policy v5|v5b --wait 60` ; `replay <session> --policy v5b --wait 30` pour rejouer une session avec un
autre bot ou un autre réglage. Les dossiers de session portent le nom du bot (`…_v5b_futures_ADAUSDT`).

### Règle d'exécution selon la taille et PnL « réel » (ajout du 10 décembre, après-midi)
- `size_aware_fills` : avant, un ordre était entièrement exécuté dès que le volume échangé à son prix dépassait
  la file devant lui, ne serait-ce que d'une unité. C'était négligeable avec 50 USDT, mais trop optimiste avec
  de gros ordres. Maintenant, le surplus au-delà de la file s'accumule sur notre ordre, qui n'est exécuté
  que quand ce surplus couvre toute sa taille (ou quand une transaction traverse notre prix). La règle est
  activée pour toute nouvelle session. Pour les anciennes : `replay --size-fills`, et `--notional 500` pour
  rejouer avec des ordres plus gros.
- La ligne d'état affiche maintenant aussi le **PnL « réel si tout revendu »** : le stock est revendu tout de
  suite au meilleur prix d'achat (ou racheté au meilleur prix de vente), frais de preneur payés. Le PnL
  habituel valorise le stock au mid et bouge à chaque tick (±0,115 USDT par tick pour 3 ordres de 50 USDT
  sur ADA), ce qui le rend trompeur en cours de session.

### Tests
`tests/test_micro.py` : +8 tests (amélioration côté par côté, refus si frais non couverts, file trop longue,
côté qui vide le stock, markout positif / négatif, filtre du tick). **74 tests au total, tous verts** (avec les ajouts de l'après-midi).

## 3. Résultats

### Scan en direct (10 décembre, 3 min, 24 marchés)
| Marché | Paire | Tick (bp) | Markout (bp) | Gain/exéc après frais (bp) | Exéc/min | Score (bp/min) |
|---|---|---|---|---|---|---|
| futures | **ADAUSDT** | 7,63 | +3,8 | **+1,8** | 0,12 | **0,22** |
| comptant | PEPEUSDT | 27,66 | +13,8 | +3,8 | ≈ 0 (file de 175 000 USDT) | 0,01 |
| les 22 autres | | < 2 × frais | −2,9 à +2,2 | < 0 sauf CKB futures (+0,18) | | 0 |

Un premier scan de 2,5 min une heure plus tôt donnait la même chose pour ADA futures (markout +3,8 bp).

**Le markout dépend du moment.** Un scan lancé dans un marché agité (volume au meilleur prix d'ADA futures ×10,
40 000 USDT/min) donnait un markout de −0,7 bp sur ADA futures et −5,4 bp sur PEPE : **tous les scores à 0**.
Ce n'est pas une panne : les transactions balaient des niveaux entiers, et ce sont les ordres en fin de file
qui sont servis, juste avant le mouvement (le cas perdant d'Albers et al.). Un scan suivant, en marché calme,
redonnait +3,8 bp sur ADA futures. Le scan affiche maintenant, pour chaque markout, un intervalle de confiance
à 95 % et le nombre d'exécutions mesurées (`± IC n=…`). Quand rien n'est rentable, il le dit, indique la paire
la moins mauvaise et précise si la perte est significative. Conséquence pratique : relancer le scan juste
avant chaque session, et ne pas lancer le bot quand tous les scores sont à 0.
Lecture : ce que prédit la littérature se voit dans nos données. Sur les petits ticks (BTC, ETH, SOL, XRP),
le markout est proche de zéro ou négatif : la sélection adverse mange l'écart.

### Session réelle sur ADAUSDT futures (10 décembre, 8 h 57, 15 min, frais 2 bp, latence 100 ms)
Dossier : `sessions_v5/20261210-085705_v5b_futures_ADAUSDT/` (52 602 événements, 766 transactions ; écart de
1 tick 99,96 % du temps ; le prix a baissé de 0,1310 à 0,1308, soit −15 bp).

En direct, la **première version** de v5b (sans l'exception de stock) a fait 7 exécutions (5 achats, 2 ventes)
et fini à **−0,28 USDT** avec +1 145 ADA en stock : la règle d'attente lui interdisait aussi la vente qui aurait
vidé le stock, et le prix a baissé. D'où l'exception ajoutée. Les rejeux ci-dessous utilisent le code actuel ;
le rejeu sans option de cette session ne redonne donc plus le résultat du direct (c'est voulu).

| Bot (rejeu des mêmes événements) | Exécutions | Stock final (ADA) | PnL fictif (USDT) |
|---|---|---|---|
| v5 | 46 | +2 289 | −0,12 |
| v5b, attente max 60 s | 12 | **0** | **+0,03** |
| v5b, attente max 300 s | 41 | +1 908 | +0,18 |
| v5b, attente max 1 000 s | 46 | +2 289 | −0,12 (= v5) |

Lecture : chaque exécution rapporte environ +0,009 USDT (demi-tick moins 2 bp de frais, sur 50 USDT) ; le reste
du PnL vient du stock porté pendant la baisse. v5b à 60 s trade 4 fois moins et finit sans stock ; à 300 s il
fait mieux ici, mais en portant un gros stock, donc par chance sur la fin de séance. **Une seule session de
15 min : pas de conclusion statistique.**

### Rejeu des sessions PEPE au comptant (frais 10 bp)
| Session | v5 | v5b 60 s | v5b 300 s |
|---|---|---|---|
| 7 déc. (10 min) | 5 exéc., −0,18 | 1 exéc., +0,02 | 2 exéc., −0,10 |
| 8 déc. (10 min) | 0 | 0 | 0 |
| 9 déc. (10 min) | 1 exéc. (après 105 s de file), −0,12 | 0 | 0 |

Sur PEPE, v5b évite les exécutions en fin de file (celles qui perdent), mais ne trade presque plus : la file
de PEPE au comptant est trop longue pour nous. Le scan conduit à la même conclusion : ADA futures plutôt que PEPE.

## 4. Ce qu'il te faut savoir / ce qui reste

- **Réglage de `--wait` à faire** : sur ADA futures, la file tourne en 500 à 1 000 s, et le markout mesuré
  (toutes exécutions confondues) est positif. 60 s est prudent, peut-être trop. Il faut plusieurs sessions
  ADA enregistrées, puis comparer `replay --policy v5` et `--policy v5b --wait 60|300|1000` : c'est rapide,
  car les rejeux sont exacts. Proposition : 3 ou 4 sessions de 15 à 30 min à des heures différentes.
- Les sessions PEPE des 8 et 9 décembre (`sessions_v5/`) ne sont pas encore dans Git.
- Le markout du scan concerne toutes les exécutions au meilleur prix, quelle que soit la place dans la file :
  il surestime ce que gagne un ordre en fin de file.
- Non fait : coupe-circuit de volatilité (utile seulement si on va vers de petites paires) ; mode
  « retournement » d'Albers et al. (il faut un modèle de prévision).
- Pour P4-03 (limites) : le tableau du scan est une bonne diapositive « pourquoi ADA et pas BTC ».

## Sources
- Albers, Cucuringu, Howison, Shestopaloff — *The Market Maker's Dilemma* (2025) : https://arxiv.org/abs/2502.18625
- Bieganowski, Ślepaczuk — *Explainable Patterns in Cryptocurrency Microstructure* (2026) : https://arxiv.org/abs/2602.00776
- Dayri, Rosenbaum — *Large tick assets: implicit spread and optimal tick size* : https://arxiv.org/abs/1207.6325
- *Liquidity and Impact in Fair Markets* : https://arxiv.org/abs/1506.02507
- Gould, Bonart — *Queue Imbalance as a One-Tick-Ahead Price Predictor* : https://arxiv.org/abs/1512.03492
- Moallemi, Yuan — *A Model for Queue Position Valuation in a Limit Order Book* : https://drupalgsb-test.paas.cc.columbia.edu/sites/default/files-efs/pubfiles/25461/queue-value-2016.pdf
- hftbacktest — *Queue-Based Market Making in Large Tick Size Assets* : https://hftbacktest.readthedocs.io/en/latest/tutorials/Queue-Based%20Market%20Making%20in%20Large%20Tick%20Size%20Assets.html
- Riksbank WP 413 — *Trading volume and liquidity provision in cryptocurrency markets* : https://www.riksbank.se/globalassets/media/rapporter/working-papers/2022/no.-413-trading-volume-and-liquidity-provision-in-cryptocurreny-markets.pdf
