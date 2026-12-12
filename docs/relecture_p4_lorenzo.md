# Relecture des travaux de Lorenzo après P3 (Quentin, 12 décembre)

Tout a été relancé depuis le dépôt (commit 9cb033a), sans réentraîner.

## P4-04 — simulation en direct avec argent fictif

- `paper_live.py replay sessions/20261206-162923_v3` : v3 −0,209 USDT, 80 exécutions, σ 15,335,
  **« Identique à la session en direct : oui »**. Critère de la tâche rempli (étape 5 validée).
- `analyse_session.py` redonne exactement `analyse.md` (seule l'image change d'octets au rendu).
  Décomposition vérifiée : PnL = part exécutions + part stock pour les 6 bots (v4 : −0,086 + 0,944 = +0,858).
- **À dire à l'oral** : le +0,86 USDT de v4 vient entièrement du stock (+0,94), donc d'un stock vendeur moyen de
  −0,0038 BTC tenu pendant une baisse de 70 USDT, pas de la tenue de marché (−0,09). Même mécanisme que la
  cotation symétrique (+2,39). Lorenzo l'avait noté « à confirmer » : c'est confirmé par sa propre décomposition.

## v4 — sélection adverse

- `models/v4/model.zip` réévalué sur `AdverseMarketSim`, mêmes 100 graines : PnL 0,523429, Sharpe 3,493597,
  |q| max 0,0126, 712,23 exécutions, **identique au bit près** à `metrics.json`.
- Moyenne et écart type des 3 graines (2,77 / 2,27 / 3,49 → 2,84 ± 0,62) exacts.
- Tableau de comparaison (`seeds_summary.json`) relu : la règle « flux » a presque le même Sharpe sur l'ancien
  simulateur (3,227) et sur l'adverse (3,232). J'ai vérifié que ce n'est pas une copie : ce sont deux fichiers
  distincts, avec PnL et exécutions différents (0,574 / 665 contre 0,517 / 767).

## v5 et v5b — microstructure

- Les tests de `micro.py` passent (suite complète : 123 tests).
- `bot_micro.py replay sessions_v5/20261210-085705_v5b_futures_ADAUSDT --quiet` : 12 exécutions, stock final 0,
  +0,0325 USDT, ce qui correspond au chiffre de l'état du projet (« v5b 60 s 12 exéc., stock 0, +0,03 »).
- Le script affiche « Identique à la session en direct : NON ». C'est normal : la session a été enregistrée avec
  la première version de v5b, avant le correctif D19 (le côté qui réduit le stock reste en file). **Suggestion** :
  afficher la raison (version du bot différente de celle de la session) au lieu d'un simple « NON », sinon ce
  message inquiète à la soutenance.
- Une seule session réelle pour v5b : comme Lorenzo l'écrit, pas de conclusion sur le gain.
