# P1-04 — Note de relecture pour Quentin

Livrable : `src/finance_project/eval/evaluate.py` · Graines : `configs/seeds.yaml`

## Utilisation (pour P2-01 et toutes les versions)

```python
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate

metrics = evaluate(ma_politique, MarketMakingEnv(), out_dir="models/v0/naif_1tick", name="v0 naïf ±1")
```

- `ma_politique` : une fonction `obs -> action`, ou un modèle Stable-Baselines3 (`predict`, en déterministe).
  Si elle a une méthode `reset(seed)`, elle est appelée à chaque épisode.
- Sans argument `seeds`, ce sont les **100 graines de test** de `configs/seeds.yaml` (10000 à 10099).
  Pour régler γ (Avellaneda-Stoikov) ou φ : `seeds=load_seeds("validation")`, jamais les graines de test.
- Fichiers écrits : `metrics.json`, `episodes.csv` (une ligne par graine), `pnl_distribution.png`.

## Définition des métriques (à vérifier)

| Métrique | Définition | Unité |
|---|---|---|
| pnl | V_final − V_initial, V = cash + q·mid (stock restant valorisé au mid, non liquidé) | USDT |
| sharpe | moyenne(ΔV) / écart type(ΔV) · √(nb de pas), par séance, non annualisé | — |
| q_abs_max / q_abs_mean | max et moyenne de \|q\| sur l'épisode | BTC |
| n_trades | nombre d'exécutions | — |
| fill_rate | exécutions / cotations posées (un côté coté pendant un pas = 1), agrégé sur tous les épisodes | — |
| max_drawdown | plus forte baisse de V depuis son plus haut | USDT |
| pnl_ci95 | IC 95 % du PnL moyen, bootstrap percentile, 10 000 tirages, graine fixe | USDT |

## Étape 5 : recalculer une métrique à la main

1. Ouvrir `models/aleatoire/episodes.csv`, ligne `seed = 10000`.
2. Rejouer l'épisode à la main (c'est ce que fait `test_recalcul_a_la_main_sur_un_episode`) :
   `env.reset(seed=10000)`, `RandomPolicy().reset(10000)`, puis `env.step(...)` jusqu'à la fin,
   en notant `info["pnl"]` à chaque pas.
3. Vérifier : PnL = dernière valeur − première, drawdown = max(plus haut − valeur), taux d'exécution = exécutions / cotations.

## Critère d'acceptation

« Deux lancements avec les mêmes graines donnent exactement le même metrics.json » :
`test_critere_meme_graines_meme_metrics_json` compare les deux fichiers octet par octet.
Pour cela : aucune date dans le fichier, bootstrap à graine fixe, valeurs arrondies à 6 décimales.

## Référence de contrôle : politique aléatoire (models/aleatoire/)

PnL moyen +0,51 USDT, IC 95 % [0,45 ; 0,57], Sharpe 1,80, |q| moyen 0,0084 BTC (frais 0, voir docs/etat_du_projet.md).
Toute version qui ne fait pas mieux que ça a un problème.
