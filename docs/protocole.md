# Protocole de versionnage et de comparaison (P2-03)

Écrit à deux (fil A et fil B). Le fil rouge de l'oral est l'amélioration du bot de version en version :
ce protocole fixe ce qu'est une version, comment on la mesure et quand on dit qu'elle est meilleure.

## 1. Une version = un dossier `models/vX/` et une étiquette Git

| Fichier | Contenu | Obligatoire |
|---|---|---|
| `config.yaml` | tous les réglages de l'agent, `env` (T, q_max, φ) et `marche` (simulateur et paramètres) | oui |
| poids | `q_table.npy` (v1), `model.zip` (Stable-Baselines3) ; rien pour v0 (formules) | oui sauf v0 |
| `metrics.json` | sortie de `evaluate()` sur les 100 graines de test | oui |
| `episodes.csv` | une ligne par graine de test, pour recalculer à la main | oui |
| `pnl_distribution.png` | écrit par `evaluate()` | oui |
| `learning_curve.png` | entraînement et validation | si l'agent apprend |
| `policy_map.png` | action choisie selon le stock et le temps (ou le flux) | recommandé |
| `seeds_summary.json` | même réglage sur les 3 graines d'entraînement (0, 1, 2) : moyenne et écart type | dès v1 |
| `notes.md` | ce qui change, hypothèse, réglages et pourquoi, tableau, lecture, limites | oui |

Plusieurs variantes d'une même version : un sous-dossier par variante (`models/v0/naif_1/`,
`models/v0/avellaneda_stoikov/`). Les graines et les balayages restent dans des sous-dossiers
`seedN/` et `phiN/`.

**Étiquette Git annotée** `vX` sur le commit qui range `models/vX/`. Une version réentraînée sur le
marché calibré prend le suffixe `-calibre` (`v1-calibre`) : on ne déplace jamais une étiquette déjà poussée.

## 2. Une seule chose change d'une version à la suivante

`notes.md` commence par cette chose (algorithme, état, récompense, marché d'entraînement…). Si deux
choses changent, faire deux versions ou une version intermédiaire.

## 3. Mesure

- Toujours `evaluate()` (P1-04), sur les **100 graines de test** (10000–10099), jamais utilisées pour
  entraîner ni régler.
- Les réglages (γ d'Avellaneda-Stoikov, φ, hyperparamètres, choix de la graine retenue) se font sur
  les **graines de validation** (1000–1099).
- **Même marché** : on ne compare que des résultats obtenus sur le même simulateur avec les mêmes
  paramètres. Depuis le 11 décembre, `metrics.json` porte son marché (clé `market`) ; `scripts/compare.py`
  fait un tableau par marché et refuse de comparer deux marchés différents.
- **Même φ d'évaluation** pour toutes les versions d'un marché (5 sur le simulateur provisoire, 45 sur le
  marché calibré), même si l'agent a été entraîné avec un autre φ (v3 : φ = 10) : la colonne récompense
  reste comparable.
- Un agent qui apprend est entraîné sur 3 graines ; la version rangée est la meilleure **en validation**,
  et le tableau montre aussi la moyenne ± écart type des 3 graines.

## 4. Règle de passage

La version B remplace la version A si, sur le même marché et les mêmes graines de test :

1. le **Sharpe moyen** de B est plus élevé que celui de A ;
2. le **stock maximal moyen** de B ne dépasse pas 1,25 fois celui de A ;
3. l'**IC 95 % du PnL moyen** de B n'est pas entièrement sous celui de A.

Sinon, B peut être gardée pour l'oral, mais `notes.md` explique pourquoi elle ne passe pas.
La règle est appliquée par `uv run python scripts/compare.py --regle A B`.

## 5. Le registre

```bash
uv run python scripts/compare.py --ecrire     # écrit models/registre.md
```

Puis reporter la ligne de la nouvelle version dans le registre du site (onglet Versions).

## 6. Application à v1 contre v0 (simulateur provisoire, 11 décembre)

| | Sharpe | \|q\| max moyen | PnL moyen [IC 95 %] | Verdict |
|---|---|---|---|---|
| v1 contre v0 naïf ±2 | 5,91 > 2,32 | 0,0095 ≤ 0,0230 | 0,609 [0,588 ; 0,630] | **passe** |
| v1 contre v0 Avellaneda-Stoikov | 5,91 ≤ 10,19 | 0,0095 > 0,0089 | 0,609 contre 0,580 | **ne passe pas** |

**Lecture.** v1 bat largement les cotations fixes, mais pas Avellaneda-Stoikov. C'est attendu : le
simulateur provisoire est exactement le modèle d'Avellaneda-Stoikov, dont la formule est optimale et
connaît σ et k, alors que v1 ne voit que 30 cases. v1 gagne un peu plus de PnL, mais avec un stock plus
dispersé. Ce que l'apprentissage doit apporter se verra quand les hypothèses de la formule tombent :
marché calibré, sélection adverse (v4), données réelles.
