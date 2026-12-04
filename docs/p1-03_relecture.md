# P1-03 — Note de relecture pour Quentin

Livrable : `src/finance_project/env/mm_env.py`

## Ce qu'il faut vérifier (étape 6 : la récompense correspond au MDP)

1. **Récompense** : `R_t = (V_t − V_{t−1}) − φ·q_t²`, avec `V = cash + q·mid`.
   Les frais sont retirés du cash par le simulateur, donc déjà dans ΔV :
   on ne les soustrait pas une deuxième fois. → À confirmer avec docs/mdp.md.
2. **Actions** : `Discrete(10)`, index 0..8 = (bid, ask) ∈ {1,2,3}×{1,2,3} ticks, 9 = ne pas coter.
3. **Limite d'inventaire** : |q| ≤ 0,02 BTC toujours respecté. Au plafond, l'env retire
   la cotation du côté qui ferait dépasser (bid à +0,02, ask à −0,02) ; l'agent garde ses 10 actions.
   **Fin d'épisode** : uniquement à t = T = 1 000 (tous les épisodes ont la même durée).
4. **État** : `Box(-1, 1, shape=(5,))` : stock, temps restant, volatilité, déséquilibre, tendance (voir l'en-tête de mm_env.py).
5. **info** : `pnl`, `q`, `n_trades` (pour evaluate(), P1-04).

## Contrat attendu de ton MarketSim (P1-02)

L'env tourne pour l'instant sur `src/finance_project/sim/stub.py`. Pour brancher le vrai :
`MarketMakingEnv(sim=MarketSim(...))`. Ton simulateur doit fournir :
`reset(rng)`, `step(bid_ticks, ask_ticks) -> {bid_fill, ask_fill, fees}`
(`None` = pas de cotation), et les attributs `mid, cash, q, value, imbalance, spread, tick, sigma, dt`.
Important : utiliser le `rng` passé à `reset` pour tous les tirages (sinon les graines de P1-04 ne seront pas reproductibles).

## Décision sur la limite d'inventaire (à reporter dans docs/mdp.md)

Retenu : **retirer le côté qui ferait dépasser la limite**, sans pénalité ni fin anticipée.
- C'est la contrainte du modèle de Guéant, Lehalle et Fernandez-Tapia (2013) : à q = Q,
  le teneur de marché ne cote plus à l'achat. Spooner et al. (2018) font de même :
  au-delà des bornes, seuls les ordres qui ramènent vers 0 sont autorisés.
- Une pénalité invalide-action se règle mal et freine l'exploration
  (Huang et Ontañón, 2020) ; elle ajouterait un hyperparamètre à côté de φ.
- Arrêter l'épisode au franchissement récompensait le fait de finir tôt
  (épisodes courts = récompenses les moins négatives dans le test aléatoire).
- La contrainte est appliquée par l'env : v0 (Avellaneda-Stoikov), Q-learning, DQN et PPO
  la subissent tous de la même façon, sans masquage spécifique à un algorithme.
- φ·q² reste l'incitation « douce » à garder un petit stock ; la limite est le garde-fou dur.

## Résultats

- `uv run pytest tests/test_env.py` : 8 tests verts, dont `check_env` sans avertissement.
- Politique aléatoire, graines 0–9 : 1 000 pas chacune, |q| max = 0,020 BTC. Avec les paramètres actuels (frais 0, voir docs/etat_du_projet.md), PnL moyen +0,41 USDT.
- Vitesse : ~29 000 pas/s (sur le simulateur provisoire).
- Paramètres de marché provisoires (σ, A, k, tick) : à remplacer par configs/market.yaml (P1-01).
- Décisions à jour (frais, grille, φ) : voir docs/etat_du_projet.md.
