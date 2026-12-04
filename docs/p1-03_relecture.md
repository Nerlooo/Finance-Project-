# P1-03 — Note de relecture pour Quentin

Livrable : `src/finance_project/env/mm_env.py`

## Ce qu'il faut vérifier (étape 6 : la récompense correspond au MDP)

1. **Récompense** : `R_t = (V_t − V_{t−1}) − φ·q_t²`, avec `V = cash + q·mid`.
   Les frais sont retirés du cash par le simulateur, donc déjà dans ΔV :
   on ne les soustrait pas une deuxième fois. → À confirmer avec docs/mdp.md.
2. **Actions** : `Discrete(10)`, index 0..8 = (bid, ask) ∈ {1,2,3}×{1,2,3} ticks, 9 = ne pas coter.
3. **Fin d'épisode** : `terminated` si |q| > 0,02 BTC ou t = T = 1 000.
   Fin de séance traitée comme une vraie fin (le temps restant est dans l'état).
4. **État** : `Box(-1, 1, shape=(5,))` : stock, temps restant, volatilité, déséquilibre, tendance (voir l'en-tête de mm_env.py).
5. **info** : `pnl`, `q`, `n_trades` (pour evaluate(), P1-04).

## Contrat attendu de ton MarketSim (P1-02)

L'env tourne pour l'instant sur `src/finance_project/sim/stub.py`. Pour brancher le vrai :
`MarketMakingEnv(sim=MarketSim(...))`. Ton simulateur doit fournir :
`reset(rng)`, `step(bid_ticks, ask_ticks) -> {bid_fill, ask_fill, fees}`
(`None` = pas de cotation), et les attributs `mid, cash, q, value, imbalance, spread, tick, sigma, dt`.
Important : utiliser le `rng` passé à `reset` pour tous les tirages (sinon les graines de P1-04 ne seront pas reproductibles).

## Point de MDP à trancher ensemble

Avec `limit_penalty = 0`, franchir la limite **arrête l'épisode et donc les pertes** :
un agent peut apprendre à exploser la limite exprès pour finir plus tôt
(dans le test aléatoire, les épisodes courts ont les récompenses les moins négatives).
Proposition : `limit_penalty` ≥ la perte attendue du reste de séance, ou bloquer le côté
qui ferait dépasser la limite. À fixer dans docs/mdp.md.

## Résultats

- `uv run pytest tests/test_env.py` : 7 tests verts, dont `check_env` sans avertissement.
- Politique aléatoire, graines 0–9 : PnL moyen −13,2 USDT (écart type 6,6), toutes négatives. Attendu.
- Vitesse : ~29 000 pas/s (sur le simulateur provisoire).
- Paramètres de marché provisoires (σ, A, k, tick) : à remplacer par configs/market.yaml (P1-01).
