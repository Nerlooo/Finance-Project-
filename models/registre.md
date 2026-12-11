# Registre des versions (100 graines de test)

### StubMarketSim — φ d'évaluation : 5

| Dossier | Version | PnL moyen | IC 95 % | Sharpe | Sharpe 3 graines | \|q\| moyen | \|q\| max moyen | Exécutions | Récompense |
|---|---|---|---|---|---|---|---|---|---|
| aleatoire | Aléatoire | 0,512 | [0,447 ; 0,574] | 1,80 |  | 0,0084 | 0,0183 | 570 | -0,009 |
| v0/avellaneda_stoikov | v0 Avellaneda-Stoikov (γ = 0.001), simulateur provisoire | 0,580 | [0,569 ; 0,591] | 10,19 |  | 0,0011 | 0,0071 | 558 | 0,565 |
| v0/naif_1 | v0 naïf ±1, simulateur provisoire | 0,457 | [0,393 ; 0,520] | 1,54 |  | 0,0089 | 0,0192 | 898 | -0,111 |
| v0/naif_2 | v0 naïf ±2, simulateur provisoire | 0,638 | [0,572 ; 0,702] | 2,32 |  | 0,0082 | 0,0184 | 608 | 0,131 |
| v1 | v1 Q-learning | 0,609 | [0,588 ; 0,630] | 5,91 | 6,22 ± 0,60 | 0,0026 | 0,0095 | 599 | 0,552 |
| v2 | v2 DQN (graine 0) | 0,600 | [0,575 ; 0,626] | 4,84 | 4,15 ± 1,05 | 0,0032 | 0,0115 | 639 | 0,507 |
| v3 | v3 PPO (φ = 10, graine 2) | 0,594 | [0,574 ; 0,614] | 6,08 | 5,00 ± 1,03 | 0,0024 | 0,0088 | 568 | 0,546 |
| v3b | v3b PPO actions continues (φ = 10) | 0,622 | [0,601 ; 0,643] | 5,82 |  | 0,0027 | 0,0095 | 594 | 0,564 |

### MarketSim — φ d'évaluation : 45

| Dossier | Version | PnL moyen | IC 95 % | Sharpe | Sharpe 3 graines | \|q\| moyen | \|q\| max moyen | Exécutions | Récompense |
|---|---|---|---|---|---|---|---|---|---|
| aleatoire_calibre | Aléatoire (marché calibré) | 3,769 | [3,057 ; 4,470] | 1,27 |  | 0,0086 | 0,0183 | 599 | -1,136 |
| v0_calibre/avellaneda_stoikov | v0 Avellaneda-Stoikov (γ = 3.2e-05), marché calibré | 4,350 | [4,210 ; 4,491] | 6,00 |  | 0,0015 | 0,0083 | 607 | 4,140 |
| v0_calibre/naif_1 | v0 naïf ±1, marché calibré | 3,239 | [2,581 ; 3,904] | 1,00 |  | 0,0089 | 0,0189 | 939 | -1,830 |
| v0_calibre/naif_2 | v0 naïf ±2, marché calibré | 4,705 | [4,017 ; 5,391] | 1,42 |  | 0,0090 | 0,0187 | 641 | -0,527 |
| v1_calibre | v1 Q-learning (marché calibré) | 4,186 | [3,879 ; 4,514] | 3,29 |  | 0,0032 | 0,0110 | 562 | 3,356 |

### AdverseMarketSim — φ d'évaluation : 5

| Dossier | Version | PnL moyen | IC 95 % | Sharpe | Sharpe 3 graines | \|q\| moyen | \|q\| max moyen | Exécutions | Récompense |
|---|---|---|---|---|---|---|---|---|---|
| v4 | v4 PPO, simulateur adverse | 0,523 | [0,479 ; 0,567] | 3,49 | 2,84 ± 0,62 | 0,0038 | 0,0126 | 712 | 0,409 |
