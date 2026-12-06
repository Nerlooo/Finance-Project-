# Session en direct du 6 décembre 2026 — bot v4, Binance PEPEUSDT, argent fictif

- 18:59:21 → 19:10:26 (CET) : 60 s de chauffe + 600 s de cotation, ordres de 50 USDT (14,4 M PEPE),
  règle d'exécution « file » sans annulations (modèle enregistré avec la session).
- Résultat : **0 exécution**, PnL 0. Rejeu hors connexion identique.

## Ce que montre le marché (mesures sur la session)

| Mesure | PEPEUSDT |
|---|---|
| Écart | **toujours 1 tick** (1e-8 pour ~3,5e-6, soit 28 bp) |
| File au meilleur prix (médiane) | ≈ 114 000 USDT au bid, ≈ 116 000 USDT à l'ask |
| Volume échangé au meilleur prix en 10 min | 157 000 USDT au bid, 492 000 USDT à l'ask |
| Changements du meilleur bid | 27 en 11 minutes |
| Déséquilibre des files → sens du prochain mouvement | **96 % de bon sens à 1 s** (27 mouvements), 92 % à 5 s, 82 % à 10 s |

## Pourquoi v4 n'a jamais été exécuté

1. **File d'attente** : notre ordre de 50 USDT se place derrière ~114 000 USDT ; il faut que tout ce volume
   s'échange à notre prix avant notre tour, et chaque changement de prix nous renvoie en fin de file.
2. **v4 alterne ses niveaux** ((3,2), (1,3), (3,1)) : sur PEPE, le niveau 3 tombe un tick derrière le meilleur
   prix. Reculer le côté menacé (sa logique de lecture du flux) fait perdre la place dans la file.
3. Le modèle de file ignorait les annulations (prudent) : sur ce type de carnet, une grande part de la file
   disparaît par annulation.

## Rejeux sur la même session (`queue_cancels` = annulations au prorata de la position)

| Bot | Exécutions sans → avec annulations | PnL avec annulations (USDT) |
|---|---|---|
| v4 | 0 → 1 | −0,22 |
| (1,1) toujours au meilleur prix | 7 → 19 | −1,37 |
| v1 | 4 → 18 | −1,15 |
| v3 | 0 → 2 | −0,58 |
| règle « retirer le côté menacé » (seuil 0,6) | 2 | +0,29 (+14 bp par exécution) |

## Lecture

- **Le signal est là, la vitesse manque.** Sur un actif « grand tick », le déséquilibre des files annonce le
  prochain mouvement presque à coup sûr (96 %), bien plus que sur BTC (corrélation +0,24). Mais en profiter
  demande d'être en tête de file : y entrer tôt et ne retirer son ordre qu'au dernier moment. Un bot qui
  décide une fois par seconde, avec 50 USDT derrière 114 000 USDT, n'y arrive pas.
- **BTC et PEPE montrent les deux visages de la microstructure** : sur BTC (petit tick), la sélection adverse
  mange l'écart ; sur PEPE (grand tick), l'écart est réel mais réservé à ceux qui ont la priorité dans la file.
- Trop peu d'exécutions pour conclure sur un gain (1 à 19 selon le bot) : les PnL ci-dessus sont du bruit.
