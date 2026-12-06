# Session en direct du 6 décembre 2026 — bot v3, Binance BTCUSDT, argent fictif

- 16:29:23 → 16:40:24 (CET) : 60 s de chauffe + 600 s de cotation, flux public Binance, aucun ordre envoyé.
- σ mesuré pendant la chauffe : 15,3 USDT/√s → unité de cotation 7,67 USDT (niveaux 1, 2, 3 = 7,7 / 15,3 / 23 USDT du mid).
- Marché : BTC autour de 46 700 USDT, hausse brutale de ~300 USDT entre 150 et 240 s, puis baisse ;
  −70 USDT sur la période de cotation. 25 744 transactions réelles enregistrées.
- Résultat de v3 : **−0,21 USDT**, 80 exécutions, stock toujours entre −0,011 et +0,003 BTC.
- **Rejeu hors connexion identique** à la session en direct (critère d'acceptation de P4-04) :
  `uv run python scripts/paper_live.py replay sessions/20261206-162923_v3`.

## Cinq bots sur les mêmes 10 minutes (`analyse.md`, `analyse.png`)

| Bot | PnL (USDT) | Gain par exécution (USDT/BTC) | PnL du stock | \|q\| moyen (BTC) |
|---|---|---|---|---|
| v3 | −0,21 | −1,67 | −0,08 | 0,0022 |
| **v4** (simulateur adverse, ajouté ensuite) | +0,86 | −0,77 | +0,94 | 0,0039 |
| v1 | −0,87 | −0,31 | −0,83 | 0,0021 |
| v2 | −0,04 | −2,28 | +0,31 | 0,0035 |
| v3b | −0,37 | −0,91 | −0,28 | 0,0028 |
| symétrique (2,2) | +2,39 | −0,79 | +2,47 | 0,0131 |
| *v3 dans le simulateur* | | *+1,03* | | |

## Lecture

1. **Sélection adverse, chiffrée.** Dans le simulateur, une exécution rapporte en moyenne +1,03 USDT/BTC
   par rapport au mid juste après : l'exécution arrive au hasard, le bot garde l'essentiel de son écart.
   Sur le vrai marché, **tous les bots perdent** à chaque exécution (−0,3 à −2,3 USDT/BTC) : on est exécuté
   parce que le prix traverse notre cotation et continue. C'est la première limite du simulateur (P4-03).
   La figure le montre entre 150 et 240 s : pendant la hausse, v3 est vendu à répétition, son stock descend
   à −0,011 BTC et son PnL à −1,4 USDT, avant qu'il ne ramène le stock vers zéro.
2. **Le gain du symétrique est un pari, pas une compétence.** Sans gestion du stock, il est resté vendeur
   d'environ 0,013 BTC en moyenne pendant une baisse de 70 USDT : tout son gain (+2,47) vient de là. Sur une
   séance haussière, le même comportement aurait perdu autant. Les bots appris portent 4 à 6 fois moins de
   stock : ils font ce pour quoi ils ont été entraînés.
3. **Une session de 10 minutes est un seul tirage** : elle ne classe pas les bots. Elle montre que la chaîne
   fonctionne en direct et ce qui manque au simulateur pour être réaliste.

## Suite : v4 (models/v4/)

v4 a été entraîné dans un simulateur qui reproduit la sélection adverse et un flux d'ordres informatif.
Rejoué sur cette session, il **divise par deux la perte par exécution** de v3 (−0,77 contre −1,67 USDT/BTC)
et lit le déséquilibre du carnet (corrélation de son décalage avec le flux : −0,88). Sur ces 10 minutes,
le déséquilibre au meilleur prix annonce bien le prix de la seconde suivante (corrélation +0,24).
Son PnL positif (+0,86) vient encore surtout du stock : une session ne suffit pas à conclure.

## Pour aller plus loin

- Ajouter de la sélection adverse au simulateur : rendre la probabilité d'exécution dépendante du
  mouvement du prix pendant le pas (ou rejouer des journées réelles, P1-02), puis réentraîner.
- Coter plus large quand le marché accélère : la variable de tendance de l'état est là pour ça, mais elle
  est sans information dans le simulateur brownien, donc les bots n'ont pas appris à s'en servir.
