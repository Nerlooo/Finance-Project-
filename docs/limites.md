# P4-03 — Limites, risques et réglementation

Chaque limite est chiffrée avec nos propres mesures. Sources des chiffres entre parenthèses.

## 1. Trois limites concrètes du simulateur, et leur conséquence

| Limite | Mesure | Conséquence |
|---|---|---|
| **Sélection adverse absente** : dans le simulateur, l'exécution arrive au hasard, indépendamment du mouvement du prix | Gain par exécution, mesuré contre le mid juste après : **+1,03 USDT/BTC dans le simulateur, de −0,3 à −2,3 USDT/BTC sur la session Binance réelle** du 6 décembre, pour les 5 bots (`sessions/20261206-162923_v3/notes.md`) | Le PnL simulé est optimiste : en réel, on est exécuté *parce que* le prix traverse la cotation et continue. v4, entraîné avec sélection adverse, divise la perte par exécution par deux (−0,77 contre −1,67 pour v3) |
| **Frais supposés nuls** (D6) | Avec 0,02 % par exécution, **toutes les versions perdent 10 à 12 USDT par séance** au lieu de gagner ≈ 0,6 ; les frais d'une exécution (≈ 0,019 USDT) valent environ 20 fois le gain par exécution (≈ 0,001 USDT) (`notebooks/03_robustesse.ipynb`) | La stratégie n'existe qu'avec des frais maker nuls ou une remise. Aucun apprentissage ne le compense |
| **File d'attente et latence ignorées** : une cotation est exécutée dès qu'un prix la traverse | Session réelle PEPEUSDT (actif « grand tick ») : **0 exécution en 10 minutes**, file de ≈ 114 000 USDT au meilleur prix pour un ordre de 50 USDT (`docs/etat_du_projet.md`, section 10 sexies) | Sur un actif où l'écart est réel, il est réservé aux premiers de la file : il faut de la vitesse et de la priorité, ce qu'un bot qui décide chaque seconde n'a pas |

Autres limites, moins centrales :

- **Impact de nos ordres ignoré** (0,001 BTC, négligeable) ; dans la partie exécution optimale (P3-04), l'impact est
  **choisi**, pas mesuré.
- **Calibration sur 11 minutes** : sur la journée hors échantillon du 9 décembre, σ vaut 7,3 USDT/√s au lieu de 11,0 et
  **le modèle surestime les exécutions de 2,3 à 3,4 fois** ; rejoué avec les exécutions réelles du jour, le PnL des bots
  est divisé par 2,2 à 3,1 (le classement, lui, tient) (`notebooks/03_robustesse.ipynb`, section 5).
- **Dépendance à la graine** : le Sharpe de v2 et v3 varie de ±1 d'une graine d'entraînement à l'autre ;
  le choix de φ pour v3 repose sur une seule graine.
- **Paris directionnels cachés** : v2 et v3b sont en moyenne à découvert d'environ 1,5 ordre (`notebooks/03_robustesse.ipynb`) ;
  la politique de v3 réagit à la tendance et au déséquilibre, qui ne prédisent rien dans le simulateur
  (`figures/p4-02_permutation.png`).

## 2. Écart simulation / réel, et comment le réduire

1. **Sélection adverse** : simulateur adverse (fait, v4) ; calibrer la corrélation flux → prix et la part
   d'exécutions par traversée sur des journées complètes, au lieu des valeurs choisies de `sim/adverse.py`.
2. **File d'attente** : simuler la position dans la file à partir du carnet (fait pour v5, D15) et rejouer des
   sessions enregistrées par événements, pas à la seconde.
3. **Frais** : entraîner avec les frais réels de la plateforme visée ; ne viser que les marchés où l'écart moyen
   dépasse les frais (méthode de `scripts/scan_marche.py`).
4. **Données** : calibrer et tester sur plusieurs journées, dont des journées hors échantillon.
5. **Statistique** : comparer les versions sur les mêmes graines et sur plusieurs graines d'entraînement (protocole P2-03).

## 3. Cadre réglementaire (si le bot passait en réel)

**MiFID II, article 17 (trading algorithmique)**, pour une entreprise d'investissement qui négocie des instruments
financiers par algorithme :

- **systèmes et contrôles des risques** : systèmes résilients, de capacité suffisante, soumis à des seuils et limites
  de négociation, qui empêchent l'envoi d'ordres erronés et ne peuvent servir à des abus de marché ; plan de continuité ;
  systèmes testés et surveillés ;
- **notification et traçabilité** : déclarer l'activité algorithmique à l'autorité compétente et à la plateforme ;
  l'autorité peut demander la description des stratégies, des limites et des tests ; en trading haute fréquence,
  conserver des enregistrements horodatés de tous les ordres, annulations, exécutions et cotations ;
- **tenue de marché** : une entreprise est réputée suivre une stratégie de tenue de marché quand elle affiche des
  cotations à l'achat et à la vente simultanées, fermes, de taille comparable et à des prix compétitifs ; elle doit
  alors coter en continu pendant une part fixée des heures de négociation (sauf circonstances exceptionnelles) et
  signer un accord écrit contraignant avec la plateforme ;
- les détails techniques sont dans les normes techniques de réglementation RTS 6 (organisation : tests, limites
  avant négociation, fonction d'arrêt d'urgence) et RTS 8 (accords de tenue de marché).

**Ce que notre projet en reprend déjà** : limites de stock (±0,02 BTC, D4), arrêt possible à tout moment, journal
horodaté de chaque session (`sessions/`, `sessions_v5/`), rejeu identique hors connexion (tests et traçabilité),
simulation uniquement, sans clé ni ordre envoyé.

**Cas des cryptoactifs** : le BTC au comptant n'est pas un instrument financier au sens de MiFID II. Dans l'UE, il
relève du **règlement MiCA** : depuis le 30 décembre 2024, seuls des prestataires de services sur cryptoactifs
agréés peuvent fournir ces services, et le titre VI de MiCA interdit les abus de marché (opérations d'initié,
manipulation) sur les cryptoactifs, sur le modèle du règlement MAR. Un particulier qui trade pour son propre compte
n'est pas une entreprise d'investissement, mais une stratégie qui affiche et annule beaucoup d'ordres doit rester
loin de tout ce qui ressemble à de la manipulation (ordres fictifs, *spoofing*).

Sources : ESMA, *Interactive Single Rulebook*, MiFID II article 17
(https://www.esma.europa.eu/publications-and-data/interactive-single-rulebook/mifid-ii/article-17-algorithmic-trading) ;
FCA Handbook MAR 7A (transposition de l'article 17 et de RTS 6 et 8) ; AMF, dossier MiCA
(https://www.amf-france.org/en/news-publications/depth/mica) ; ESMA, rapport final sur la détection des abus de marché
sous MiCA, 17 décembre 2024.
