# Analyse de la session 20261206-162923_v3

Source : wss://stream.binance.com:9443/stream?streams=btcusdt@bookTicker/btcusdt@aggTrade · début 2026-12-06 16:29:23 CET · σ mesuré pendant la chauffe 15.33 USDT/√s · mouvement du mid pendant la cotation -69.83 USDT · argent fictif.

| Bot | PnL (USDT) | Exécutions | Gain par exécution (USDT/BTC, mid juste après) | Part exécutions | Part stock (q·Δmid) | Stock moyen signé (BTC) | \|q\| moyen (BTC) |
|---|---|---|---|---|---|---|---|
| v3 | -0.209 | 80 | -1.67 | -0.134 | -0.075 | -0.0015 | 0.0022 |
| v1 | -0.865 | 122 | -0.31 | -0.037 | -0.828 | -0.0007 | 0.0021 |
| v2 | -0.038 | 154 | -2.28 | -0.352 | +0.313 | +0.0014 | 0.0035 |
| v3b | -0.367 | 101 | -0.91 | -0.092 | -0.275 | -0.0028 | 0.0028 |
| symétrique (2,2) | +2.392 | 100 | -0.79 | -0.079 | +2.470 | -0.0131 | 0.0131 |

Même mesure dans le simulateur d'entraînement (v3, 20 épisodes de test) : gain par exécution **+1.03 USDT/BTC**. En simulation, une exécution arrive indépendamment du mouvement du prix ; sur le vrai marché, on est exécuté quand le prix traverse notre cotation (sélection adverse).
