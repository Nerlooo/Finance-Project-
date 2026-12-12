"""P1-01 — Calibration du marché simulé sur des données Binance réelles.

Estime les paramètres du modèle d'Avellaneda-Stoikov utilisés par MarketSim (P1-02) :

    sigma   volatilité du mid, USDT/√s : écart type des variations du mid sur 1 s
    A, k    intensité d'exécution λ(δ) = A·exp(−k·δ) d'une cotation posée à δ USDT du mid
    tick    pas de la grille de cotation ≈ 1/(2k) (décision D7 de docs/etat_du_projet.md)

Deux sources de données, mêmes calculs :

    load_session(dossier)          session enregistrée par scripts/paper_live.py
                                   (market.csv à la seconde + trades.csv), lisible hors connexion ;
    load_binance_day(jour, ...)    une journée de Binance public data (klines 1s + aggTrades),
                                   téléchargée depuis data.binance.vision (à lancer sur un PC connecté).

Mesure de l'exécution (fill_curve) : pour chaque seconde t, une cotation d'achat posée à δ sous
le mid m_t est comptée exécutée si une transaction réelle VENDEUSE (acheteur maker) a lieu dans
la seconde suivante à un prix ≤ m_t − δ ; symétrique pour la vente. C'est la règle d'exécution
de P4-04 (paper.py). Elle ignore la file d'attente : la probabilité mesurée est un plafond.
"""
from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AGGTRADES_COLS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "buyer_maker", "best_match"]
KLINES_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
               "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]
BINANCE_URL = "https://data.binance.vision/data/spot/daily"


# ----------------------------------------------------------------------------- données
@dataclass
class MarketData:
    """Données alignées à la seconde.

    ts_ms     horodatage de chaque seconde (ms), croissant
    mid       prix moyen à cet instant (USDT)
    spread    écart du marché (USDT), NaN si inconnu
    imbalance déséquilibre des quantités au meilleur prix, dans [-1, 1], NaN si inconnu
    trades    transactions : ts_ms, price, qty, buyer_maker (1 = vendeur agresseur)
    source    description de la source
    """
    ts_ms: np.ndarray
    mid: np.ndarray
    spread: np.ndarray
    imbalance: np.ndarray
    trades: pd.DataFrame
    source: str


def load_session(folder: Path | str) -> MarketData:
    """Session enregistrée par paper_live.py : market.csv (bid, ask, quantités) et trades.csv."""
    folder = Path(folder)
    m = pd.read_csv(folder / "market.csv")
    tr = pd.read_csv(folder / "trades.csv")
    bq, aq = m["bid_qty"].to_numpy(float), m["ask_qty"].to_numpy(float)
    tot = bq + aq
    imb = np.where(tot > 0, (bq - aq) / np.where(tot > 0, tot, 1.0), 0.0)
    return MarketData(
        ts_ms=m["ts_ms"].to_numpy(np.int64),
        mid=((m["bid"] + m["ask"]) / 2).to_numpy(float),
        spread=(m["ask"] - m["bid"]).to_numpy(float),
        imbalance=imb,
        trades=tr[["ts_ms", "price", "qty", "buyer_maker"]].copy(),
        source=f"session {folder.name}",
    )


def _to_ms(t: np.ndarray) -> np.ndarray:
    """Binance publie les fichiers spot récents en microsecondes : on ramène tout en millisecondes."""
    t = np.asarray(t, dtype=np.int64)
    return t // 1000 if np.median(t) > 1e14 else t


def _read_zip_csv(data: bytes, names: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():  # certains fichiers ont un en-tête
        df = df.iloc[1:]
    df = df.iloc[:, : len(names)]
    df.columns = names[: df.shape[1]]
    return df


def load_binance_day(day: str, symbol: str = "BTCUSDT", cache: Path | str = "data/binance") -> MarketData:
    """Une journée de Binance public data : klines 1s (mid ≈ cours de clôture de chaque seconde)
    et aggTrades. Les fichiers sont mis en cache dans data/ (hors Git).

    Le carnet n'étant pas publié à la seconde, spread et imbalance valent NaN.
    """
    import urllib.request

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)

    def get(kind: str, name: str) -> bytes:
        path = cache / name
        if not path.exists():
            url = f"{BINANCE_URL}/{kind}/{symbol}/{'1s/' if kind == 'klines' else ''}{name}"
            with urllib.request.urlopen(url, timeout=120) as r:
                path.write_bytes(r.read())
        return path.read_bytes()

    k = _read_zip_csv(get("klines", f"{symbol}-1s-{day}.zip"), KLINES_COLS)
    a = _read_zip_csv(get("aggTrades", f"{symbol}-aggTrades-{day}.zip"), AGGTRADES_COLS)
    ts = _to_ms(k["close_time"].to_numpy(np.int64)) + 1        # fin de chaque seconde
    trades = pd.DataFrame({
        "ts_ms": _to_ms(a["time"].to_numpy(np.int64)),
        "price": a["price"].astype(float).to_numpy(),
        "qty": a["qty"].astype(float).to_numpy(),
        "buyer_maker": a["buyer_maker"].astype(str).str.lower().isin(["true", "1"]).astype(int).to_numpy(),
    })
    n = len(ts)
    return MarketData(ts, k["close"].astype(float).to_numpy(), np.full(n, np.nan), np.full(n, np.nan),
                      trades, f"Binance public data {symbol} {day}")


def load_binance_klines(path: Path | str, symbol: str = "BTCUSDT") -> MarketData:
    """Journée de bougies d'une seconde déjà téléchargée (BTCUSDT-1s-AAAA-MM-JJ.zip ou .csv), sans aggTrades.

    mid ≈ cours de clôture de chaque seconde. Pour la courbe d'exécution, chaque seconde est résumée par deux
    transactions fictives : une vendeuse au plus bas et une acheteuse au plus haut de la seconde. C'est exactement
    ce que regarde la règle de traversée de `fill_curve` (prix vendeur le plus bas, prix acheteur le plus haut),
    à une approximation près : le plus bas peut venir d'un acheteur agresseur (écart du marché ≈ 0,01 USDT sur BTC).
    """
    path = Path(path)
    if path.suffix == ".zip":
        k = _read_zip_csv(path.read_bytes(), KLINES_COLS)
    else:
        k = pd.read_csv(path, header=None).iloc[:, : len(KLINES_COLS)]
        k.columns = KLINES_COLS
    open_ms = _to_ms(k["open_time"].to_numpy(np.int64))
    ts = _to_ms(k["close_time"].to_numpy(np.int64)) + 1        # fin de chaque seconde
    n = len(ts)
    mid_ts = open_ms + 500                                     # milieu de la seconde : dans (ts[i-1], ts[i]]
    trades = pd.DataFrame({
        "ts_ms": np.r_[mid_ts, mid_ts],
        "price": np.r_[k["low"].astype(float).to_numpy(), k["high"].astype(float).to_numpy()],
        "qty": np.zeros(2 * n),
        "buyer_maker": np.r_[np.ones(n, int), np.zeros(n, int)],
    }).sort_values("ts_ms", kind="stable").reset_index(drop=True)
    return MarketData(ts, k["close"].astype(float).to_numpy(), np.full(n, np.nan), np.full(n, np.nan),
                      trades, f"Binance public data {symbol}, bougies 1 s, {path.name}")


# ----------------------------------------------------------------------------- estimations
def estimate_sigma(mid: np.ndarray, dt: float = 1.0) -> float:
    """Volatilité du mid en USDT/√s (mouvement brownien arithmétique, comme le simulateur)."""
    return float(np.diff(mid).std(ddof=1) / math.sqrt(dt))


def variance_ratio(mid: np.ndarray, horizons=(1, 5, 10, 30)) -> dict[int, float]:
    """σ mesurée à h secondes, divisée par √h. Proche de σ(1 s) à tous les horizons :
    les variations sont bien indépendantes (hypothèse du mouvement brownien)."""
    s = pd.Series(mid)
    return {h: float(s.diff(h).std() / math.sqrt(h)) for h in horizons}


def fill_curve(md: MarketData, deltas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilité qu'une cotation posée à δ du mid pendant une seconde soit exécutée.

    Renvoie (p_bid, p_ask), un tableau par valeur de δ.
    """
    ts, mid = md.ts_ms, md.mid
    n = len(ts) - 1
    tr = md.trades
    w = np.searchsorted(ts, tr["ts_ms"].to_numpy(np.int64), side="left") - 1   # trade dans (ts[w], ts[w+1]]
    keep = (w >= 0) & (w < n)
    w, px, sell = w[keep], tr["price"].to_numpy(float)[keep], tr["buyer_maker"].to_numpy(int)[keep] == 1
    lo = np.full(n, np.inf)    # plus bas prix vendeur dans la seconde
    hi = np.full(n, -np.inf)   # plus haut prix acheteur dans la seconde
    np.minimum.at(lo, w[sell], px[sell])
    np.maximum.at(hi, w[~sell], px[~sell])
    m0 = mid[:n]
    p_bid = np.array([(lo <= m0 - d).mean() for d in deltas])
    p_ask = np.array([(hi >= m0 + d).mean() for d in deltas])
    return p_bid, p_ask


def intensity(p: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """λ = −ln(1 − p)/dt : intensité de Poisson qui donne la probabilité p sur dt."""
    return -np.log1p(-np.clip(p, 1e-12, 1 - 1e-12)) / dt


def fit_intensity(deltas: np.ndarray, p: np.ndarray, d_min: float, d_max: float,
                  dt: float = 1.0) -> tuple[float, float]:
    """Ajuste log λ(δ) = log A − k·δ par moindres carrés sur δ ∈ [d_min, d_max]. Renvoie (A, k)."""
    sel = (deltas >= d_min) & (deltas <= d_max) & (p > 0) & (p < 1)
    if sel.sum() < 3:
        raise ValueError("Pas assez de points pour ajuster λ(δ) : élargir la plage de δ.")
    slope, intercept = np.polyfit(deltas[sel], np.log(intensity(p[sel], dt)), 1)
    return float(math.exp(intercept)), float(-slope)


def grid_tick(k: float, step: float = 0.5) -> float:
    """Pas de la grille de cotation ≈ 1/(2k), arrondi à `step` USDT (D7)."""
    return max(step, round(1.0 / (2.0 * k) / step) * step)


def calibrate(md: MarketData, dt: float = 1.0, size: float = 0.001, d_max_usdt: float = 60.0,
              n_iter: int = 5) -> dict:
    """Calibration complète. Le λ(δ) exponentiel est ajusté là où le bot cote réellement :
    δ ∈ [tick/2, 4·tick], le pas de grille étant lui-même tiré de k (point fixe en quelques itérations)."""
    sigma = estimate_sigma(md.mid, dt)
    deltas = np.arange(0.0, d_max_usdt + 1e-9, 0.5)
    p_bid, p_ask = fill_curve(md, deltas)
    p = (p_bid + p_ask) / 2
    A, k = fit_intensity(deltas, p, 0.5, d_max_usdt / 2, dt)       # premier ajustement, large
    for _ in range(n_iter):
        tick = grid_tick(k)
        A, k = fit_intensity(deltas, p, tick / 2, 4 * tick, dt)
    tick = grid_tick(k)
    levels = np.array([1, 2, 3]) * tick
    p_model = 1 - np.exp(-A * np.exp(-k * levels) * dt)
    p_data = np.interp(levels, deltas, p)
    imb = md.imbalance
    dm_next = np.diff(md.mid)
    ok = np.isfinite(imb[:-1])
    corr = float(np.corrcoef(imb[:-1][ok], dm_next[ok])[0, 1]) if ok.sum() > 10 else float("nan")
    return dict(
        s0=float(md.mid[0]), sigma=sigma, A=A, k=k, tick=tick, dt=dt, fee=0.0, size=size,
        diagnostics=dict(
            n_seconds=int(len(md.mid)), n_trades=int(len(md.trades)),
            mid_first=float(md.mid[0]), mid_last=float(md.mid[-1]),
            drift_per_s=float(np.diff(md.mid).mean()),
            variance_ratio={int(h): v for h, v in variance_ratio(md.mid).items()},
            spread_median=float(np.nanmedian(md.spread)) if np.isfinite(md.spread).any() else None,
            fill_prob_levels_data=[float(x) for x in p_data],
            fill_prob_levels_model=[float(x) for x in p_model],
            fill_prob_bid_ask_at_tick=[float(np.interp(tick, deltas, p_bid)), float(np.interp(tick, deltas, p_ask))],
            corr_imbalance_next_dmid=corr,
        ),
        curve=dict(deltas=deltas, p_bid=p_bid, p_ask=p_ask, p=p),
    )


def to_yaml_dict(cal: dict, source: str, date: str) -> dict:
    """Contenu de configs/market.yaml : les clés du contrat (section 5 de etat_du_projet.md),
    plus la source, la date et les diagnostics utiles à la relecture."""
    r = lambda x, n=6: None if x is None else (round(x, n) if isinstance(x, float) else x)
    d = cal["diagnostics"]
    return {
        "s0": r(cal["s0"], 2), "sigma": r(cal["sigma"], 4), "A": r(cal["A"], 4), "k": r(cal["k"], 5),
        "tick": cal["tick"], "dt": cal["dt"], "fee": 0.0, "size": cal["size"],
        "fee_stress": 0.0002,
        "exchange_tick": 0.01,
        "source": source,
        "date": date,
        "diagnostics": {
            "n_seconds": d["n_seconds"], "n_trades": d["n_trades"],
            "mid_first": r(d["mid_first"], 2), "mid_last": r(d["mid_last"], 2),
            "drift_usdt_per_s": r(d["drift_per_s"], 4),
            "sigma_over_sqrt_h": {h: r(v, 3) for h, v in d["variance_ratio"].items()},
            "spread_median": r(d["spread_median"], 4),
            "fill_prob_levels_data": [r(x, 4) for x in d["fill_prob_levels_data"]],
            "fill_prob_levels_model": [r(x, 4) for x in d["fill_prob_levels_model"]],
            "corr_imbalance_next_dmid": r(d["corr_imbalance_next_dmid"], 4),
        },
    }
