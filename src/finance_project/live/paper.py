"""P4-04 — Simulation en direct avec de l'argent fictif (paper trading).

Le bot lit le flux PUBLIC de Binance (meilleurs prix + transactions BTCUSDT, sans clé, sans compte),
reconstruit chaque seconde le même état que MarketMakingEnv, choisit ses cotations, et simule ses
exécutions sur un portefeuille virtuel de 10 000 USDT. Aucun ordre n'est envoyé.

Règles de simulation (une seconde = un pas, comme à l'entraînement) :
    - à chaque top d'horloge, le bot lit le carnet et affiche pour la seconde qui suit bid = mid − niveau·unité et ask = mid + niveau·unité ;
    - son bid est exécuté si, pendant la seconde, une transaction VENDEUSE réelle (buyer_maker = vrai)
      a lieu à un prix ≤ bid ; son ask si une transaction ACHETEUSE a lieu à un prix ≥ ask ;
    - au plus une exécution par côté et par seconde, 0,001 BTC, au prix de sa cotation ;
    - limite de stock ±0,02 BTC : le côté qui ferait dépasser n'est pas coté (D4) ;
    - frais maker 0 par défaut (D6), option --fee.

Mise à l'échelle (D7 appliquée au vrai marché) : à l'entraînement, pas de grille = σ/2 (0,5 pour σ = 1).
Pendant une chauffe (60 s par défaut), on mesure σ_réel = écart type des variations du mid d'une seconde ;
ensuite unité = σ_réel/2 et l'état est normalisé par σ_réel (comme sigma_ref, D10).

Enregistrement (dossier de session) : market.csv (une ligne par seconde), trades.csv (transactions brutes),
bot.csv (décisions et portefeuille), meta.json. La session se rejoue hors connexion avec n'importe quelle
politique : replay() redonne exactement les mêmes décisions pour la même politique.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from finance_project.env.mm_env import ACTIONS

def stream_urls(symbol: str = "BTCUSDT") -> list[str]:
    s = symbol.lower()
    return [f"wss://stream.binance.com:9443/stream?streams={s}@bookTicker/{s}@aggTrade",
            f"wss://data-stream.binance.vision/stream?streams={s}@bookTicker/{s}@aggTrade"]


URLS = stream_urls("BTCUSDT")
EXCHANGE_TICK = 0.01   # BTCUSDT ; pour un autre actif, PaperConfig.exchange_tick (lu chez Binance)
MARKET_FIELDS = ["t", "ts_ms", "bid", "bid_qty", "ask", "ask_qty"]
TRADE_FIELDS = ["t", "ts_ms", "price", "qty", "buyer_maker"]
BOT_FIELDS = ["t", "mid", "phase", "action", "bid_level", "ask_level", "bid_px", "ask_px",
              "bid_fill", "ask_fill", "q", "cash", "value", "pnl", "n_trades",
              "obs_q", "obs_time", "obs_vol", "obs_imb", "obs_trend"]


@dataclass
class PaperConfig:
    duration_s: int = 600            # durée de la séance cotée (10 min) : le « temps restant » de l'état
    warmup_s: int = 60               # chauffe : mesure de σ, pas de cotation
    capital: float = 10_000.0        # USDT fictifs
    size: float = 0.001              # BTC par ordre
    q_max: float = 0.02              # BTC
    fee: float = 0.0                 # frais maker (0 ; 0.0002 en stress)
    grid_ratio: float = 0.5          # unité de cotation = grid_ratio · σ_réel (0,5 / 1,0 à l'entraînement)
    vol_window: int = 30
    trend_window: int = 10
    min_sigma: float = 0.05          # garde-fou si le marché est figé pendant la chauffe
    exchange_tick: float = EXCHANGE_TICK  # pas de cotation de la bourse pour l'actif
    fill_rule: str = "touche"        # "touche" : exécuté si une transaction atteint notre prix (BTC : nos
                                     #   cotations sont loin du meilleur prix, il n'y a pas de file devant) ;
                                     # "file" : file d'attente au meilleur prix (actifs « grand tick ») : en
                                     #   rejoignant le meilleur prix, on se place derrière la quantité affichée ;
                                     #   exécuté quand le volume échangé à notre prix a dépassé cette quantité,
                                     #   ou si une transaction passe au-delà. On garde sa place si le prix ne change
                                     #   pas d'une seconde à l'autre. Les annulations devant nous sont ignorées
                                     #   (hypothèse prudente) ;
                                     # "traverse" : seulement si une transaction passe strictement au-delà.
    queue_cancels: bool = False      # règle « file » : les ANNULATIONS au meilleur prix font aussi avancer notre
                                     # place, au prorata de notre position (modèle probabiliste linéaire, comme
                                     # le ProbQueueModel de hftbacktest). Annulations = baisse de la quantité
                                     # affichée non expliquée par les transactions.


class PaperTrader:
    """Cœur de la simulation, sans réseau : on lui donne chaque seconde le carnet et les transactions."""

    def __init__(self, policy, cfg: PaperConfig, continuous: bool = False):
        self.policy, self.cfg, self.continuous = policy, cfg, continuous
        self.t = 0
        self.cash, self.q, self.n_trades = cfg.capital, 0.0, 0
        self.mids = deque(maxlen=max(cfg.vol_window, cfg.trend_window) + 1)
        self.warm_mids: list[float] = []
        self.sigma = None                # σ mesuré à la fin de la chauffe (USDT/√s)
        self.quotes = (None, None)       # cotations affichées pendant la seconde en cours
        self.queue = [None, None]        # règle « file » : quantité encore devant nous (bid, ask) ; None = derrière
        self.level_qty = [None, None]    # quantité totale affichée à notre prix au dernier top
        self.traded = [0.0, 0.0]         # volume échangé à notre prix pendant la seconde écoulée
        self.levels = (None, None)
        self.rows: list[dict] = []
        self.start_value = None

    # -------------------------------------------------------------- état (identique à MarketMakingEnv)
    def observation(self, imbalance: float) -> np.ndarray:
        c = self.cfg
        mids = np.fromiter(self.mids, dtype=np.float64)
        if len(mids) > 2:
            vol_rel = math.tanh(np.diff(mids[-(c.vol_window + 1):]).std() / self.sigma - 1.0)
        else:
            vol_rel = 0.0
        n = min(c.trend_window, len(mids) - 1)
        trend = math.tanh((mids[-1] - mids[-1 - n]) / (self.sigma * math.sqrt(n))) if n > 0 else 0.0
        t_trading = self.t - c.warmup_s
        obs = np.array([self.q / c.q_max, (c.duration_s - t_trading) / c.duration_s, vol_rel,
                        imbalance, trend], dtype=np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _decide(self, obs):
        if hasattr(self.policy, "predict"):
            a, _ = self.policy.predict(obs, deterministic=True)
        else:
            a = self.policy(obs)
        a = np.asarray(a)
        if self.continuous:
            a = np.clip(a.astype(np.float64).reshape(2), -1, 1)
            return a.tolist(), (2.0 + float(a[0]), 2.0 + float(a[1]))
        return int(a), ACTIONS[int(a)]

    # -------------------------------------------------------------- une seconde
    def step(self, book: dict, trades: list[dict]) -> dict:
        """Un top d'horloge. trades : transactions réelles de la seconde écoulée (elles peuvent exécuter les
        cotations affichées pendant cette seconde) ; book : carnet maintenant (bid, bid_qty, ask, ask_qty),
        qui sert à valoriser le stock et à placer les cotations de la seconde suivante.
        Renvoie la ligne enregistrée dans bot.csv."""
        c = self.cfg
        mid = (book["bid"] + book["ask"]) / 2
        if self.start_value is None:
            self.start_value = self.cash

        # 1) exécutions des cotations affichées depuis le début de la seconde
        bid_px, ask_px = self.quotes
        if c.fill_rule == "file":
            bid_fill, ask_fill = self._queue_fills(trades)
        else:
            strict = c.fill_rule == "traverse"
            bid_fill = bid_px is not None and any(
                tr["buyer_maker"] and (tr["price"] < bid_px if strict else tr["price"] <= bid_px) for tr in trades)
            ask_fill = ask_px is not None and any(
                (not tr["buyer_maker"]) and (tr["price"] > ask_px if strict else tr["price"] >= ask_px) for tr in trades)
        if bid_fill:
            self.cash -= bid_px * c.size * (1 + c.fee)
            self.q = round(self.q + c.size, 9)
        if ask_fill:
            self.cash += ask_px * c.size * (1 - c.fee)
            self.q = round(self.q - c.size, 9)
        self.n_trades += int(bid_fill) + int(ask_fill)

        # 2) mise à jour du marché et de l'état
        self.mids.append(mid)
        phase = "chauffe" if self.t < c.warmup_s else ("cotation" if self.t < c.warmup_s + c.duration_s else "fin")
        if phase == "chauffe":
            self.warm_mids.append(mid)
        elif self.sigma is None:
            d = np.diff(self.warm_mids) if len(self.warm_mids) > 2 else np.array([0.0])
            self.sigma = max(float(d.std()), c.min_sigma)

        # 3) nouvelles cotations pour la seconde suivante
        action, levels, obs = None, (None, None), None
        if phase == "cotation":
            imb = (book["bid_qty"] - book["ask_qty"]) / max(book["bid_qty"] + book["ask_qty"], 1e-12)
            obs = self.observation(imb)
            action, levels = self._decide(obs)
            b, a = levels
            if b is not None and self.q + c.size > c.q_max + 1e-12:
                b = None                      # limite : on ne cote pas le côté qui ferait dépasser
            if a is not None and self.q - c.size < -c.q_max - 1e-12:
                a = None
            unit, tk = c.grid_ratio * self.sigma, c.exchange_tick
            new_bid = None if b is None else math.floor((mid - b * unit) / tk) * tk
            new_ask = None if a is None else math.ceil((mid + a * unit) / tk) * tk
            if c.fill_rule == "file":
                self._update_queue(new_bid, new_ask, book)
            self.quotes, self.levels = (new_bid, new_ask), (b, a)
        else:
            self.quotes, self.levels = (None, None), (None, None)

        value = self.cash + self.q * mid
        nd = 2 if c.exchange_tick >= 0.01 else int(round(-math.log10(c.exchange_tick))) + 1  # BTC : inchangé
        row = {"t": self.t, "mid": round(mid, nd), "phase": phase,
               "action": "" if action is None else json.dumps(action),
               "bid_level": self.levels[0], "ask_level": self.levels[1],
               "bid_px": self.quotes[0], "ask_px": self.quotes[1],
               "bid_fill": int(bid_fill), "ask_fill": int(ask_fill),
               "q": self.q, "cash": round(self.cash, 6), "value": round(value, 6),
               "pnl": round(value - self.start_value, 6), "n_trades": self.n_trades}
        names = ["obs_q", "obs_time", "obs_vol", "obs_imb", "obs_trend"]
        row.update({k: ("" if obs is None else round(float(v), 6)) for k, v in zip(names, obs if obs is not None else [None] * 5)})
        self.rows.append(row)
        self.t += 1
        return row

    # -------------------------------------------------------------- règle « file »
    def _update_queue(self, new_bid, new_ask, book) -> None:
        tk = self.cfg.exchange_tick
        for i, (new, best, qty, better) in enumerate((
                (new_bid, book["bid"], book["bid_qty"], lambda p, b: p > b + tk / 2),
                (new_ask, book["ask"], book["ask_qty"], lambda p, b: p < b - tk / 2))):
            old = self.quotes[i]
            if new is None:
                self.queue[i] = None
            elif old is not None and abs(new - old) < tk / 2 and self.queue[i] is not None:
                # même prix : on garde sa place dans la file
                prev = self.level_qty[i]
                if self.cfg.queue_cancels and prev and abs(new - best) < tk / 2:
                    cancels = max(0.0, prev - self.traded[i] - qty)          # disparus sans être échangés
                    ahead = max(self.queue[i], 0.0)
                    self.queue[i] = ahead - cancels * min(1.0, ahead / prev)  # part annulée devant nous
                self.level_qty[i] = qty if abs(new - best) < tk / 2 else None
                continue
            elif abs(new - best) < tk / 2:
                self.queue[i] = qty                     # on rejoint le meilleur prix, derrière tout le monde
                self.level_qty[i] = qty
                continue
            elif better(new, best):
                self.queue[i] = 0.0                     # on améliore le meilleur prix : seul à ce prix
            else:
                self.queue[i] = None                    # derrière le meilleur prix : il faudra le traverser
            self.level_qty[i] = None

    def _queue_fills(self, trades) -> tuple[bool, bool]:
        tk, out = self.cfg.exchange_tick, [False, False]
        self.traded = [0.0, 0.0]
        for i, px in enumerate(self.quotes):
            if px is None:
                continue
            self.traded[i] = sum(tr["qty"] for tr in trades
                                 if tr["buyer_maker"] == (i == 0) and abs(tr["price"] - px) < tk / 2)
            sells = i == 0                              # notre bid est touché par des ventes (buyer_maker vrai)
            for tr in trades:
                if tr["buyer_maker"] != sells:
                    continue
                through = tr["price"] < px - tk / 2 if sells else tr["price"] > px + tk / 2
                at = abs(tr["price"] - px) < tk / 2
                if through:
                    out[i] = True
                    break
                if at and self.queue[i] is not None:
                    self.queue[i] -= tr["qty"]
                    if self.queue[i] < 0:               # tout le volume devant nous est passé
                        out[i] = True
                        break
            if out[i]:
                self.queue[i] = None                    # exécuté : la prochaine cotation repart en fin de file
        return out[0], out[1]

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.warmup_s + self.cfg.duration_s


# ------------------------------------------------------------------ politiques
def load_policy(name: str):
    """Renvoie (politique, actions_continues)."""
    if name == "v3":
        from finance_project.agents import ppo
        return ppo.load("models/v3/model.zip"), False
    if name == "v4":
        from finance_project.agents import ppo
        return ppo.load("models/v4/model.zip"), False
    if name == "v3b":
        from finance_project.agents import ppo
        return ppo.load("models/v3b/model.zip"), True
    if name == "v2":
        from finance_project.agents import dqn
        return dqn.load("models/v2/model.zip"), False
    if name == "v1":
        from finance_project.agents.qlearning import QTablePolicy
        return QTablePolicy.load("models/v1/q_table.npy"), False
    if name == "symetrique":
        return (lambda obs: 4), False   # (2,2) : référence simple
    raise ValueError(f"politique inconnue : {name}")


# ------------------------------------------------------------------ enregistrement et rejeu
class SessionWriter:
    def __init__(self, folder: Path, meta: dict):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self._m = open(folder / "market.csv", "w", newline="", encoding="utf-8")
        self._t = open(folder / "trades.csv", "w", newline="", encoding="utf-8")
        self._b = open(folder / "bot.csv", "w", newline="", encoding="utf-8")
        self.wm, self.wt = csv.DictWriter(self._m, MARKET_FIELDS), csv.DictWriter(self._t, TRADE_FIELDS)
        self.wb = csv.DictWriter(self._b, BOT_FIELDS)
        for w in (self.wm, self.wt, self.wb):
            w.writeheader()

    def write(self, t: int, ts_ms: int, book: dict, trades: list[dict], row: dict):
        self.wm.writerow({"t": t, "ts_ms": ts_ms, **{k: book[k] for k in ("bid", "bid_qty", "ask", "ask_qty")}})
        for tr in trades:
            self.wt.writerow({"t": t, "ts_ms": tr["ts_ms"], "price": tr["price"], "qty": tr["qty"],
                              "buyer_maker": int(tr["buyer_maker"])})
        self.wb.writerow(row)
        for f in (self._m, self._t, self._b):
            f.flush()

    def close(self):
        for f in (self._m, self._t, self._b):
            f.close()


def read_session(folder: Path):
    """Renvoie la liste (t, book, trades) d'une session enregistrée."""
    with open(folder / "market.csv", encoding="utf-8") as f:
        market = [{k: (int(v) if k in ("t", "ts_ms") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    trades: dict[int, list] = {}
    with open(folder / "trades.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            trades.setdefault(int(r["t"]), []).append(
                {"ts_ms": int(r["ts_ms"]), "price": float(r["price"]), "qty": float(r["qty"]),
                 "buyer_maker": r["buyer_maker"] == "1"})
    return [(m["t"], m, trades.get(m["t"], [])) for m in market]


def replay(folder: Path, policy, continuous: bool, cfg: PaperConfig | None = None, out: Path | None = None,
           speed: float = 0.0, on_row=None) -> PaperTrader:
    """Rejoue une session hors connexion. speed = 0 : le plus vite possible ; 10 : dix fois le temps réel."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    cfg = cfg or PaperConfig(**meta["config"])
    trader = PaperTrader(policy, cfg, continuous)
    rows = read_session(folder)
    for t, book, trades in rows:
        row = trader.step(book, trades)
        if on_row:
            on_row(row, book)
        if speed:
            time.sleep(1.0 / speed)
        if trader.done:
            break
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, BOT_FIELDS)
            w.writeheader()
            w.writerows(trader.rows)
    return trader


# ------------------------------------------------------------------ direct (websocket Binance)
def ssl_context():
    """Contexte TLS qui utilise le magasin de certificats du SYSTÈME (trousseau macOS, Windows, Linux).
    Le Python installé par uv ne lit pas les certificats de macOS : sans cela, la connexion à Binance échoue
    avec SSLCertVerificationError. La vérification du certificat reste active (jamais désactivée)."""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


async def run_live(policy, continuous: bool, cfg: PaperConfig, folder: Path, meta: dict, urls=URLS, on_row=None,
                   notional: float | None = None):
    """Se connecte au flux public, agit chaque seconde, enregistre la session. Reconnexion automatique.
    notional : si donné (USDT), la taille d'ordre est fixée au premier prix reçu : size = notional / mid,
    et q_max = 20 × size (comme 0,02 BTC = 20 × 0,001 BTC)."""
    import asyncio

    import websockets  # dépendance du mode direct seulement

    state = {"book": None, "trades": [], "stop": False}
    trader = PaperTrader(policy, cfg, continuous)
    writer = None

    def handle(msg: str):
        m = json.loads(msg)
        stream, d = m.get("stream", ""), m.get("data", m)
        if stream.endswith("@bookTicker") or ("b" in d and "a" in d and "B" in d):
            state["book"] = {"bid": float(d["b"]), "bid_qty": float(d["B"]),
                             "ask": float(d["a"]), "ask_qty": float(d["A"])}
        elif stream.endswith("@aggTrade") or d.get("e") == "aggTrade":
            state["trades"].append({"ts_ms": int(d["T"]), "price": float(d["p"]), "qty": float(d["q"]),
                                    "buyer_maker": bool(d["m"])})

    async def reader():
        k = 0
        while not state["stop"]:
            url = urls[k % len(urls)]
            try:
                extra = {"ssl": ssl_context()} if url.startswith("wss://") else {}
                async with websockets.connect(url, ping_interval=20, open_timeout=10, **extra) as ws:
                    async for msg in ws:
                        handle(msg)
                        if state["stop"]:
                            return
            except Exception as e:  # coupure réseau : on réessaie (autre adresse au besoin)
                print(f"[flux] {url.split('/')[2]} : connexion perdue ou refusée ({type(e).__name__}: "
                      f"{str(e)[:160]}) ; nouvelle tentative…")
                k += 1
                await asyncio.sleep(2)

    async def clock():
        nonlocal writer
        while state["book"] is None:
            await asyncio.sleep(0.1)
        if notional:
            mid0 = (state["book"]["bid"] + state["book"]["ask"]) / 2
            cfg.size = float(f"{notional / mid0:.6g}")
            cfg.q_max = round(20 * cfg.size, 12)
        writer = SessionWriter(folder, {**meta, "config": asdict(cfg)})
        state["trades"] = []
        next_tick = time.monotonic()
        while not trader.done:
            next_tick += 1.0
            await asyncio.sleep(max(0.0, next_tick - time.monotonic()))
            trades, state["trades"] = state["trades"], []
            book = dict(state["book"])
            row = trader.step(book, trades)
            writer.write(trader.t - 1, int(time.time() * 1000), book, trades, row)
            if on_row:
                on_row(row, book)
        state["stop"] = True

    task = asyncio.create_task(reader())
    try:
        await clock()
    finally:
        state["stop"] = True
        task.cancel()
        if writer is not None:
            writer.close()
    return trader
