"""v5 — Teneur de marché de microstructure, piloté par événements (argent fictif).

Pourquoi un nouveau bot : les sessions réelles ont montré que v1–v4, qui décident une fois par seconde,
perdent leur place dans la file (PEPE : 0 exécution) ou se font piéger par la sélection adverse (BTC).
v5 applique ce que fait la littérature sur la tenue de marché à haute fréquence :

1. Réagir à CHAQUE événement (mise à jour du meilleur prix, transaction), pas une fois par seconde.
2. Se placer au meilleur prix et y GARDER SA PLACE : sur un actif « grand tick », la priorité dans la file
   décide des exécutions (on ne bouge pas ses ordres sans raison).
3. Ne retirer un côté que quand le DÉSÉQUILIBRE DES FILES annonce un mouvement contre lui
   (Gould & Bonart : le déséquilibre prédit le prochain mouvement d'un tick ; mesuré à 96 % sur PEPE).
   I = q_bid / (q_bid + q_ask) : I petit = la file acheteuse fond, le prix va baisser -> retirer son achat.
   Hystérésis (seuil de retrait < seuil de retour) pour ne pas perdre sa place à chaque oscillation.
4. Gérer le stock : au-delà de inv_soft, on durcit le seuil du côté qui l'augmente ; à inv_max, on ne cote
   plus ce côté (limite comme D4).
5. Améliorer le meilleur prix d'un tick quand l'écart fait au moins 2 ticks (on devient premier de la file),
   si l'écart restant couvre les frais.

Exécutions simulées (prudentes) : file d'attente avec annulations au prorata (D15) ; exécuté quand le volume
échangé à notre prix dépasse la quantité devant nous (avec size_aware_fills : la dépasse d'au moins notre
taille, cumulée sur plusieurs transactions), ou quand une transaction passe au-delà de notre prix ;
taille fixe ; frais maker « fee » sur chaque exécution. LATENCE : un ordre n'entre dans la file qu'après
latency_ms, et un ordre annulé reste exécutable pendant latency_ms (on peut être servi au pire moment).

v5b — deux règles de PRIORITÉ DANS LA FILE (désactivées par défaut, pour que les sessions v5 se rejouent à
l'identique ; scripts/bot_micro.py les active) :

6. `max_wait_s` : ne pas rejoindre (ou quitter) une file dont l'attente estimée dépasse max_wait_s
   (quantité devant nous / volume échangé à ce prix par seconde, moyenne exponentielle sur rate_tau_s).
   Raison : sur un actif grand tick, un ordre en fin de longue file n'est exécuté que quand tout le niveau est
   balayé, donc juste avant un mouvement contre lui (Albers et al. 2025, Binance : −0,78 bp par exécution en fin
   de file contre −0,06 bp en tête ; Moallemi & Yuan : la valeur de la place est du même ordre que l'écart).
   Le côté qui RÉDUIT le stock n'est pas concerné : sinon le bot reste bloqué avec son stock quand le prix part
   contre lui (session ADA du 10 décembre).
7. `improve_one_side` : quand l'écart s'ouvre (≥ 2 ticks), améliorer CHAQUE côté séparément, en commençant
   par le mieux protégé par le déséquilibre, tant que l'écart restant couvre les frais. Avec un écart de
   2 ticks, un seul côté peut entrer : on devient PREMIER du nouveau niveau, la place qui a de la valeur.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class MicroConfig:
    size: float = 0.001            # quantité par ordre (unités de l'actif)
    inv_max_orders: int = 10       # stock maximal = inv_max_orders × size
    inv_soft_orders: int = 3       # au-delà, le côté qui augmente le stock devient plus exigeant
    tick: float = 0.01
    fee: float = 0.0               # frais maker (fraction du montant) ; 0.0002 = contrats à terme standard
    theta_out: float = 0.25        # retirer l'achat si I < theta_out (la vente si I > 1 − theta_out)
    theta_in: float = 0.35         # le remettre si I > theta_in (hystérésis)
    inv_penalty: float = 0.30      # durcissement du seuil par unité de stock relatif au-delà de inv_soft
    improve: bool = True           # améliorer d'un tick si l'écart ≥ 2 ticks
    queue_cancels: bool = True     # annulations au prorata (D15)
    latency_ms: int = 100          # délai d'arrivée d'un ordre ET d'une annulation (Paris -> serveurs Binance)
    capital: float = 10_000.0
    max_wait_s: float | None = None  # v5b : attente maximale estimée dans la file (None = règle désactivée)
    rate_tau_s: float = 60.0       # v5b : fenêtre (s) de la moyenne du volume échangé au meilleur prix
    improve_one_side: bool = False  # v5b : améliorer côté par côté (premier du nouveau niveau)
    taker_fee: float = 0.0         # frais preneur, pour pnl_liquidation() seulement (n'influence pas le bot)
    size_aware_fills: bool = False  # exécution seulement quand le volume au-delà de la file couvre TOUTE notre taille


@dataclass
class Order:
    side: str                      # "bid" ou "ask"
    price: float
    placed_ms: int                 # envoi
    active_ms: int                 # arrivée à la bourse (envoi + latence) : entre alors en fin de file
    ahead: float | None = None     # quantité devant nous (None tant que l'ordre n'est pas arrivé)
    level_qty: float = 0.0         # quantité affichée à notre prix au dernier événement
    traded: float = 0.0            # volume échangé à notre prix depuis le dernier événement du carnet
    cancel_ms: int | None = None   # annulation envoyée : l'ordre reste exécutable jusqu'à cette heure
    got: float = 0.0               # volume échangé contre NOUS (au-delà de la file devant nous) : size_aware_fills


class MicroTrader:
    def __init__(self, cfg: MicroConfig):
        self.cfg = cfg
        self.cash, self.q = cfg.capital, 0.0
        self.orders: dict[str, list[Order]] = {"bid": [], "ask": []}
        self.active = {"bid": True, "ask": True}    # état de l'hystérésis
        self.book = None
        self.fills: list[dict] = []
        self.n_events = 0
        self.start_value = None
        self.t_first = None                          # heure du premier événement (préchauffage du débit)
        self.vol_acc = {"bid": 0.0, "ask": 0.0}      # volume échangé au meilleur prix, moyenne exponentielle
        self.vol_ts = {"bid": None, "ask": None}

    # -------------------------------------------------------------- outils
    @property
    def mid(self) -> float:
        return (self.book["bid"] + self.book["ask"]) / 2

    def imbalance(self) -> float:
        b = self.book
        return b["bid_qty"] / max(b["bid_qty"] + b["ask_qty"], 1e-18)

    def microprice(self) -> float:
        """Microprice d'ordre 1 (moyenne pondérée par les files opposées) : juste prix à très court terme."""
        b, i = self.book, self.imbalance()
        return b["ask"] * i + b["bid"] * (1 - i)

    def value(self) -> float:
        return self.cash + self.q * self.mid

    def pnl(self) -> float:
        return self.value() - (self.start_value if self.start_value is not None else self.cfg.capital)

    def pnl_liquidation(self) -> float:
        """Gain RÉEL si l'on arrêtait maintenant : le stock revendu (ou racheté) tout de suite au prix du marché,
        donc au meilleur achat si on est long, à la meilleure vente si on est court, frais preneur payés.
        pnl() valorise le stock au mid ; la différence est le coût de sortie (demi-écart + frais)."""
        if self.book is None:
            return 0.0
        px = self.book["bid"] if self.q > 0 else self.book["ask"]
        value = self.cash + self.q * px - abs(self.q) * px * self.cfg.taker_fee
        return value - (self.start_value if self.start_value is not None else self.cfg.capital)

    def quotes(self) -> dict[str, float | None]:
        """Prix de l'ordre « courant » de chaque côté (dernier envoyé, non annulé)."""
        out = {}
        for side in ("bid", "ask"):
            cur = [o for o in self.orders[side] if o.cancel_ms is None]
            out[side] = cur[-1].price if cur else None
        return out

    def _same(self, a: float, b: float) -> bool:
        return abs(a - b) < self.cfg.tick / 2

    def _decayed(self, side: str, ts: int) -> float:
        last = self.vol_ts[side]
        if last is None:
            return 0.0
        return self.vol_acc[side] * math.exp(-max(ts - last, 0) / (self.cfg.rate_tau_s * 1000))

    def trade_rate(self, side: str, ts: int) -> float:
        """Volume échangé par seconde au meilleur prix de ce côté (moyenne exponentielle sur rate_tau_s)."""
        return self._decayed(side, ts) / self.cfg.rate_tau_s

    def expected_wait_s(self, side: str, ts: int) -> float:
        """Attente estimée avant exécution : quantité devant nous (ou toute la file si on la rejoint) / débit."""
        b = self.book
        best = b["bid"] if side == "bid" else b["ask"]
        ahead = b["bid_qty"] if side == "bid" else b["ask_qty"]
        for o in self.orders[side]:
            if o.cancel_ms is None and self._same(o.price, best) and o.ahead is not None and math.isfinite(o.ahead):
                ahead = max(o.ahead, 0.0)
        rate = self.trade_rate(side, ts)
        return ahead / rate if rate > 0 else (0.0 if ahead <= 0 else math.inf)

    # -------------------------------------------------------------- décisions
    def _wanted(self, ts: int = 0) -> dict[str, float | None]:
        """Prix voulu pour chaque côté (None = ne pas coter)."""
        c, b, i = self.cfg, self.book, self.imbalance()
        inv = self.q / (c.inv_soft_orders * c.size) if c.inv_soft_orders else 0.0
        extra = {"bid": max(0.0, inv - 1.0) * c.inv_penalty, "ask": max(0.0, -inv - 1.0) * c.inv_penalty}
        signal = {"bid": i, "ask": 1.0 - i}          # pour chaque côté : part de la file « qui nous protège »
        out = {}
        for side in ("bid", "ask"):
            th_out, th_in = c.theta_out + extra[side], c.theta_in + extra[side]
            if self.active[side] and signal[side] < th_out:
                self.active[side] = False
            elif not self.active[side] and signal[side] > th_in:
                self.active[side] = True
            blocked = (side == "bid" and self.q + c.size > c.inv_max_orders * c.size + 1e-12) or \
                      (side == "ask" and self.q - c.size < -c.inv_max_orders * c.size - 1e-12)
            out[side] = None if (blocked or not self.active[side]) else (b["bid"] if side == "bid" else b["ask"])
        spread_ticks = round((b["ask"] - b["bid"]) / c.tick)
        improved = {"bid": False, "ask": False}
        if c.improve and spread_ticks >= 2 and c.improve_one_side:
            # v5b : côté par côté, le mieux protégé d'abord ; chaque amélioration doit laisser un écart qui couvre
            # les frais entre notre prix et le prix de l'autre côté (le nôtre s'il a déjà été amélioré)
            px = {"bid": b["bid"], "ask": b["ask"]}
            for side in sorted((s for s in ("bid", "ask") if out[s] is not None), key=lambda s: -signal[s]):
                new = px[side] + c.tick if side == "bid" else px[side] - c.tick
                lo, hi = (new, px["ask"]) if side == "bid" else (px["bid"], new)
                if hi - lo > c.tick / 2 and (hi - lo) / self.mid > 2 * c.fee:
                    px[side], out[side], improved[side] = new, new, True
        elif c.improve and spread_ticks >= 2:
            gain = (b["ask"] - b["bid"] - 2 * c.tick) / self.mid   # améliorer seulement si l'écart couvre les frais
            if gain > 2 * c.fee:
                if out["bid"] is not None:
                    out["bid"], improved["bid"] = b["bid"] + c.tick, True
                if out["ask"] is not None:
                    out["ask"], improved["ask"] = b["ask"] - c.tick, True
        if c.max_wait_s is not None and self.t_first is not None and ts - self.t_first >= c.rate_tau_s * 1000:
            for side in ("bid", "ask"):                  # v5b : pas de fin de longue file (après préchauffage)
                reduces = (side == "ask" and self.q > 1e-12) or (side == "bid" and self.q < -1e-12)
                if reduces:
                    continue                             # le côté qui vide le stock reste toujours en file
                if out[side] is not None and not improved[side] and self.expected_wait_s(side, ts) > c.max_wait_s:
                    out[side] = None
        return out

    def _requote(self, ts: int) -> None:
        lat = self.cfg.latency_ms
        wanted = self._wanted(ts)
        for side in ("bid", "ask"):
            w = wanted[side]
            cur = [o for o in self.orders[side] if o.cancel_ms is None]
            target = cur[-1] if cur else None
            if target is not None and w is not None and self._same(target.price, w):
                continue                                         # on garde sa place
            if target is not None:
                target.cancel_ms = ts + lat                      # annulation : effective après la latence
            if w is not None:
                o = Order(side, w, placed_ms=ts, active_ms=ts + lat)
                if lat <= 0:
                    self._arrive(o)                              # sans latence : dans la file immédiatement
                self.orders[side].append(o)

    def _arrive(self, o: Order) -> None:
        """L'ordre arrive à la bourse : fin de file s'il est au meilleur prix, premier s'il l'améliore."""
        b = self.book
        best = b["bid"] if o.side == "bid" else b["ask"]
        qty = b["bid_qty"] if o.side == "bid" else b["ask_qty"]
        better = o.price > best + self.cfg.tick / 2 if o.side == "bid" else o.price < best - self.cfg.tick / 2
        if self._same(o.price, best):
            o.ahead, o.level_qty = qty, qty
        elif better:
            o.ahead, o.level_qty = 0.0, 0.0
        else:                                                    # derrière le meilleur prix
            o.ahead, o.level_qty = math.inf, 0.0

    def _housekeeping(self, ts: int) -> None:
        for side in ("bid", "ask"):
            keep = []
            for o in self.orders[side]:
                if o.cancel_ms is not None and ts >= o.cancel_ms:
                    continue                                     # annulation arrivée
                if o.ahead is None and ts >= o.active_ms:
                    self._arrive(o)
                keep.append(o)
            self.orders[side] = keep

    # -------------------------------------------------------------- événements
    def on_book(self, book: dict, ts: int = 0) -> list[dict]:
        """Nouvelle meilleure offre/demande : file d'attente, puis décision."""
        self.book = dict(book)
        self.n_events += 1
        if self.start_value is None:
            self.start_value = self.cash
            self.t_first = ts
        self._housekeeping(ts)
        c = self.cfg
        for side in ("bid", "ask"):
            best = book["bid"] if side == "bid" else book["ask"]
            qty = book["bid_qty"] if side == "bid" else book["ask_qty"]
            for o in self.orders[side]:
                if o.ahead is None:
                    continue
                if self._same(o.price, best) and math.isfinite(o.ahead):
                    if c.queue_cancels and o.level_qty > 0:
                        cancels = max(0.0, o.level_qty - o.traded - qty)
                        o.ahead = max(0.0, o.ahead) - cancels * min(1.0, max(0.0, o.ahead) / o.level_qty)
                    o.level_qty = qty
                elif self._same(o.price, best) and not math.isfinite(o.ahead):
                    o.ahead, o.level_qty = qty, qty              # le meilleur prix est revenu à notre niveau
                o.traded = 0.0
        self._requote(ts)
        return []

    def on_trade(self, trade: dict, ts: int = 0) -> list[dict]:
        """Transaction réelle. buyer_maker vrai = vendeur agresseur (touche les achats)."""
        out = []
        if self.book is None:
            return out
        self._housekeeping(ts)
        tk = self.cfg.tick
        side_hit = "bid" if trade["buyer_maker"] else "ask"   # débit au meilleur prix (règle max_wait_s)
        if self._same(trade["price"], self.book[side_hit]):
            self.vol_acc[side_hit] = self._decayed(side_hit, ts) + trade["qty"]
            self.vol_ts[side_hit] = ts
        for side in ("bid", "ask"):
            if trade["buyer_maker"] != (side == "bid"):
                continue
            for o in list(self.orders[side]):
                if o.ahead is None:
                    continue                                     # pas encore arrivé
                p = trade["price"]
                through = p < o.price - tk / 2 if side == "bid" else p > o.price + tk / 2
                if self._same(p, o.price) and math.isfinite(o.ahead):
                    o.traded += trade["qty"]
                    if self.cfg.size_aware_fills:            # la file devant nous passe d'abord, le reste est pour nous
                        used = min(max(o.ahead, 0.0), trade["qty"])
                        o.ahead -= used
                        o.got += trade["qty"] - used
                    else:
                        o.ahead -= trade["qty"]
                if self.cfg.size_aware_fills:
                    done = math.isfinite(o.ahead) and o.got >= self.cfg.size * (1 - 1e-9)
                else:
                    done = math.isfinite(o.ahead) and o.ahead < 0
                if through or done:                          # traversée : le niveau est épuisé, on est servi
                    out.append(self._fill(o, ts))
        return out

    def _fill(self, o: Order, ts: int) -> dict:
        c = self.cfg
        sign = 1 if o.side == "bid" else -1
        self.cash -= sign * o.price * c.size
        self.cash -= o.price * c.size * c.fee
        self.q = round(self.q + sign * c.size, 12)
        self.orders[o.side].remove(o)
        f = {"ts_ms": ts, "side": "achat" if o.side == "bid" else "vente", "price": o.price, "size": c.size,
             "mid": self.mid, "microprice": self.microprice(), "q": self.q, "cash": self.cash,
             "pnl": self.pnl(), "wait_ms": ts - o.placed_ms, "annule": int(o.cancel_ms is not None)}
        self.fills.append(f)
        self._requote(ts)                                        # on se replace (fin de file)
        return f


# ------------------------------------------------------------------ enregistrement des événements
EVENT_FIELDS = ["ts_ms", "type", "bid", "bid_qty", "ask", "ask_qty", "price", "qty", "buyer_maker"]


class EventWriter:
    def __init__(self, folder: Path, meta: dict):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self._f = open(folder / "events.csv", "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self._f, EVENT_FIELDS)
        self.w.writeheader()
        self._fills = open(folder / "fills.csv", "w", newline="", encoding="utf-8")
        self.wf = None
        self.n = 0

    def book(self, ts, b):
        self.w.writerow({"ts_ms": ts, "type": "B", **{k: b[k] for k in ("bid", "bid_qty", "ask", "ask_qty")}})
        self._tick()

    def trade(self, ts, t):
        self.w.writerow({"ts_ms": ts, "type": "T", "price": t["price"], "qty": t["qty"],
                         "buyer_maker": int(t["buyer_maker"])})
        self._tick()

    def fill(self, f):
        if self.wf is None:
            self.wf = csv.DictWriter(self._fills, list(f))
            self.wf.writeheader()
        self.wf.writerow(f)
        self._fills.flush()

    def _tick(self):
        self.n += 1
        if self.n % 200 == 0:
            self._f.flush()

    def close(self):
        self._f.close()
        self._fills.close()


def read_events(folder: Path):
    with open(folder / "events.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ts = int(r["ts_ms"])
            if r["type"] == "B":
                yield ts, "B", {k: float(r[k]) for k in ("bid", "bid_qty", "ask", "ask_qty")}
            else:
                yield ts, "T", {"price": float(r["price"]), "qty": float(r["qty"]), "buyer_maker": r["buyer_maker"] == "1"}


def replay_events(folder: Path, cfg: MicroConfig | None = None, on_fill=None, on_event=None) -> MicroTrader:
    """Rejoue exactement une session enregistrée par événements (hors connexion)."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    cfg = cfg or MicroConfig(**meta["config"])
    tr = MicroTrader(cfg)
    for ts, kind, d in read_events(folder):
        fills = tr.on_book(d, ts) if kind == "B" else tr.on_trade(d, ts)
        for f in fills:
            if on_fill:
                on_fill(f)
        if on_event:
            on_event(tr, ts)
    return tr


def replay_seconds(folder: Path, cfg: MicroConfig) -> MicroTrader:
    """Rejoue une session enregistrée à la seconde (paper_live.py) : transactions de la seconde, puis carnet."""
    from finance_project.live.paper import read_session
    tr = MicroTrader(cfg)
    first = True
    for t, book, trades in read_session(folder):
        if not first:
            for x in trades:
                tr.on_trade(x, x["ts_ms"])
        tr.on_book(book, book["ts_ms"])
        first = False
    return tr


# ------------------------------------------------------------------ direct
def stream_urls(symbol: str, market: str = "spot") -> list[list[str]]:
    """Groupes de connexions : une connexion par groupe, adresses de secours dans chaque groupe.
    Contrats à terme USDⓈ-M : depuis la migration de 2026, le carnet (@bookTicker) passe par /public et les
    transactions (@aggTrade) par /market ; une connexion sans chemin ne reçoit plus les transactions."""
    s = symbol.lower()
    if market == "futures":
        return [[f"wss://fstream.binance.com/public/stream?streams={s}@bookTicker"],
                [f"wss://fstream.binance.com/market/stream?streams={s}@aggTrade"]]
    return [[f"wss://stream.binance.com:9443/stream?streams={s}@bookTicker/{s}@aggTrade",
             f"wss://data-stream.binance.vision/stream?streams={s}@bookTicker/{s}@aggTrade"]]


def parse(msg: str):
    """Message du flux combiné -> ("B", carnet) ou ("T", transaction) ou None."""
    m = json.loads(msg)
    stream, d = m.get("stream", ""), m.get("data", m)
    if stream.endswith("@bookTicker") or ("b" in d and "B" in d and "a" in d and "A" in d and d.get("e") != "aggTrade"):
        return "B", {"bid": float(d["b"]), "bid_qty": float(d["B"]), "ask": float(d["a"]), "ask_qty": float(d["A"])}
    if stream.endswith("@aggTrade") or d.get("e") == "aggTrade":
        return "T", {"price": float(d["p"]), "qty": float(d["q"]), "buyer_maker": bool(d["m"]), "T": int(d["T"])}
    return None


async def run_live(cfg: MicroConfig, folder: Path, meta: dict, url_groups: list[list[str]], duration_s: int,
                   notional: float | None, on_fill=None, on_second=None) -> MicroTrader:
    import asyncio

    import websockets

    from finance_project.live.paper import ssl_context

    tr = MicroTrader(cfg)
    writer: EventWriter | None = None
    state = {"stop": False, "t0": None}

    def handle(msg: str):
        nonlocal writer
        ev = parse(msg)
        if ev is None:
            return
        kind, d = ev
        ts = int(time.time() * 1000)
        if writer is None:
            if kind != "B":
                return
            if notional:
                mid = (d["bid"] + d["ask"]) / 2
                cfg.size = float(f"{notional / mid:.6g}")
            writer = EventWriter(folder, {**meta, "config": asdict(cfg)})
            state["t0"] = time.monotonic()
        if kind == "B":
            writer.book(ts, d)
            tr.on_book(d, ts)
        else:
            writer.trade(ts, d)
            for f in tr.on_trade(d, ts):
                writer.fill(f)
                if on_fill:
                    on_fill(f)

    async def reader(urls: list[str]):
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
            except Exception as e:
                print(f"[flux] {url.split('/')[2]} : {type(e).__name__}: {str(e)[:160]} ; nouvelle tentative…")
                k += 1
                await asyncio.sleep(2)

    tasks = [asyncio.create_task(reader(g)) for g in url_groups]
    try:
        while state["t0"] is None:
            await asyncio.sleep(0.1)
        sec = 0
        while time.monotonic() - state["t0"] < duration_s:
            await asyncio.sleep(1.0)
            sec += 1
            if on_second:
                on_second(tr, sec)
    finally:
        state["stop"] = True
        for t in tasks:
            t.cancel()
        if writer is not None:
            writer.close()
    return tr
