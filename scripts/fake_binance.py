"""Faux flux Binance (même format que le flux public combiné bookTicker + aggTrade), pour tester
scripts/paper_live.py sans connexion. Le marché est SIMULÉ (mouvement brownien) : à ne jamais présenter
comme une session réelle.

Usage :
    uv run python scripts/fake_binance.py                     # ws://localhost:8765
    uv run python scripts/paper_live.py live --url ws://localhost:8765 --minutes 1 --warmup 15 --out sessions_test
"""
import argparse
import asyncio
import json
import time

import numpy as np


async def stream(ws, sigma: float, seed: int, rate: float):
    rng = np.random.default_rng(seed)
    mid, dt, k = 96_000.0, 0.1, 0
    while True:
        mid += sigma * np.sqrt(dt) * rng.standard_normal()
        bid, ask = round(mid - 0.005, 2), round(mid + 0.005, 2)
        msg = {"stream": "btcusdt@bookTicker",
               "data": {"u": k, "s": "BTCUSDT", "b": f"{bid:.2f}", "B": f"{rng.uniform(0.1, 5):.5f}",
                        "a": f"{ask:.2f}", "A": f"{rng.uniform(0.1, 5):.5f}"}}
        await ws.send(json.dumps(msg))
        for _ in range(rng.poisson(rate * dt)):           # transactions : distance au mid ~ exponentielle
            buyer_maker = bool(rng.random() < 0.5)          # vrai = vendeur agresseur (prix sous le mid)
            dist = rng.exponential(sigma * 0.8)
            price = mid - dist if buyer_maker else mid + dist
            k += 1
            trade = {"stream": "btcusdt@aggTrade",
                     "data": {"e": "aggTrade", "E": int(time.time() * 1000), "s": "BTCUSDT", "a": k,
                              "p": f"{price:.2f}", "q": f"{rng.exponential(0.01):.5f}", "f": k, "l": k,
                              "T": int(time.time() * 1000), "m": buyer_maker, "M": True}}
            await ws.send(json.dumps(trade))
        k += 1
        await asyncio.sleep(dt)


async def main(port: int, sigma: float, seed: int, rate: float):
    import websockets

    async def handler(ws):
        try:
            await stream(ws, sigma, seed, rate)
        except Exception:
            pass

    async with websockets.serve(handler, "localhost", port):
        print(f"Faux flux Binance sur ws://localhost:{port} (σ = {sigma} USDT/√s, simulé)")
        await asyncio.Future()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sigma", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rate", type=float, default=20.0, help="transactions par seconde")
    a = p.parse_args()
    asyncio.run(main(a.port, a.sigma, a.seed, a.rate))
