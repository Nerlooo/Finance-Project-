"""P2-04 — Voir le bot en action.

    trace = run_trace(politique, env, seed, steps=300)      # un épisode pas à pas
    plot_episode(trace, "figures/x.png", titre)             # 4 graphiques : prix et cotations, exécutions, stock, PnL
    animate([(nom, trace), ...], "figures/x.gif")           # animation, une colonne par bot, mêmes axes

Les prix cotés sont calculés au mid D'AVANT le pas (c'est à ce prix que le simulateur exécute) :
bid = mid − niveau_bid × tick, ask = mid + niveau_ask × tick.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

COL = {"mid": "#444", "bid": "#2f9e44", "ask": "#e03131", "q": "#5b8def", "pnl": "#d9480f"}


def run_trace(policy, env, seed: int, steps: int = 300) -> dict:
    """Joue `steps` pas d'un épisode et garde tout ce qu'il faut pour le dessiner."""
    from finance_project.eval.evaluate import _act

    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    u = env.unwrapped
    sim = u.sim
    keys = ("t", "mid", "bid", "ask", "buy", "sell", "q", "pnl")
    tr = {k: [] for k in keys}
    for t in range(min(steps, u.T)):
        mid = sim.mid
        obs, _, term, trunc, info = env.step(_act(policy, obs))
        b, a = info["bid"], info["ask"]
        tr["t"].append(t)
        tr["mid"].append(mid)
        tr["bid"].append(np.nan if b is None else mid - b * sim.tick)
        tr["ask"].append(np.nan if a is None else mid + a * sim.tick)
        tr["buy"].append(bool(info["bid_fill"]))
        tr["sell"].append(bool(info["ask_fill"]))
        tr["q"].append(info["q"] / sim.size)          # en nombre d'ordres
        tr["pnl"].append(info["pnl"])
        if term or trunc:
            break
    out = {k: np.asarray(v) for k, v in tr.items()}
    out["q_max"] = u.q_max / sim.size
    return out


def _draw(axes, tr, n=None, limits=None):
    n = len(tr["t"]) if n is None else n
    t = tr["t"][:n]
    ax_p, ax_q, ax_v = axes
    for ax in axes:
        ax.clear()
        ax.grid(alpha=.3)
    ax_p.plot(t, tr["mid"][:n], color=COL["mid"], lw=1, label="mid")
    ax_p.plot(t, tr["bid"][:n], color=COL["bid"], lw=.8, alpha=.7, label="notre achat (bid)")
    ax_p.plot(t, tr["ask"][:n], color=COL["ask"], lw=.8, alpha=.7, label="notre vente (ask)")
    buy, sell = tr["buy"][:n], tr["sell"][:n]
    ax_p.scatter(t[buy], tr["bid"][:n][buy], marker="^", s=22, color=COL["bid"], zorder=3, label="achat exécuté")
    ax_p.scatter(t[sell], tr["ask"][:n][sell], marker="v", s=22, color=COL["ask"], zorder=3, label="vente exécutée")
    ax_p.set_ylabel("prix (USDT)")
    ax_q.plot(t, tr["q"][:n], color=COL["q"], lw=1.2)
    ax_q.axhline(0, color="k", lw=.6)
    for y in (tr["q_max"], -tr["q_max"]):
        ax_q.axhline(y, color="r", ls="--", lw=.7)
    ax_q.set_ylabel("stock (ordres)")
    ax_v.plot(t, tr["pnl"][:n], color=COL["pnl"], lw=1.2)
    ax_v.axhline(0, color="k", lw=.6)
    ax_v.set_ylabel("PnL (USDT)")
    ax_v.set_xlabel("pas (s)")
    if limits:
        for ax, key in ((ax_p, "p"), (ax_q, "q"), (ax_v, "v")):
            ax.set_ylim(*limits[key])
            ax.set_xlim(limits["t"])


def _limits(traces) -> dict:
    allp = np.concatenate([np.concatenate([tr["mid"], tr["bid"], tr["ask"]]) for tr in traces])
    allv = np.concatenate([tr["pnl"] for tr in traces])
    pad = lambda lo, hi: (lo - .05 * (hi - lo + 1e-9), hi + .05 * (hi - lo + 1e-9))
    qm = max(tr["q_max"] for tr in traces)
    return {"p": pad(np.nanmin(allp), np.nanmax(allp)), "q": (-qm * 1.1, qm * 1.1),
            "v": pad(allv.min(), allv.max()), "t": (0, max(len(tr["t"]) for tr in traces))}


def plot_episode(traces, path, titre: str = ""):
    """Figure fixe : une colonne par bot (liste de (nom, trace)), mêmes axes pour comparer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(traces, dict):
        traces = [("", traces)]
    lim = _limits([tr for _, tr in traces])
    fig, axes = plt.subplots(3, len(traces), figsize=(5.2 * len(traces), 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1]}, squeeze=False)
    for j, (nom, tr) in enumerate(traces):
        _draw(axes[:, j], tr, limits=lim)
        n = int(tr["buy"].sum() + tr["sell"].sum())
        axes[0, j].set_title(f"{nom}\n{n} exécutions, PnL final {tr['pnl'][-1]:+.2f} USDT", fontsize=10)
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    if titre:
        fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


def animate(traces, path, titre: str = "", every: int = 3, fps: int = 20, dpi: int = 80):
    """Animation GIF : une image tous les `every` pas, une colonne par bot, mêmes axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    lim = _limits([tr for _, tr in traces])
    fig, axes = plt.subplots(3, len(traces), figsize=(5.2 * len(traces), 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1]}, squeeze=False)
    n_max = max(len(tr["t"]) for _, tr in traces)
    frames = list(range(every, n_max + 1, every))

    def update(n):
        for j, (nom, tr) in enumerate(traces):
            _draw(axes[:, j], tr, n=min(n, len(tr["t"])), limits=lim)
            k = min(n, len(tr["t"]))
            axes[0, j].set_title(f"{nom}\nt = {k} s · stock {tr['q'][k - 1]:+.0f} · PnL {tr['pnl'][k - 1]:+.2f} USDT",
                                 fontsize=9.5)
        return []

    if titre:
        fig.suptitle(titre, fontsize=10.5)
    update(frames[-1])                                   # mise en page calculée sur l'image complète
    fig.tight_layout(rect=(0, 0, 1, 0.95 if titre else 1))
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return Path(path)
