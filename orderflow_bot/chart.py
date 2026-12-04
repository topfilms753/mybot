import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from .strategy import fmt, usd
from .orderflow import TF_MIN

BG, FG = "#0e1117", "#c9d1d9"
G, R = "#26a69a", "#ef5350"


def render(sig, df, ref, heat=None, n_bars=110):
    sub = df.iloc[-n_bars:]
    n = len(sub)
    x = np.arange(n)
    t0, step = sub.index[0], pd.Timedelta(minutes=TF_MIN[sig.tf])
    tx = lambda t: (pd.Timestamp(t) - t0) / step
    plt.rcParams.update({"axes.facecolor": BG, "figure.facecolor": BG, "text.color": FG,
                         "axes.edgecolor": "#30363d", "xtick.color": FG, "ytick.color": FG})
    fig = plt.figure(figsize=(15, 10), dpi=100)
    gs = GridSpec(3, 2, height_ratios=[5, 1.1, 1.1], width_ratios=[6, 1], hspace=0.05, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0]); axp = fig.add_subplot(gs[0, 1], sharey=ax)
    axd = fig.add_subplot(gs[1, 0], sharex=ax); axc = fig.add_subplot(gs[2, 0], sharex=ax)
    ys = [sub.low.min(), sub.high.max(), sig.sl, sig.tp2]
    ymin, ymax = min(ys), max(ys)
    pad = (ymax - ymin) * 0.06
    ymin, ymax = ymin - pad, ymax + pad
    # heat map
    if heat is not None and heat.ready():
        res = heat.matrix(ymin, ymax)
        if res:
            M, ts, pmin, pmax = res
            xa, xb = tx(ts[0]), tx(ts[-1]) + 0.5
            if xb > 0:
                ax.imshow(np.log1p(M), vmax=np.percentile(np.log1p(M), 99.5) or None, extent=[max(xa, -0.5), xb, pmin, pmax], origin="lower", aspect="auto",
                          cmap="magma", alpha=0.35, zorder=0, interpolation="nearest")
    # VA band + levels
    ax.axhspan(ref.val, ref.vah, color="#58a6ff", alpha=0.07, zorder=0)
    seen = set()
    for p, lab, kind in sig.levels:
        if not (ymin <= p <= ymax): continue
        st = {"va": ("#58a6ff", "-", 1.2), "poc": ("#f2cc60", "-", 1.4), "pva": ("#8b949e", ":", 0.9),
              "ppoc": ("#8b949e", ":", 0.9), "pd": ("#d2a8ff", "--", 0.9)}.get(kind)
        if kind in ("lvn_lo", "lvn_hi"):
            ax.axhline(p, color="#ff9f43", lw=0.8, ls="--", alpha=0.8)
            continue
        if st is None or (lab, round(p, 8)) in seen: continue
        seen.add((lab, round(p, 8)))
        ax.axhline(p, color=st[0], ls=st[1], lw=st[2], alpha=0.85)
        ax.text(0, p, f" {lab} {fmt(p)}", color=st[0], fontsize=7.5, va="bottom", zorder=8)
    for z in list(ref.lvns):
        if z["hi"] >= ymin and z["lo"] <= ymax:
            ax.axhspan(z["lo"], z["hi"], color="#ff9f43", alpha=0.14, zorder=0)
            ax.text(1, z["mid"], "LVN", color="#ff9f43", fontsize=7, va="center")
    # walls
    for w in sig.walls:
        if ymin <= w["price"] <= ymax:
            c = G if w["side"] == "bid" else R
            ax.hlines(w["price"], max(0, n - 40), n, colors=c, lw=2.2, alpha=0.9)
            ax.text(n - 40, w["price"], f"{'BID' if w['side']=='bid' else 'ASK'} wall {usd(w['usd'])} ", color=c,
                    fontsize=7.5, ha="right", va="bottom")
    # candles
    col = np.where(sub.close.values >= sub.open.values, G, R)
    ax.vlines(x, sub.low.values, sub.high.values, colors=col, lw=1, zorder=3)
    body_lo = np.minimum(sub.open.values, sub.close.values)
    h = np.maximum(np.abs(sub.close.values - sub.open.values), (ymax - ymin) * 0.0008)
    ax.bar(x, h, bottom=body_lo, color=col, width=0.7, zorder=4)
    # big trades
    bs = [b for b in sig.bubbles if sub.index[0] <= b["t"] and ymin <= b["price"] <= ymax]
    if bs:
        mx = max(b["usd"] for b in bs)
        ax.scatter([tx(b["t"]) for b in bs], [b["price"] for b in bs], s=[40 + 500 * b["usd"] / mx for b in bs],
                   c=[G if b["side"] > 0 else R for b in bs], alpha=0.45, edgecolors="white", linewidths=0.6, zorder=5)
    # read markers
    lbl = {"buy_abs": ("absorb\nbuyers", R, "high"), "sell_abs": ("absorb\nsellers", G, "low"),
           "buy_aggr": ("AGGR\nbuy", G, "low"), "sell_aggr": ("AGGR\nsell", R, "high")}
    for r in sig.reads:
        xi = tx(r["t"])
        row = df.loc[r["t"]]
        for k, (txt, c, where) in lbl.items():
            if r[k]:
                yy = row.high if where == "high" else row.low
                ax.annotate(txt, (xi, yy), xytext=(0, 18 if where == "high" else -26), textcoords="offset points",
                            ha="center", fontsize=7, color=c, arrowprops=dict(arrowstyle="-", color=c, lw=0.6), zorder=7)
    # trade
    xe = n - 1
    up = sig.side == "LONG"
    ax.add_patch(Rectangle((xe, sig.entry), 14, sig.tp2 - sig.entry, color=G, alpha=0.18, zorder=2))
    ax.add_patch(Rectangle((xe, sig.entry), 14, sig.sl - sig.entry, color=R, alpha=0.18, zorder=2))
    for p, c, lab, ls in [(sig.entry, "white", "ENTRY", "--"), (sig.sl, R, "STOP", "-"), (sig.tp2, G, "TP2", "-")] + \
                         ([(sig.tp1, "#7ee787", "TP1", ":")] if sig.tp1 else []):
        ax.hlines(p, xe - 3, xe + 14, colors=c, ls=ls, lw=1.6, zorder=6)
        ax.text(xe + 14.3, p, f"{lab} {fmt(p)}", color=c, fontsize=8.5, va="center", fontweight="bold")
    ax.set_xlim(-1, n + 34); ax.set_ylim(ymin, ymax)
    ax.set_title(f"{sig.sym} · {sig.tf} · {sig.side} · {sig.setup.upper()} · score {sig.score} · RR 1:{sig.rr:.2f}",
                 loc="left", fontsize=13, color=G if up else R)
    ax.grid(alpha=0.12); plt.setp(ax.get_xticklabels(), visible=False)
    # profile
    cen = ref.centers
    dcol = np.where(ref.delta >= 0, G, R)
    axp.barh(cen, ref.vol, height=ref.bin * 0.9, color=dcol, alpha=0.55)
    inva = (cen >= ref.val) & (cen <= ref.vah)
    axp.barh(cen[inva], ref.vol[inva], height=ref.bin * 0.9, color="#58a6ff", alpha=0.25)
    axp.barh([ref.poc], [ref.vol[ref.poc_i]], height=ref.bin * 0.9, color="#f2cc60")
    axp.set_title("Volume + delta profile", fontsize=8); axp.set_xticks([])
    plt.setp(axp.get_yticklabels(), visible=False)
    # delta + CVD
    axd.bar(x, sub.delta.values, color=np.where(sub.delta.values >= 0, G, R), width=0.7)
    axd.set_ylabel("Delta", fontsize=8); axd.grid(alpha=0.12); plt.setp(axd.get_xticklabels(), visible=False)
    axc.plot(x, sub.cvd.values, color="#58a6ff", lw=1.3)
    axc.set_ylabel("CVD", fontsize=8); axc.grid(alpha=0.12)
    if sig.div:
        d = sig.div
        x1, x2 = tx(d["t1"]), tx(d["t2"])
        ax.plot([x1, x2], [d["p1"], d["p2"]], color="#ffa657", lw=1.4, ls="--", zorder=6)
        axc.plot([x1, x2], [d["c1"], d["c2"]], color="#ffa657", lw=1.6, ls="--")
        axc.text(x2, d["c2"], f" div: {d['type']}", color="#ffa657", fontsize=8)
    ticks = np.linspace(0, n - 1, 8).astype(int)
    axc.set_xticks(ticks); axc.set_xticklabels([sub.index[i].strftime("%H:%M") for i in ticks], fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()
