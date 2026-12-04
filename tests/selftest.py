"""Offline self-test on synthetic data: builds a failed-auction scenario at VAH and renders the chart."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from orderflow_bot.orderflow import resample, enrich, Trades
from orderflow_bot.heatmap import HeatMap
from orderflow_bot.profile import build_profile
from orderflow_bot.strategy import SymbolData, analyze, format_text
from orderflow_bot.chart import render
from orderflow_bot.config import DEFAULTS

rng = np.random.default_rng(7)
now = pd.Timestamp("2026-12-04 15:00", tz="UTC")
idx = pd.date_range(now - pd.Timedelta(days=2, hours=15), now, freq="1min", inclusive="left")
px, rows = 100.0, []
for i, t in enumerate(idx):
    px += (100 - px) * 0.01 + rng.normal(0, 0.06)
    o = px; c = px + rng.normal(0, 0.05)
    h = max(o, c) + abs(rng.normal(0, 0.03)); l = min(o, c) - abs(rng.normal(0, 0.03))
    v = rng.uniform(80, 120); tb = v * rng.uniform(0.45, 0.55)
    rows.append((t, o, h, l, c, v, tb)); px = c
def mk(rows):
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "vol", "tb"]).set_index("t")
    df["delta"] = 2 * df.tb - df.vol
    return df
k1 = mk(rows)
day0 = now.normalize()
today = k1[k1.index >= day0]
ref = build_profile(today.iloc[:-15])
vah = ref.vah
print("ref VAH", round(vah, 3), "VAL", round(ref.val, 3), "POC", round(ref.poc, 3), "LVNs", len(ref.lvns))
t = k1.index[-1]
extra = []
def add(o, h, l, c, v, dl):
    global t
    t += pd.Timedelta(minutes=1)
    extra.append((t, o, h, l, c, v, (v + dl) / 2))
p0 = vah - 0.5
for k in range(5):
    add(p0 + k * 0.1, p0 + k * 0.1 + 0.12, p0 + k * 0.1 - 0.02, p0 + k * 0.1 + 0.1, 110, 20)
add(vah - 0.08, vah + 0.12, vah - 0.2, vah - 0.15, 420, 300)     # buyers absorbed: big +delta, red close
add(vah - 0.15, vah - 0.12, vah - 0.50, vah - 0.47, 380, -280)   # sellers aggression
k1 = pd.concat([k1, mk(extra)])
k1["ct"] = (k1.index + pd.Timedelta(minutes=1)).astype("int64") // 10**6 - 1
cfg = dict(DEFAULTS, entry_tf="1m", min_score=5)
df = enrich(resample(k1, "1m"))
prev = build_profile(k1[(k1.index >= day0 - pd.Timedelta(days=1)) & (k1.index < day0)])
prev2 = build_profile(k1[k1.index < day0 - pd.Timedelta(days=1)])
heat = HeatMap(min_snaps=3)
mid = float(df.close.iloc[-1])
for j in range(8):
    bids = [(mid - 0.01 * i - 0.02, 50) for i in range(1, 400)]
    asks = [(mid + 0.01 * i + 0.02, 50) for i in range(1, 400)]
    bids[200] = (bids[200][0], 4000)   # persistent bid wall below
    heat.add(now - pd.Timedelta(minutes=8 - j), bids, asks)
tr = Trades()
d = SymbolData("TESTUSDT", "1m", df, build_profile(today.iloc[:-15]), "сессия (с 00:00 UTC)", prev, prev2,
               float(k1.high.iloc[-2000:-900].max()), float(k1.low.iloc[-2000:-900].min()), None, heat, tr, True)
sigs = analyze(d, cfg)
print("signals:", len(sigs))
if sigs:
    s = sigs[0]
    head, body = format_text(s)
    print(head); print(body)
    open("/tmp/test_chart.png", "wb").write(render(s, d.df, d.ref, heat))
    print("chart saved")
else:
    last = df.iloc[-3:][["open", "high", "low", "close", "vol", "delta", "dr", "vr", "loc", "uw"]]
    print(last)
