"""Order-flow reads: delta/CVD, absorption, aggression, path of least resistance,
exhaustion, CVD divergence, big trades."""
from collections import deque
import numpy as np
import pandas as pd

TF_RULE = {"1m": "1min", "5m": "5min", "15m": "15min"}
TF_MIN = {"1m": 1, "5m": 5, "15m": 15}
P = dict(aggr_dr=1.3, abs_dr=1.2)


def resample(k1, tf):
    if tf == "1m":
        df = k1[["open", "high", "low", "close", "vol", "delta"]].copy()
    else:
        g = k1.resample(TF_RULE[tf], label="left", closed="left")
        df = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                           "close": g.close.last(), "vol": g.vol.sum(), "delta": g.delta.sum()}).dropna()
        end_ok = k1.index[-1] + pd.Timedelta(minutes=1)
        df = df[df.index + pd.Timedelta(minutes=TF_MIN[tf]) <= end_ok]
    return df


def enrich(df):
    df = df.copy()
    df["cvd"] = df.delta.cumsum()
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=14, adjust=False).mean()
    rng = (df.high - df.low).replace(0, np.nan)
    df["loc"] = ((df.close - df.low) / rng).fillna(0.5)
    df["uw"] = ((df.high - df[["open", "close"]].max(axis=1)) / rng).fillna(0)
    df["lw"] = ((df[["open", "close"]].min(axis=1) - df.low) / rng).fillna(0)
    df["body"] = (df.close - df.open).abs()
    df["vr"] = (df.vol / df.vol.rolling(48, min_periods=10).mean().shift(1)).fillna(1)
    df["dr"] = (df.delta / df.delta.abs().rolling(48, min_periods=10).mean().shift(1)).replace(
        [np.inf, -np.inf], 0).fillna(0)
    return df


def candle_reads(df, i):
    r = df.iloc[i]
    atr = max(float(r.atr), 1e-12)
    body_atr = float(r.body) / atr
    rng_atr = float(r.high - r.low) / atr
    bull, bear = r.close > r.open, r.close < r.open
    o = {"t": df.index[i]}
    o["buy_aggr"] = bool(r.dr >= P["aggr_dr"] and r["loc"] >= 0.70 and bull and body_atr >= 0.5 and r.vr >= 1.0)
    o["sell_aggr"] = bool(r.dr <= -P["aggr_dr"] and r["loc"] <= 0.30 and bear and body_atr >= 0.5 and r.vr >= 1.0)
    o["buy_abs"] = bool((r.dr >= P["abs_dr"] and ((r.uw >= 0.35 and r["loc"] <= 0.5) or (body_atr <= 0.2 and r.vr >= 1.3)))
                        or (r.delta > 0 and bear and r.dr >= 0.8 and r.vr >= 1.1))
    o["sell_abs"] = bool((r.dr <= -P["abs_dr"] and ((r.lw >= 0.35 and r["loc"] >= 0.5) or (body_atr <= 0.2 and r.vr >= 1.3)))
                         or (r.delta < 0 and bull and r.dr <= -0.8 and r.vr >= 1.1))
    o["plr"] = (1 if bull else -1) if (rng_atr >= 1.4 and r.vr <= 0.9) else 0
    return o


def recent_reads(df, n=6):
    return [candle_reads(df, i) for i in range(len(df) - n, len(df))]


def any_flag(reads, flag, last):
    return any(r[flag] for r in reads[-last:])


def cvd_slope(df, k=6):
    return float(df.cvd.iloc[-1] - df.cvd.iloc[-1 - k])


def _pivots(arr, kind, left=2, right=2):
    idx = []
    for i in range(left, len(arr) - right):
        w = arr[i - left:i + right + 1]
        if (kind == "high" and arr[i] == w.max()) or (kind == "low" and arr[i] == w.min()):
            idx.append(i)
    return idx


def cvd_divergence(df, lookback=80, fresh=14):
    """Returns {'bear': dict|None, 'bull': dict|None}. Types: exhaustion / absorption."""
    d = df.iloc[-lookback:]
    n = len(d)
    cvd = d.cvd.values
    res = {"bear": None, "bull": None}
    ph = _pivots(d.high.values, "high")
    if len(ph) >= 2 and ph[-1] >= n - fresh and ph[-1] - ph[-2] >= 3:
        a, b = ph[-2], ph[-1]
        ha, hb = d.high.values[a], d.high.values[b]
        if hb > ha and cvd[b] < cvd[a]:
            res["bear"] = {"type": "exhaustion", "t1": d.index[a], "t2": d.index[b], "p1": ha, "p2": hb, "c1": cvd[a], "c2": cvd[b]}
        elif hb < ha and cvd[b] > cvd[a]:
            res["bear"] = {"type": "absorption", "t1": d.index[a], "t2": d.index[b], "p1": ha, "p2": hb, "c1": cvd[a], "c2": cvd[b]}
    pl = _pivots(d.low.values, "low")
    if len(pl) >= 2 and pl[-1] >= n - fresh and pl[-1] - pl[-2] >= 3:
        a, b = pl[-2], pl[-1]
        la, lb = d.low.values[a], d.low.values[b]
        if lb < la and cvd[b] > cvd[a]:
            res["bull"] = {"type": "exhaustion", "t1": d.index[a], "t2": d.index[b], "p1": la, "p2": lb, "c1": cvd[a], "c2": cvd[b]}
        elif lb > la and cvd[b] < cvd[a]:
            res["bull"] = {"type": "absorption", "t1": d.index[a], "t2": d.index[b], "p1": la, "p2": lb, "c1": cvd[a], "c2": cvd[b]}
    return res


def exhaustion(df):
    """'up' = buyers running out of fuel (bearish hint), 'down' = sellers exhausted (bullish hint)."""
    if len(df) < 14:
        return None
    last, prev = df.iloc[-3:], df.iloc[-6:-3]
    vol_fade = last.vol.mean() < prev.vol.mean() * 0.8
    if df.high.iloc[-3:].max() >= df.high.iloc[-13:-3].max() and vol_fade and last.delta.mean() < prev.delta.mean():
        return "up"
    if df.low.iloc[-3:].min() <= df.low.iloc[-13:-3].min() and vol_fade and last.delta.mean() > prev.delta.mean():
        return "down"
    return None


class Trades:
    """Rolling buffer of aggTrades; 'big trades' = bubbles (market-taker prints)."""

    def __init__(self, keep_min=120, floor_usd=30000):
        self.buf = deque()
        self.keep_ms = keep_min * 60_000
        self.last_id = None
        self.floor = floor_usd

    def update(self, cli, symbol, pages=3):
        got = []
        try:
            if self.last_id is None:
                got = cli.agg_trades(symbol)
            else:
                for _ in range(pages):
                    part = cli.agg_trades(symbol, from_id=self.last_id + 1)
                    got += part
                    if len(part) < 1000:
                        break
                    self.last_id = part[-1][0]
        except Exception:
            return
        if got:
            self.last_id = got[-1][0]
            self.buf.extend(got)
            cut = got[-1][1] - self.keep_ms
            while self.buf and self.buf[0][1] < cut:
                self.buf.popleft()

    def threshold(self):
        if len(self.buf) < 300:
            return self.floor
        usd = np.array([t[2] * t[3] for t in self.buf])
        return max(self.floor, float(np.percentile(usd, 99.5)))

    def bubbles(self, since):
        thr = self.threshold()
        ms = since.timestamp() * 1000
        return [{"t": pd.Timestamp(t[1], unit="ms", tz="UTC"), "price": t[2], "usd": t[2] * t[3],
                 "side": 1 if t[4] else -1} for t in self.buf if t[1] >= ms and t[2] * t[3] >= thr]

    def window(self, t0, t1):
        b = self.bubbles(t0)
        buy = sum(x["usd"] for x in b if x["side"] > 0 and x["t"] < t1)
        sell = sum(x["usd"] for x in b if x["side"] < 0 and x["t"] < t1)
        return buy, sell
