"""Volume profile / delta profile / value area / LVN-HVN / TPO proxy,
built from 1m candles (volume spread over the candle range)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Profile:
    edges: np.ndarray
    vol: np.ndarray
    delta: np.ndarray
    tpo: np.ndarray
    bin: float
    poc_i: int
    vah: float
    val: float
    low: float
    high: float
    shape: str
    lvns: list
    hvns: list

    @property
    def centers(self):
        return (self.edges[:-1] + self.edges[1:]) / 2

    @property
    def poc(self):
        return float(self.centers[self.poc_i])


def _groups(mask, min_len):
    res, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                res.append((i, j))
            i = j + 1
        else:
            i += 1
    return res


def value_area(vol, poc_i, pct=0.70):
    n, target = len(vol), vol.sum() * pct
    lo = hi = poc_i
    acc = vol[poc_i]
    while acc < target and (lo > 0 or hi < n - 1):
        up = vol[hi + 1:hi + 3].sum() if hi < n - 1 else -1
        dn = vol[max(lo - 2, 0):lo].sum() if lo > 0 else -1
        if up >= dn:
            hi = min(hi + 2, n - 1)
        else:
            lo = max(lo - 2, 0)
        acc = vol[lo:hi + 1].sum()
    return lo, hi


def build_profile(df, bin_pct=0.0006, max_bins=150, lvn_ratio=0.33, hvn_ratio=1.5, va_pct=70):
    if df is None or len(df) < 30:
        return None
    lo, hi = float(df.low.min()), float(df.high.max())
    mid = float(df.close.iloc[-1])
    bin_size = max(mid * bin_pct, (hi - lo) / max_bins, 1e-12)
    start = np.floor(lo / bin_size) * bin_size
    n = int(np.ceil((hi - start) / bin_size)) + 1
    edges = start + bin_size * np.arange(n + 1)
    vol, dl, tpo = np.zeros(n), np.zeros(n), np.zeros(n)
    lows, highs = df.low.values, df.high.values
    v, d = df.vol.values, df.delta.values
    for i in range(len(df)):
        a = max(int((lows[i] - start) // bin_size), 0)
        b = min(int((highs[i] - start) // bin_size), n - 1)
        k = b - a + 1
        vol[a:b + 1] += v[i] / k
        dl[a:b + 1] += d[i] / k
    per = df.resample("30min").agg({"low": "min", "high": "max"}).dropna()
    for l, h in zip(per.low.values, per.high.values):
        a = max(int((l - start) // bin_size), 0)
        b = min(int((h - start) // bin_size), n - 1)
        tpo[a:b + 1] += 1
    poc_i = int(np.argmax(vol))
    il, ih = value_area(vol, poc_i, va_pct / 100)
    r = (poc_i + 0.5) / n
    shape = "P" if r > 0.62 else ("b" if r < 0.38 else "D")
    p = Profile(edges, vol, dl, tpo, bin_size, poc_i, float(edges[ih + 1]), float(edges[il]),
                lo, hi, shape, [], [])
    p.lvns, p.hvns = find_nodes(p, lvn_ratio, hvn_ratio)
    return p


def find_nodes(p, lvn_ratio=0.33, hvn_ratio=1.5, edge_frac=0.08):
    v, n = p.vol, len(p.vol)
    if n < 10 or not (v > 0).any():
        return [], []
    sm = np.convolve(v, np.ones(3) / 3, mode="same")
    ref = v[v > 0].mean()
    e = max(1, int(n * edge_frac))
    lv = sm < lvn_ratio * ref
    lv[:e] = False
    lv[-e:] = False
    min_len = 2 if n >= 40 else 1
    lvns = []
    for i, j in _groups(lv, min_len):
        lvns.append({"lo": float(p.edges[i]), "hi": float(p.edges[j + 1]),
                     "mid": float((p.edges[i] + p.edges[j + 1]) / 2),
                     "thin": bool(p.tpo[i:j + 1].mean() <= 2)})
    hv = sm > hvn_ratio * ref
    hvns = []
    for i, j in _groups(hv, 1):
        k = i + int(np.argmax(v[i:j + 1]))
        hvns.append({"lo": float(p.edges[i]), "hi": float(p.edges[j + 1]),
                     "peak": float(p.centers[k])})
    return lvns, hvns


def delta_levels(p, k=1.8, top=6):
    """Price bins with unusually large |delta| (sellers/buyers 'reload' levels)."""
    ad = np.abs(p.delta)
    if not (ad > 0).any():
        return []
    thr = k * ad[ad > 0].mean()
    res = []
    for i, j in _groups(ad >= thr, 1):
        seg = p.delta[i:j + 1]
        m = int(np.argmax(np.abs(seg)))
        res.append({"price": float(p.centers[i + m]), "delta": float(seg[m]),
                    "side": "bull" if seg[m] > 0 else "bear"})
    res.sort(key=lambda x: -abs(x["delta"]))
    return res[:top]


def value_migration(prev, prev2):
    """Bias from how value moved yesterday vs the day before."""
    if prev is None or prev2 is None:
        return "neutral", "нет данных о смещении стоимости"
    w = max(prev.vah - prev.val, 1e-9)
    if prev.val > prev2.vah:
        return "bull", "стоимость вчера полностью выше позавчерашней (бычье смещение)"
    if prev.vah < prev2.val:
        return "bear", "стоимость вчера полностью ниже позавчерашней (медвежье смещение)"
    d = (prev.poc - prev2.poc) / w
    if d > 0.35:
        return "bull", "стоимость смещается вверх (POC вчера выше позавчерашнего)"
    if d < -0.35:
        return "bear", "стоимость смещается вниз (POC вчера ниже позавчерашнего)"
    return "neutral", "стоимость перекрывается с предыдущим днём (баланс)"
