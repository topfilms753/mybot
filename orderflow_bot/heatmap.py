"""Heat-map approximation: periodic order-book snapshots -> persistent liquidity walls."""
from collections import deque
import numpy as np
import pandas as pd


class HeatMap:
    def __init__(self, keep=90, wall_mult=4.0, persist=0.6, min_snaps=5, floor_usd=200_000):
        self.snaps = deque(maxlen=keep)   # (ts, mid, {bin_idx: usd}, {bin_idx: usd})
        self.bin = None
        self.wall_mult, self.persist, self.min_snaps, self.floor = wall_mult, persist, min_snaps, floor_usd

    def ready(self):
        return len(self.snaps) >= self.min_snaps

    def add(self, ts, bids, asks):
        if not bids or not asks:
            return
        mid = (bids[0][0] + asks[0][0]) / 2
        if self.bin is None:
            self.bin = mid * 0.0003
        lim = mid * 0.03
        b, a = {}, {}
        for p, q in bids:
            if mid - p <= lim:
                k = int(p // self.bin)
                b[k] = b.get(k, 0) + p * q
        for p, q in asks:
            if p - mid <= lim:
                k = int(p // self.bin)
                a[k] = a.get(k, 0) + p * q
        self.snaps.append((ts, mid, b, a))

    def _price(self, k):
        return (k + 0.5) * self.bin

    def walls(self):
        if not self.ready():
            return []
        out = []
        last = self.snaps[-1]
        for side, idx in (("bid", 2), ("ask", 3)):
            cur = last[idx]
            if not cur:
                continue
            vals = np.array(list(cur.values()))
            med = float(np.median(vals))
            thr = max(self.wall_mult * med, self.floor)
            for k, usd in cur.items():
                if usd < thr:
                    continue
                pres = np.mean([s[idx].get(k, 0) >= 0.5 * usd for s in self.snaps])
                if pres >= self.persist:
                    out.append({"price": self._price(k), "side": side, "usd": usd, "persist": float(pres)})
        # merge neighbours
        out.sort(key=lambda w: w["price"])
        merged = []
        for w in out:
            if merged and merged[-1]["side"] == w["side"] and abs(merged[-1]["price"] - w["price"]) <= 2 * self.bin:
                m = merged[-1]
                tot = m["usd"] + w["usd"]
                m["price"] = (m["price"] * m["usd"] + w["price"] * w["usd"]) / tot
                m["usd"] = tot
            else:
                merged.append(dict(w))
        return merged

    def balance(self, pct=0.004):
        """(ask_usd, bid_usd) within pct of mid -> thin side is easier to break."""
        if not self.snaps:
            return None
        ts, mid, b, a = self.snaps[-1]
        lim = int(mid * pct / self.bin)
        m = int(mid // self.bin)
        bid = sum(v for k, v in b.items() if m - lim <= k <= m)
        ask = sum(v for k, v in a.items() if m <= k <= m + lim)
        return ask, bid

    def matrix(self, pmin, pmax):
        if not self.snaps or self.bin is None:
            return None
        k0, k1 = int(pmin // self.bin), int(pmax // self.bin) + 1
        M = np.zeros((k1 - k0, len(self.snaps)))
        for j, (ts, mid, b, a) in enumerate(self.snaps):
            for d in (b, a):
                for k, v in d.items():
                    if k0 <= k < k1:
                        M[k - k0, j] = v
        ts = [pd.Timestamp(s[0]) for s in self.snaps]
        return M, ts, k0 * self.bin, k1 * self.bin
