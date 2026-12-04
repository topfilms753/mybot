"""Binance market-data client. Futures first, auto-fallback to spot mirrors
(GitHub runners are in the US and fapi/api.binance.com can answer 451)."""
import time, logging
import requests
import pandas as pd

log = logging.getLogger("binance")

FUT_HOSTS = ["https://fapi.binance.com"]
SPOT_HOSTS = ["https://data-api.binance.vision", "https://api.binance.com",
              "https://api1.binance.com", "https://api2.binance.com",
              "https://api3.binance.com", "https://api4.binance.com"]
PATHS = {
    "fut": {"klines": "/fapi/v1/klines", "depth": "/fapi/v1/depth",
            "agg": "/fapi/v1/aggTrades", "t24": "/fapi/v1/ticker/24hr"},
    "spot": {"klines": "/api/v3/klines", "depth": "/api/v3/depth",
             "agg": "/api/v3/aggTrades", "t24": "/api/v3/ticker/24hr"},
}
STABLE = {"USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI", "EUR", "AEUR", "USD1", "XUSD", "RLUSD"}
COLS = ["t", "open", "high", "low", "close", "vol", "ct", "qv", "n", "tb", "tbq", "ig"]


class BadRequest(Exception):
    pass


class Binance:
    def __init__(self, prefer=None):
        order = []
        if prefer != "spot":
            order += [("fut", h) for h in FUT_HOSTS]
        order += [("spot", h) for h in SPOT_HOSTS]
        self.order, self.i = order, 0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "orderflow-bot/1.0"

    @property
    def mode(self):
        return self.order[self.i][0]

    def _get(self, key, params, timeout=15):
        last = None
        for step in range(len(self.order)):
            idx = (self.i + step) % len(self.order)
            mode, host = self.order[idx]
            try:
                r = self.s.get(host + PATHS[mode][key], params=params, timeout=timeout)
            except requests.RequestException as e:
                last = e
                continue
            if r.status_code == 200:
                if idx != self.i:
                    log.warning("switched to %s %s", mode, host)
                    self.i = idx
                return r.json()
            if r.status_code == 400:
                raise BadRequest(r.text[:200])
            if r.status_code in (418, 429):
                time.sleep(min(int(r.headers.get("Retry-After", "5")), 30))
            last = RuntimeError(f"{host} -> {r.status_code}")
        raise RuntimeError(f"all hosts failed: {last}")

    # ---------------------------------------------------------------- klines
    @staticmethod
    def _parse(raw):
        if not raw:
            return pd.DataFrame(columns=COLS[1:]).astype(float)
        df = pd.DataFrame(raw, columns=COLS)
        for c in COLS[1:]:
            df[c] = df[c].astype(float)
        df["t"] = pd.to_datetime(df["t"], unit="ms", utc=True)
        df = df.set_index("t").drop(columns=["ig"])
        df["delta"] = 2 * df["tb"] - df["vol"]          # taker buy - taker sell (base)
        return df

    def klines(self, symbol, interval="1m", start=None, end=None, limit=1000):
        p = {"symbol": symbol, "interval": interval, "limit": limit}
        if start is not None:
            p["startTime"] = int(start)
        if end is not None:
            p["endTime"] = int(end)
        return self._parse(self._get("klines", p))

    def klines_range(self, symbol, start_ms, end_ms, interval="1m"):
        out, cur = [], int(start_ms)
        while cur < end_ms:
            df = self.klines(symbol, interval, start=cur, end=end_ms, limit=1000)
            if df.empty:
                break
            out.append(df)
            cur = int(df.index[-1].timestamp() * 1000) + 60_000
            if len(df) < 1000:
                break
        if not out:
            return self._parse([])
        res = pd.concat(out)
        return res[~res.index.duplicated(keep="last")]

    # ----------------------------------------------------------- depth/trades
    def depth(self, symbol, limit=1000):
        d = self._get("depth", {"symbol": symbol, "limit": limit})
        f = lambda a: [(float(p), float(q)) for p, q in a]
        return f(d["bids"]), f(d["asks"])

    def agg_trades(self, symbol, from_id=None, limit=1000):
        p = {"symbol": symbol, "limit": limit}
        if from_id is not None:
            p["fromId"] = int(from_id)
        raw = self._get("agg", p)
        # (id, ts_ms, price, qty, buyer_is_aggressor)
        return [(x["a"], x["T"], float(x["p"]), float(x["q"]), not x["m"]) for x in raw]

    # --------------------------------------------------------------- universe
    def top_symbols(self, n=15):
        rows = self._get("t24", {})
        res = []
        for r in rows:
            s = r["symbol"]
            if not s.endswith("USDT"):
                continue
            base = s[:-4]
            if base in STABLE or base.endswith(("UP", "DOWN", "BULL", "BEAR")):
                continue
            res.append((float(r["quoteVolume"]), s))
        res.sort(reverse=True)
        return [s for _, s in res[:n]]
