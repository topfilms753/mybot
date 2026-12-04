"""Per-symbol incremental data: closed 1m candles, yesterday profiles, depth snapshots, trades."""
import time, logging
import pandas as pd
from .orderflow import resample, enrich, Trades
from .heatmap import HeatMap
from .profile import build_profile
from .strategy import SymbolData

log = logging.getLogger("feed")
MIN = pd.Timedelta(minutes=1)


class SymbolFeed:
    def __init__(self, sym, cli):
        self.sym, self.cli = sym, cli
        self.k1 = None
        self.day = None
        self.prev = self.prev2 = None
        self.pdh = self.pdl = None
        self.heat = HeatMap()
        self.trades = Trades()
        self.last_bar = None
        self.va_pct = None

    def _now(self):
        return pd.Timestamp.now(tz="UTC")

    def refresh(self, use_heat, va_pct):
        now = self._now()
        day0 = now.normalize()
        ms = lambda t: int(t.timestamp() * 1000)
        if self.k1 is None:
            self.k1 = self.cli.klines_range(self.sym, ms(day0 - pd.Timedelta(hours=14)), ms(now))
        else:
            new = self.cli.klines(self.sym, "1m", start=ms(self.k1.index[-1] + MIN), limit=1000)
            if len(new):
                self.k1 = pd.concat([self.k1, new])
                self.k1 = self.k1[~self.k1.index.duplicated(keep="last")]
        self.k1 = self.k1[self.k1.ct <= ms(now)]            # only closed candles
        self.k1 = self.k1[self.k1.index >= now - pd.Timedelta(hours=40)]
        if self.day != day0 or self.va_pct != va_pct:
            self._daily(day0, va_pct)
        if use_heat:
            try:
                b, a = self.cli.depth(self.sym)
                self.heat.add(now, b, a)
            except Exception as e:
                log.debug("depth %s: %s", self.sym, e)
            self.trades.update(self.cli, self.sym)

    def _daily(self, day0, va_pct):
        ms = lambda t: int(t.timestamp() * 1000)
        d = self.cli.klines_range(self.sym, ms(day0 - pd.Timedelta(days=2)), ms(day0))
        y = d[d.index >= day0 - pd.Timedelta(days=1)]
        yy = d[d.index < day0 - pd.Timedelta(days=1)]
        self.prev = build_profile(y, va_pct=va_pct) if len(y) > 600 else None
        self.prev2 = build_profile(yy, va_pct=va_pct) if len(yy) > 600 else None
        self.pdh = float(y.high.max()) if len(y) else None
        self.pdl = float(y.low.min()) if len(y) else None
        self.day, self.va_pct = day0, va_pct

    def build(self, cfg):
        """Returns SymbolData for a NEW closed entry-TF bar, else None."""
        if self.k1 is None or len(self.k1) < 200:
            return None
        tf = cfg["entry_tf"]
        df = enrich(resample(self.k1, tf))
        if len(df) < 60 or df.index[-1] == self.last_bar:
            return None
        self.last_bar = df.index[-1]
        now = self._now()
        day0 = now.normalize()
        today = self.k1[self.k1.index >= day0]
        prev = self.prev
        if prev is None:   # fallback: last ~24h as 'previous' profile
            prev = build_profile(self.k1.iloc[-1440:-120], va_pct=cfg["va_pct"])
        if len(today) >= 180:
            ref, src = build_profile(today.iloc[:-15], va_pct=cfg["va_pct"]), "сессия (с 00:00 UTC)"
        else:
            ref, src = prev, "вчерашний профиль"
        asia = None
        if now.hour >= 8 and len(today) > 480:
            a = today[today.index < day0 + pd.Timedelta(hours=8)]
            asia = (float(a.high.max()), float(a.low.min()))
        return SymbolData(self.sym, tf, df, ref, src, prev, self.prev2, self.pdh, self.pdl, asia,
                          self.heat, self.trades, cfg["use_heatmap"])
