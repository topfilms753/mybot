"""Follows signals on 1m candles, reports TP1 / TP2 / SL and keeps a full trade journal."""
import pandas as pd
from .config import load_json, save_json
from .strategy import fmt

EXPIRE_H = 12


def _r_of(o, kind):
    risk = abs(o["entry"] - o["sl"])
    if kind == "loss":
        return -1.0
    if kind == "be":
        return 0.5 * abs(o["tp1"] - o["entry"]) / risk
    if o["tp1_hit"]:
        return 0.5 * abs(o["tp1"] - o["entry"]) / risk + 0.5 * o["rr"]
    return o["rr"]


class Tracker:
    def __init__(self):
        self.open = load_json("open_signals", [])
        self.history = load_json("history", [])     # closed trades

    def add(self, s):
        self.open.append({"sym": s.sym, "side": s.side, "setup": s.setup, "score": s.score, "entry": s.entry,
                          "sl": s.sl, "tp1": s.tp1, "tp2": s.tp2, "rr": s.rr, "t": str(s.bar_time), "tp1_hit": False})
        self.save()

    def save(self):
        save_json("open_signals", self.open)
        save_json("history", self.history[-500:])

    def _close(self, o, kind, r):
        self.history.append({"sym": o["sym"], "side": o["side"], "setup": o["setup"], "kind": kind, "r": round(r, 3),
                             "t": o["t"], "closed": str(pd.Timestamp.now(tz="UTC"))})

    def update(self, cli, notify):
        keep = []
        for o in self.open:
            try:
                t0 = pd.Timestamp(o["t"])
                df = cli.klines(o["sym"], "1m", start=int(t0.timestamp() * 1000), limit=1000)
            except Exception:
                keep.append(o); continue
            o["last"] = float(df.close.iloc[-1]) if len(df) else o["entry"]
            long, done = o["side"] == "LONG", False
            sl = o["entry"] if o["tp1_hit"] else o["sl"]
            for t, r in df.iterrows():
                if t < t0:
                    continue
                hit_sl = r.low <= sl if long else r.high >= sl
                hit_tp1 = o["tp1"] and not o["tp1_hit"] and ((r.high >= o["tp1"]) if long else (r.low <= o["tp1"]))
                hit_tp2 = r.high >= o["tp2"] if long else r.low <= o["tp2"]
                if hit_sl:
                    if o["tp1_hit"]:
                        self._close(o, "be", _r_of(o, "be"))
                        notify(f"⚪️ {o['sym']} {o['side']}: после TP1 возврат в безубыток — сделка закрыта ({_r_of(o,'be'):+.2f}R).")
                    else:
                        self._close(o, "loss", -1)
                        notify(f"❌ {o['sym']} {o['side']}: Stop Loss {fmt(o['sl'])} (−1R).")
                    done = True; break
                if hit_tp1:
                    o["tp1_hit"] = True; sl = o["entry"]
                    notify(f"🎯 {o['sym']} {o['side']}: TP1 {fmt(o['tp1'])} — фиксируйте часть, стоп в безубыток.")
                if hit_tp2:
                    r_ = _r_of(o, "win")
                    self._close(o, "win", r_)
                    notify(f"✅ {o['sym']} {o['side']}: TP2 {fmt(o['tp2'])} ({r_:+.2f}R).")
                    done = True; break
            if not done:
                if pd.Timestamp.now(tz="UTC") - t0 > pd.Timedelta(hours=EXPIRE_H):
                    self._close(o, "expired", 0)
                    notify(f"⌛️ {o['sym']} {o['side']}: сигнал устарел (>{EXPIRE_H}ч), слежение прекращено.")
                else:
                    keep.append(o)
        self.open = keep
        self.save()

    # ------------------------------------------------------------- reports
    def reset(self):
        self.open, self.history = [], []
        self.save()

    def report(self):
        h = [x for x in self.history if x["kind"] != "expired"]
        wins = [x for x in h if x["kind"] == "win"]
        loss = [x for x in h if x["kind"] == "loss"]
        be = [x for x in h if x["kind"] == "be"]
        n = len(h)
        tot = sum(x["r"] for x in h)
        gp = sum(x["r"] for x in h if x["r"] > 0)
        gl = -sum(x["r"] for x in h if x["r"] < 0)
        pos = sum(1 for x in h if x["r"] > 0)
        txt = ("📊 Статистика сигналов\n"
               f"Открыто сейчас: {len(self.open)}\n"
               f"Закрыто: {n}  (✅ TP2: {len(wins)} | ❌ SL: {len(loss)} | ⚪️ BE после TP1: {len(be)})\n"
               f"Винрейт (TP2 / все): {len(wins)/n*100 if n else 0:.0f}%\n"
               f"В плюсе (TP2 + BE+): {pos/n*100 if n else 0:.0f}%\n"
               f"Итог: {tot:+.2f}R | средняя: {tot/n if n else 0:+.2f}R | profit factor: {gp/gl if gl else (float('inf') if gp else 0):.2f}\n")
        for key, title in (("side", "По сторонам"), ("setup", "По сетапам")):
            groups = {}
            for x in h:
                groups.setdefault(x[key], []).append(x)
            if groups:
                txt += f"\n{title}:\n"
                for k, v in groups.items():
                    w = sum(1 for x in v if x["kind"] == "win")
                    txt += f"• {k}: {len(v)} сделок, TP2 {w/len(v)*100:.0f}%, {sum(x['r'] for x in v):+.2f}R\n"
        last = h[-5:][::-1]
        if last:
            txt += "\nПоследние:\n" + "\n".join(
                f"{'✅' if x['kind']=='win' else '❌' if x['kind']=='loss' else '⚪️'} {x['sym']} {x['side']} {x['r']:+.2f}R" for x in last)
        return txt

    def open_report(self):
        if not self.open:
            return "📂 Открытых сделок нет."
        lines = [f"📂 Открытые сделки ({len(self.open)}):"]
        for o in self.open:
            risk = abs(o["entry"] - o["sl"])
            last = o.get("last", o["entry"])
            r = ((last - o["entry"]) if o["side"] == "LONG" else (o["entry"] - last)) / risk
            lines.append(f"{'🟢' if o['side']=='LONG' else '🔴'} {o['sym']} {o['side']} [{o['setup']}] вход {fmt(o['entry'])} → сейчас {fmt(last)} "
                         f"({r:+.2f}R) | SL {fmt(o['sl'])} | TP2 {fmt(o['tp2'])}" + (" | TP1 ✓" if o["tp1_hit"] else ""))
        return "\n".join(lines)
