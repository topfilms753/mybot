"""Order Flow strategy: Context -> Location -> Confirmation (+ risk 1:1.5 / 1:2)."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from .orderflow import recent_reads, any_flag, cvd_slope, cvd_divergence, exhaustion, TF_MIN
from .profile import delta_levels, value_migration


def fmt(p):
    p = float(p)
    if p >= 1000: return f"{p:,.1f}"
    if p >= 10: return f"{p:.3f}"
    if p >= 1: return f"{p:.4f}"
    return f"{p:.6f}"


def usd(v):
    return f"${v/1e6:.1f}M" if v >= 1e6 else f"${v/1e3:.0f}K"


@dataclass
class SymbolData:
    sym: str
    tf: str
    df: pd.DataFrame
    ref: object
    ref_src: str
    prev: object
    prev2: object
    pdh: float = None
    pdl: float = None
    asia: tuple = None
    heat: object = None
    trades: object = None
    use_heat: bool = True


@dataclass
class Signal:
    sym: str
    tf: str
    side: str            # LONG / SHORT
    setup: str
    score: int
    entry: float
    sl: float
    tp1: float
    tp2: float
    rr: float
    bar_time: pd.Timestamp
    sections: dict = field(default_factory=dict)
    levels: list = field(default_factory=list)     # for chart: (price, label, kind)
    walls: list = field(default_factory=list)
    reads: list = field(default_factory=list)
    div: dict = None
    bubbles: list = field(default_factory=list)


SETUP_NAME = {"fade": "Fade края стоимости (failed auction)", "breakout": "Пробой value area с агрессией",
              "lvn": "Реакция на LVN (low volume node)"}


def _tp_plan(side, entry, sl, atr, cands, walls, rr_target, min_rr, max_risk_atr=3.5):
    d = 1 if side == "LONG" else -1
    risk = abs(entry - sl)
    if risk < 0.4 * atr:
        sl = entry - d * 0.4 * atr
        risk = 0.4 * atr
    if risk > max_risk_atr * atr:
        return None, f"стоп слишком далеко (>{max_risk_atr:g} ATR)"
    buf = 0.1 * atr
    target = entry + d * rr_target * risk
    pool = []
    for p, lab, kind in cands:
        if (p - entry) * d > 0:
            pool.append(((p - entry) * d / risk, p, lab, kind))
    for w in walls:                      # sell walls block longs, bid walls block shorts
        if (w["side"] == "ask" and d > 0 and w["price"] > entry) or (w["side"] == "bid" and d < 0 and w["price"] < entry):
            lab = f"{'стена продавцов' if w['side']=='ask' else 'стена покупателей'} {usd(w['usd'])}"
            pool.append(((w["price"] - entry) * d / risk, w["price"] - d * buf, lab, "wall"))
    pool.sort()
    wall_hit = [x for x in pool if x[3] == "wall" and x[0] <= rr_target]
    if wall_hit and wall_hit[0][0] < min_rr:
        return None, f"на пути {wall_hit[0][2]} ближе {min_rr}R — места для движения нет"
    mid = [x for x in pool if min_rr <= x[0] < rr_target]
    if mid:
        tp2, why = mid[0][1], f"TP на уровне ликвидности: {mid[0][2]}"
        rr = abs(tp2 - entry) / risk
    else:
        tp2, rr = target, rr_target
        why = f"TP = {rr_target:g}R (ближайшая цель за пределами)"
    part = [x for x in pool if 0.6 <= x[0] < rr - 0.2 and x[3] != "wall"]
    tp1, tp1_lab = (part[0][1], part[0][2]) if part else (None, None)
    return dict(sl=sl, risk=risk, tp1=tp1, tp1_lab=tp1_lab, tp2=tp2, rr=rr, why=why), None


def analyze(d: SymbolData, cfg: dict):
    df = d.df
    if len(df) < 60 or d.ref is None or d.prev is None:
        return []
    ref, prev, atr = d.ref, d.prev, float(df.atr.iloc[-1])
    L, price = df.iloc[-1], float(df.close.iloc[-1])
    tol = max(0.3 * atr, 1.5 * ref.bin)
    reads = recent_reads(df, 6)
    div = cvd_divergence(df)
    exh = exhaustion(df)
    slope = cvd_slope(df)
    bias, bias_txt = value_migration(prev, d.prev2)
    last6 = df.iloc[-6:]
    hi6, lo6 = float(last6.high.max()), float(last6.low.min())
    closes = df.close.iloc[-2:]
    phase = "balance"
    if (closes > ref.vah).all(): phase = "imb_up"
    elif (closes < ref.val).all(): phase = "imb_down"
    walls = d.heat.walls() if (d.use_heat and d.heat and d.heat.ready()) else []
    heat_ok = bool(d.use_heat and d.heat and d.heat.ready())
    bal = d.heat.balance() if heat_ok else None
    tf_min = TF_MIN[d.tf]
    t0 = df.index[-3]
    bub_all = d.trades.bubbles(df.index[-30]) if d.trades else []
    big_buy, big_sell = d.trades.window(t0, df.index[-1] + pd.Timedelta(minutes=tf_min)) if d.trades else (0, 0)
    dlev = delta_levels(ref)
    sess = d.ref_src.startswith("сессия")
    nm = "сессии" if sess else "вчера"
    ctx_line = (f"Фаза: {'БАЛАНС (цена внутри value area)' if phase=='balance' else ('ДИСБАЛАНС вверх — цена принята выше VAH' if phase=='imb_up' else 'ДИСБАЛАНС вниз — цена принята ниже VAL')}. "
                f"Опорный профиль: {d.ref_src}, форма дня: {ref.shape}. {bias_txt[0].upper()+bias_txt[1:]}.")
    asia_hi, asia_lo = d.asia if d.asia else (None, None)

    def touch_levels(side):
        if side == "SHORT":
            lv = [(f"VAH {nm}", ref.vah), ("VAH вчера", prev.vah), ("PDH (хай вчера)", d.pdh), ("Asia High", asia_hi)]
        else:
            lv = [(f"VAL {nm}", ref.val), ("VAL вчера", prev.val), ("PDL (лой вчера)", d.pdl), ("Asia Low", asia_lo)]
        out = []
        for n, p in lv:
            if p is None: continue
            if side == "SHORT" and hi6 >= p - tol and price < p: out.append((n, p))
            if side == "LONG" and lo6 <= p + tol and price > p: out.append((n, p))
        return out

    def cands_for(side, setup):
        d_ = 1 if side == "LONG" else -1
        c = [(ref.poc, f"POC {nm}", "poc"), (prev.poc, "POC вчера", "poc"),
             (ref.vah, f"VAH {nm}", "va"), (ref.val, f"VAL {nm}", "va"),
             (prev.vah, "VAH вчера", "va"), (prev.val, "VAL вчера", "va")]
        for nme, p in (("PDH", d.pdh), ("PDL", d.pdl), ("Asia High", asia_hi), ("Asia Low", asia_lo)):
            if p is not None: c.append((p, nme, "pd"))
        for pr in (ref, prev):
            for h in pr.hvns: c.append((h["peak"], "HVN / локальный POC", "hvn"))
            for z in pr.lvns:
                near, far = (z["lo"], z["hi"]) if d_ > 0 else (z["hi"], z["lo"])
                c.append((far if setup == "breakout" else near,
                          "конец LVN" if setup == "breakout" else "начало LVN", "lvn"))
        return c

    def finish(side, setup, loc, trig_pts, trig_txt, sl_raw, ctx_pts, ctx_txt, extra_levels):
        d_ = 1 if side == "LONG" else -1
        sc = ctx_pts + trig_pts
        conf = []
        loc_names = [n for n, _ in loc]
        sc += 2 + (1 if len(loc) >= 2 else 0)
        loc_txt = f"Цена у {' + '.join(loc_names)}" + (" — совпадение нескольких уровней (+1)" if len(loc) >= 2 else "")
        # CVD
        if (slope * d_) > 0:
            sc += 1; conf.append("CVD идёт в сторону сделки — усилие совпадает с результатом")
        dv = div["bear" if side == "SHORT" else "bull"]
        if dv and setup != "breakout":
            sc += 1
            conf.append("CVD-дивергенция: " + ("цена обновила экстремум, а CVD нет (истощение)" if dv["type"] == "exhaustion"
                                              else "CVD растёт/падает против цены — усилие поглощено"))
        if setup != "breakout" and exh == ("up" if side == "SHORT" else "down"):
            sc += 1; conf.append("Истощение: ход идёт на угасающем объёме и дельте")
        opp, own = (big_buy, big_sell) if side == "SHORT" else (big_sell, big_buy)
        if own > 1.5 * max(opp, 1) and own > 0:
            sc += 1; conf.append(f"Big trades: агрессивные {'продажи' if side=='SHORT' else 'покупки'} {usd(own)} против {usd(opp)}")
        if any(r["plr"] == d_ for r in reads[-3:]) and setup == "breakout":
            sc += 1; conf.append("Path of least resistance: большой результат на малом объёме — впереди нет ликвидности")
        heat_txt = "Тепловая карта (снимки стакана) ещё накапливается — оценка по ней не учтена." if not heat_ok else None
        if heat_ok:
            ahead = [w for w in walls if (w["side"] == ("ask" if d_ > 0 else "bid")) and (w["price"] - price) * d_ > 0]
            if ahead:
                w = min(ahead, key=lambda w: abs(w["price"] - price))
                sc += 1
                heat_txt = (f"Ликвидность по ходу сделки: {'стена продавцов' if d_>0 else 'стена покупателей'} {usd(w['usd'])} "
                            f"@ {fmt(w['price'])} — ликвидность по ходу; если она ближе цели, TP ставится перед ней.")
            else:
                heat_txt = "В направлении сделки значимых стен нет — путь свободен."
            if bal:
                ask, bid = bal
                thin_ok = (ask < bid * 0.7) if d_ > 0 else (bid < ask * 0.7)
                if thin_ok:
                    sc += 1
                    heat_txt += f" Тонкая сторона стакана — в нашу сторону (ask {usd(ask)} / bid {usd(bid)})."
        # delta levels ahead
        dl_txt = None
        ahead_d = [x for x in dlev if (x["price"] - price) * d_ > 0 and x["side"] == ("bear" if d_ > 0 else "bull")]
        if ahead_d and setup == "breakout":
            sc -= 1
            dl_txt = f"Осторожно: впереди дельта-уровень оппонента @ {fmt(ahead_d[0]['price'])} (-1)"
        # Asia caution
        if setup == "breakout" and asia_hi and side == "LONG" and 0 < price - asia_hi < 2 * atr:
            sc -= 1; conf.append("Пробой Asia High — статистически часто failed auction (-1)")
        if setup == "breakout" and asia_lo and side == "SHORT" and 0 < asia_lo - price < 2 * atr:
            sc -= 1; conf.append("Пробой Asia Low — статистически часто failed auction (-1)")
        buf = 0.15 * atr
        sl = sl_raw - d_ * buf
        plan, why_no = _tp_plan(side, price, sl, atr, cands_for(side, setup), walls, cfg["rr_target"], min(cfg["min_rr"], cfg["rr_target"]), cfg["max_risk_atr"])
        if plan is None:
            return None
        sl, risk = plan["sl"], plan["risk"]
        sec = {"Контекст": ctx_txt, "Локация": loc_txt, "Триггер": trig_txt,
               "Подтверждения": "\n".join("• " + c for c in conf) if conf else "—"}
        if heat_txt: sec["Тепловая карта"] = heat_txt
        if dl_txt: sec["Дельта-уровни"] = dl_txt
        tp_lines = [f"Стоп {fmt(sl)}: за экстремумом зоны поглощения/зачистки + 0.15 ATR (риск {risk/price*100:.2f}%, {risk/atr:.1f} ATR) — если цена вернётся туда, идея неверна."]
        if plan["tp1"]: tp_lines.append(f"TP1 {fmt(plan['tp1'])} — {plan['tp1_lab']}: частичная фиксация и стоп в безубыток.")
        tp_lines.append(f"TP2 {fmt(plan['tp2'])} — {plan['why']}; RR 1:{plan['rr']:.2f}.")
        sec["Стоп и тейк"] = "\n".join(tp_lines)
        sec["Управление"] = ("Если на следующих свечах противоположная сторона снова проявляет агрессию, а наша поглощается — выходить раньше. "
                             "Не гнаться за 1:5, один откат выбьет.")
        lv = [(ref.vah, f"VAH {nm}", "va"), (ref.val, f"VAL {nm}", "va"), (ref.poc, f"POC {nm}", "poc"),
              (prev.vah, "VAH вчера", "pva"), (prev.val, "VAL вчера", "pva"), (prev.poc, "POC вчера", "ppoc")]
        for nme, p in (("PDH", d.pdh), ("PDL", d.pdl), ("Asia H", asia_hi), ("Asia L", asia_lo)):
            if p is not None: lv.append((p, nme, "pd"))
        return Signal(d.sym, d.tf, side, setup, int(sc), price, sl, plan["tp1"], plan["tp2"], plan["rr"],
                      df.index[-1], sec, lv + extra_levels, walls, reads, dv, bub_all)

    out = []
    # ---------------------------------------------------------------- FADE
    if cfg["setup_fade"]:
        for side in ("SHORT", "LONG"):
            if not cfg["allow_" + side.lower()]: continue
            loc = touch_levels(side)
            if not loc: continue
            if side == "SHORT":
                ok = any_flag(reads, "buy_abs", 3) and any_flag(reads, "sell_aggr", 2)
                txt = "Покупатели поглощены (большое усилие вверх без результата), затем продавцы агрессивно закрыли свечу вниз — классический триггер."
                sl_raw = hi6
                pts = 1 + (1 if phase == "balance" else 0) + (1 if bias == "bear" else 0) - (1 if bias == "bull" else 0)
            else:
                ok = any_flag(reads, "sell_abs", 3) and any_flag(reads, "buy_aggr", 2)
                txt = "Продавцы поглощены (большое усилие вниз без результата), затем покупатели агрессивно закрыли свечу вверх — классический триггер."
                sl_raw = lo6
                pts = 1 + (1 if phase == "balance" else 0) + (1 if bias == "bull" else 0) - (1 if bias == "bear" else 0)
            if not ok: continue
            ctx = ctx_line + " Fade: выход за край стоимости не принят, цена вернулась внутрь — failed auction."
            s = finish(side, "fade", loc, 3, txt, sl_raw, max(0, min(3, pts)), ctx, [])
            if s: out.append(s)
    # ------------------------------------------------------------ BREAKOUT
    if cfg["setup_breakout"]:
        for side in ("LONG", "SHORT"):
            if not cfg["allow_" + side.lower()]: continue
            edges = [(f"VAH {nm}", ref.vah), ("VAH вчера", prev.vah)] if side == "LONG" else [(f"VAL {nm}", ref.val), ("VAL вчера", prev.val)]
            for n, e in edges:
                if side == "LONG":
                    broke = price > e + 0.05 * atr and (df.close.iloc[-4:-1] <= e + tol).any()
                    ok = broke and any_flag(reads, "buy_aggr", 2) and not any_flag(reads, "buy_abs", 3)
                    sl_raw = min(float(df.low.iloc[-3:].min()), e)
                    pts = 1 + (1 if bias == "bull" else 0) + (1 if ref.shape == "P" else 0) - (1 if bias == "bear" else 0)
                    extra = "Продавцы поглощены на пробое" if any_flag(reads, "sell_abs", 4) else None
                else:
                    broke = price < e - 0.05 * atr and (df.close.iloc[-4:-1] >= e - tol).any()
                    ok = broke and any_flag(reads, "sell_aggr", 2) and not any_flag(reads, "sell_abs", 3)
                    sl_raw = max(float(df.high.iloc[-3:].max()), e)
                    pts = 1 + (1 if bias == "bear" else 0) + (1 if ref.shape == "b" else 0) - (1 if bias == "bull" else 0)
                    extra = "Покупатели поглощены на пробое" if any_flag(reads, "buy_abs", 4) else None
                if not ok: continue
                txt = (f"Закрытие {'выше' if side=='LONG' else 'ниже'} {n} ({fmt(e)}) с агрессией {'покупателей' if side=='LONG' else 'продавцов'}: "
                       f"большая дельта + сильное закрытие + результат. На краю нет поглощения нашей стороны (не входим туда, где уже поглощали).")
                bonus = 1 if extra else 0
                ctx = ctx_line + " Пробой: цена принята за краем стоимости — переход баланс → дисбаланс (price discovery)."
                s = finish(side, "breakout", [(n, e)], 2 + bonus, txt + (" " + extra + "." if extra else ""), sl_raw,
                           max(0, min(3, pts)), ctx, [])
                if s: out.append(s)
                break
    # ----------------------------------------------------------------- LVN
    if cfg["setup_lvn"]:
        zones = [(z, "сессии/вчера") for z in ref.lvns] + [(z, "вчера") for z in prev.lvns]
        for z, _ in zones:
            lo_, hi_ = z["lo"] - tol, z["hi"] + tol
            touched = any(float(r.low) <= hi_ and float(r.high) >= lo_ for r in last6.iloc[-3:].itertuples())
            if not touched: continue
            from_below = float(df.close.iloc[-6]) < z["lo"] and price < z["mid"]
            from_above = float(df.close.iloc[-6]) > z["hi"] and price > z["mid"]
            for side, cond in (("SHORT", from_below), ("LONG", from_above)):
                if not cond or not cfg["allow_" + side.lower()]: continue
                aligned = (bias == "bear" or phase == "imb_down") if side == "SHORT" else (bias == "bull" or phase == "imb_up")
                against = (bias == "bull" or phase == "imb_up") if side == "SHORT" else (bias == "bear" or phase == "imb_down")
                if against: continue
                if side == "SHORT":
                    rev = any_flag(reads, "buy_abs", 3) and any_flag(reads, "sell_aggr", 2)
                    agg = any_flag(reads, "sell_aggr", 2) and slope < 0 and float(L.vr) >= 1.2
                    sl_raw = max(hi6, z["hi"])
                else:
                    rev = any_flag(reads, "sell_abs", 3) and any_flag(reads, "buy_aggr", 2)
                    agg = any_flag(reads, "buy_aggr", 2) and slope > 0 and float(L.vr) >= 1.2
                    sl_raw = min(lo6, z["lo"])
                if not (rev or agg): continue
                txt = ("Поглощение + агрессия оппонента после касания LVN." if rev else
                       "После касания LVN агрессия идёт по контексту, CVD и объём подтверждают.")
                pts = 2 if aligned else 1
                ctx = ctx_line + " В low volume node участники взаимодействуют: цена либо проскакивает, либо разворачивается — ждём реакцию."
                s = finish(side, "lvn", [(f"LVN {fmt(z['lo'])}–{fmt(z['hi'])}", z["mid"])], 3 if rev else 2, txt, sl_raw,
                           pts, ctx, [(z["lo"], "LVN", "lvn_lo"), (z["hi"], "LVN", "lvn_hi")])
                if s: out.append(s)
    out = [s for s in out if s.score >= cfg["min_score"]]
    out.sort(key=lambda s: -s.score)
    return out[:1]


def format_text(s: Signal):
    e = "🟢" if s.side == "LONG" else "🔴"
    head = (f"{e} {s.side} {s.sym} ({s.tf})\n{SETUP_NAME[s.setup]}\nОценка: {s.score}/16 | "
            f"свеча {s.bar_time.strftime('%d.%m %H:%M')} UTC\n\n"
            f"Вход: {fmt(s.entry)} (по закрытию триггерной свечи)\nStop Loss: {fmt(s.sl)}\n")
    if s.tp1: head += f"TP1: {fmt(s.tp1)} (частично, SL → BE)\n"
    head += f"TP2: {fmt(s.tp2)}\nRR: 1:{s.rr:.2f}\n"
    body = "\nПОЧЕМУ ВХОДИМ:\n"
    n = 1
    for k, v in s.sections.items():
        body += f"\n{n}) {k}\n{v}\n"; n += 1
    return head, body
