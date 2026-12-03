#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Бэктест CRT-стратегии (те же детекторы, что и в crt_bot.py: MPS-A, MPS-B, Model #1).

Walk-forward: на каждой закрытой свече входного ТФ бот "видит" только прошлое.
Сигнал берётся в момент первого появления. Исход считается по следующим свечам:
  - стоп и цель в одной свече -> считаем стоп (консервативно)
  - TP1 = 50% диапазона, TP2 = противоположный край
  - варианты выхода: split (50% на TP1, остаток в безубыток -> TP2), всё на TP1, всё на TP2
  - сделка живёт до конца свечи C3 (c2_open + 2 * ТФ), затем закрытие по рынку
  - комиссия учитывается за вход и выход (по умолчанию 0.1% за сторону, спот Binance)

Запуск: python backtest.py --symbols 20 --days 180 --tfs 4h,1d
"""
import os, sys, csv, io, json, time, argparse
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import requests

os.environ.setdefault("TELEGRAM_TOKEN", "")
import crt_bot as B
from crt_bot import K, TFSEC

CACHE = os.environ.get("BT_CACHE", "bt_cache")


# ----------------------------------------------------------------------------
# ДАННЫЕ
# ----------------------------------------------------------------------------
def load_klines(sym, tf, start_ts, end_ts):
    os.makedirs(CACHE, exist_ok=True)
    fn = f"{CACHE}/{sym}_{tf}_{int(start_ts // 86400)}_{int(end_ts // 86400)}.npz"
    if os.path.exists(fn):
        d = np.load(fn)
        return K(d["t"], d["o"], d["h"], d["l"], d["c"], d["v"])
    rows, cur = [], start_ts
    while cur < end_ts:
        raw = B.bget("/api/v3/klines", {"symbol": sym, "interval": tf, "limit": 1000,
                                         "startTime": int(cur * 1000), "endTime": int(end_ts * 1000)})
        if not raw:
            break
        rows += raw
        nxt = raw[-1][0] / 1000 + TFSEC[tf]
        if nxt <= cur or len(raw) < 2:
            break
        cur = nxt
    if not rows:
        return None
    a = np.array([[float(x[i]) for i in range(6)] for x in rows])
    now = time.time()
    a = a[(a[:, 0] / 1000 + TFSEC[tf]) <= now]          # только закрытые свечи
    k = K((a[:, 0] // 1000).astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])
    np.savez_compressed(fn, t=k.t, o=k.o, h=k.h, l=k.l, c=k.c, v=k.v)
    return k


def sl_k(k, a, b):
    return K(k.t[a:b], k.o[a:b], k.h[a:b], k.l[a:b], k.c[a:b], k.v[a:b])


# ----------------------------------------------------------------------------
# СИМУЛЯЦИЯ СДЕЛКИ
# ----------------------------------------------------------------------------
def simulate(side, entry, sl, tp1, tp2, H, L, C):
    """Возвращает R-результаты трёх вариантов выхода (без комиссий) и метку исхода."""
    sg = 1 if side == "short" else -1
    h, l, c = (H, L, C) if sg == 1 else (-L, -H, -C)
    e, s_, t1, t2 = sg * entry, sg * sl, sg * tp1, sg * tp2
    risk = s_ - e
    rr1, rr2 = (e - t1) / risk, (e - t2) / risk
    n = len(h)
    rc = (e - c[-1]) / risk if n else 0.0                # закрытие по рынку на таймауте
    # split
    st, hit1, res_split, tag = 0, False, None, "timeout"
    for i in range(n):
        if st == 0:
            if h[i] >= s_:
                res_split, tag = -1.0, "SL"
                break
            if l[i] <= t1:
                st, hit1 = 1, True
                if l[i] <= t2:
                    res_split, tag = 0.5 * rr1 + 0.5 * rr2, "TP2"
                    break
        else:
            if h[i] >= e:
                res_split, tag = 0.5 * rr1, "TP1+BE"
                break
            if l[i] <= t2:
                res_split, tag = 0.5 * rr1 + 0.5 * rr2, "TP2"
                break
    if res_split is None:
        res_split = (0.5 * rr1 + 0.5 * rc) if hit1 else rc
        tag = "TP1+timeout" if hit1 else "timeout"
    # всё на TP1
    r_tp1 = None
    for i in range(n):
        if h[i] >= s_:
            r_tp1 = -1.0
            break
        if l[i] <= t1:
            r_tp1 = rr1
            break
    if r_tp1 is None:
        r_tp1 = rc
    # всё на TP2
    r_tp2 = None
    for i in range(n):
        if h[i] >= s_:
            r_tp2 = -1.0
            break
        if l[i] <= t2:
            r_tp2 = rr2
            break
    if r_tp2 is None:
        r_tp2 = rc
    return dict(split=res_split, tp1=r_tp1, tp2=r_tp2, tag=tag)


# ----------------------------------------------------------------------------
# WALK-FORWARD ПО ОДНОЙ ПАРЕ
# ----------------------------------------------------------------------------
def run_pair(job):
    sym, rank, tf, ltf, days, opts = job
    end = time.time()
    start = end - days * 86400
    try:
        hk = load_klines(sym, tf, start - 4 * TFSEC[tf], end)
        lk = load_klines(sym, ltf, start - 4 * TFSEC[tf] - 30 * TFSEC[ltf], end)
    except Exception as e:
        return sym, tf, [], f"data error: {str(e)[:80]}"
    if hk is None or lk is None or len(hk) < 6 or len(lk) < 100:
        return sym, tf, [], "no data"
    mode = next(m for m, mp in B.LTF_MAP.items() if mp.get(tf) == ltf)
    cfg = dict(B.DEFAULTS)
    cfg.update(tfs=[tf], ltf_mode=mode, models=opts["models"], side=opts["side"], top=10 ** 6, min_rr=opts["min_rr"],
               min_range=opts["min_range"], max_age=1, sessions=opts["sessions"], phase=opts["phase"], c1_body=opts["c1_body"])
    W = int(2 * TFSEC[tf] / TFSEC[ltf]) + 40
    sec = TFSEC[ltf]
    n0 = int(np.searchsorted(lk.t, start))
    seen, trades = set(), []
    for n in range(max(n0, 10), len(lk) + 1):
        t_close = int(lk.t[n - 1]) + sec
        hi = int(np.searchsorted(hk.t, t_close, side="right"))
        if hi < 4:
            continue
        hk_s = sl_k(hk, 0, hi)
        lk_s = sl_k(lk, max(0, n - W), n)
        try:
            sigs = B.analyze(sym, rank, tf, ltf, hk_s, lk_s)
        except Exception:
            continue
        for s in sigs:
            if s["age"] != 0 or s["key"] in seen:
                continue
            seen.add(s["key"])
            if not B.passes(cfg, s):
                continue
            idx0 = int(np.searchsorted(lk.t, s["trig_t"]))
            horizon = s["c2_open"] + 2 * TFSEC[tf]
            idx1 = int(np.searchsorted(lk.t, horizon))
            if idx1 - idx0 < 2:
                continue
            sl_i = slice(idx0 + 1, idx1)
            r = simulate(s["side"], s["entry"], s["sl"], s["tp1"], s["tp2"], lk.h[sl_i], lk.l[sl_i], lk.c[sl_i])
            fee_r = 2 * opts["fee"] / s["risk_pct"]
            trades.append(dict(
                time=s["trig_t"], sym=sym, tf=tf, ltf=ltf, side=s["side"], model=s["model"], phase=s["phase"],
                entry=s["entry"], sl=s["sl"], tp1=s["tp1"], tp2=s["tp2"], risk_pct=round(s["risk_pct"], 3),
                rr1=round(s["rr1"], 2), rr2=round(s["rr2"], 2), range_pct=round(s["range_pct"], 2),
                outcome=r["tag"], r_split=round(r["split"] - fee_r, 3), r_tp1=round(r["tp1"] - fee_r, 3),
                r_tp2=round(r["tp2"] - fee_r, 3), fee_r=round(fee_r, 3)))
    return sym, tf, trades, "ok"


# ----------------------------------------------------------------------------
# СТАТИСТИКА И ОТЧЁТ
# ----------------------------------------------------------------------------
def stats(rs):
    a = np.array(rs, float)
    if len(a) == 0:
        return None
    wins, loss = a[a > 0].sum(), -a[a < 0].sum()
    eq = np.cumsum(a)
    return dict(n=len(a), wr=(a > 0).mean() * 100, avg=a.mean(), tot=a.sum(),
                pf=(wins / loss) if loss > 0 else float("inf"), dd=float((np.maximum.accumulate(eq) - eq).max()))


def row(name, rs):
    s = stats(rs)
    if not s:
        return f"{name:<14}  нет сделок"
    pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return f"{name:<14} {s['n']:>5} {s['wr']:>6.1f}% {s['avg']:>7.2f} {s['tot']:>8.1f} {pf:>6} {s['dd']:>7.1f}"


def report(trades, opts, days, n_syms):
    trades = sorted(trades, key=lambda x: x["time"])
    hdr = f"{'':<14} {'сделок':>5} {'win%':>7} {'avgR':>7} {'сумма R':>8} {'PF':>6} {'maxDD':>7}"
    L = [f"CRT BACKTEST · {days} дн. · монет: {n_syms} · TF: {','.join(opts['tfs'])} · комиссия {opts['fee']}%/сторона", ""]
    if not trades:
        L.append("Сделок не найдено.")
        return "\n".join(L)
    L.append("ВАРИАНТЫ ВЫХОДА (R = риск на сделку, комиссии учтены)")
    L.append(hdr)
    for name, key in (("split 50/50+BE", "r_split"), ("всё на TP1", "r_tp1"), ("всё на TP2", "r_tp2")):
        L.append(row(name, [t[key] for t in trades]))
    for title, key in (("ПО МОДЕЛЯМ", "model"), ("ПО CRT-ТФ", "tf"), ("ПО НАПРАВЛЕНИЮ", "side")):
        L += ["", f"{title} (split 50/50+BE)", hdr]
        for v in sorted(set(t[key] for t in trades)):
            L.append(row(str(v), [t["r_split"] for t in trades if t[key] == v]))
    L += ["", "ИСХОДЫ"]
    for tag in sorted(set(t["outcome"] for t in trades)):
        L.append(f"{tag:<14} {sum(1 for t in trades if t['outcome']==tag)}")
    L += ["", "ПО МЕСЯЦАМ (split)", hdr]
    months = sorted(set(datetime.fromtimestamp(t["time"], timezone.utc).strftime("%Y-%m") for t in trades))
    for m in months:
        L.append(row(m, [t["r_split"] for t in trades if datetime.fromtimestamp(t["time"], timezone.utc).strftime("%Y-%m") == m]))
    L += ["", "ЛУЧШИЕ/ХУДШИЕ МОНЕТЫ (split, мин. 5 сделок)"]
    per = {}
    for t in trades:
        per.setdefault(t["sym"], []).append(t["r_split"])
    per = {k: v for k, v in per.items() if len(v) >= 5}
    ranked = sorted(per.items(), key=lambda kv: sum(kv[1]), reverse=True)
    show = ranked if len(ranked) <= 10 else ranked[:5] + ranked[-5:]
    for k, v in show:
        L.append(row(k, v))
    L += ["", "Оговорки: список монет взят по ТЕКУЩЕМУ объёму (survivorship bias); сделки считаются независимо, без учёта общего капитала и "
              "пересечений; внутри свечи стоп важнее цели; исполнение лимиток MPS-B идеальное (по уровню без проскальзывания)."]
    return "\n".join(L)


def equity_png(trades, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = sorted(trades, key=lambda x: x["time"])
    fig, ax = plt.subplots(figsize=(10, 5), dpi=110)
    fig.patch.set_facecolor("#0e1117"); ax.set_facecolor("#0e1117")
    for key, col, lab in (("r_split", "#26a69a", "split 50/50+BE"), ("r_tp1", "#ffa726", "всё на TP1"), ("r_tp2", "#42a5f5", "всё на TP2")):
        ax.plot(np.cumsum([t[key] for t in tr]), color=col, label=lab, lw=1.4)
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_title("CRT backtest: кумулятивный результат, R", color="white", loc="left")
    ax.set_xlabel("номер сделки", color="#9aa4b5"); ax.tick_params(colors="#9aa4b5")
    ax.grid(color="#1b2230"); ax.legend(facecolor="#0e1117", labelcolor="white")
    for sp in ax.spines.values():
        sp.set_color("#2a3345")
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def send_telegram(text, png, csv_path):
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("BT_CHAT_ID")
    if not tok or not chat:
        return
    api = f"https://api.telegram.org/bot{tok}"
    try:
        body = "<pre>" + text.replace("&", "&amp;").replace("<", "&lt;")[:3800] + "</pre>"
        requests.post(f"{api}/sendMessage", json={"chat_id": chat, "text": body, "parse_mode": "HTML"}, timeout=30)
        with open(png, "rb") as f:
            requests.post(f"{api}/sendPhoto", data={"chat_id": chat}, files={"photo": f}, timeout=60)
        with open(csv_path, "rb") as f:
            requests.post(f"{api}/sendDocument", data={"chat_id": chat}, files={"document": f}, timeout=60)
    except Exception as e:
        print("telegram send error", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=20)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--tfs", default="4h,1d")
    ap.add_argument("--ltf-mode", default="auto", choices=["fast", "auto", "slow"])
    ap.add_argument("--models", default="mps_a,mps_b,m1")
    ap.add_argument("--side", default="both")
    ap.add_argument("--min-rr", type=float, default=1.0)
    ap.add_argument("--min-range", type=float, default=0.5)
    ap.add_argument("--c1-body", type=float, default=1.0)
    ap.add_argument("--phase", default="both", choices=["c2", "both"])
    ap.add_argument("--sessions", action="store_true")
    ap.add_argument("--fee", type=float, default=0.1, help="комиссия, %% за сторону")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="bt_out")
    a = ap.parse_args()
    tfs = [x.strip() for x in a.tfs.split(",") if x.strip()]
    opts = dict(models=[x.strip() for x in a.models.split(",")], side=a.side, min_rr=a.min_rr, min_range=a.min_range,
                sessions=a.sessions, phase=a.phase, c1_body=a.c1_body, fee=a.fee, tfs=tfs)
    syms = B.load_universe(force=True)[:a.symbols]
    jobs = [(s, i + 1, tf, B.LTF_MAP[a.ltf_mode][tf], a.days, opts) for i, s in enumerate(syms) for tf in tfs]
    print(f"{len(jobs)} задач, {a.workers} процессов", flush=True)
    trades, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (sym, tf, tr, msg) in enumerate(ex.map(run_pair, jobs), 1):
            trades += tr
            print(f"[{k}/{len(jobs)}] {sym} {tf}: {len(tr)} сделок ({msg}) · {time.time()-t0:.0f}с", flush=True)
    os.makedirs(a.out, exist_ok=True)
    txt = report(trades, opts, a.days, len(syms))
    print("\n" + txt)
    with open(f"{a.out}/report.txt", "w", encoding="utf-8") as f:
        f.write(txt)
    csv_path = f"{a.out}/trades.csv"
    if trades:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trades[0].keys()))
            w.writeheader()
            for t in sorted(trades, key=lambda x: x["time"]):
                w.writerow({**t, "time": datetime.fromtimestamp(t["time"], timezone.utc).strftime("%Y-%m-%d %H:%M")})
        equity_png(trades, f"{a.out}/equity.png")
        send_telegram(txt, f"{a.out}/equity.png", csv_path)


if __name__ == "__main__":
    main()
