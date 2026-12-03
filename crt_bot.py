#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRT (Candle Range Theory) Telegram bot для GitHub Actions.

Стратегия (по видео "How to trade CRT like a pro" + Model #1 / Turtle Soup):
  C1  - свеча-диапазон на старшем ТФ (CRT High / CRT Low / 50%)
  C2  - манипуляция: цена снимает ликвидность за High/Low C1 (turtle soup)
  C3  - дистрибуция: движение к 50% диапазона (TP1) и к противоположному краю (TP2)
Входы:
  MPS-A    - вход по закрытию свечи, сломавшей структуру (High-Low-HigherHigh -> close ниже Low)
  MPS-B    - вход на откате в зону 50-66% ноги после MPS (OTE), стоп за sweep
  Model #1 - turtle soup: sweep + возврат в диапазон + свеча закрылась за экстремум предыдущей
"""
import os, io, sys, json, time, html, threading, subprocess, traceback
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ----------------------------------------------------------------------------
# КОНФИГ
# ----------------------------------------------------------------------------
TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
RUN_HOURS = float(os.environ.get("RUN_HOURS", "5.75"))          # длительность одного запуска
ALLOWED_IDS = {int(x) for x in os.environ.get("ALLOWED_IDS", "").replace(" ", "").split(",") if x.strip().lstrip("-").isdigit()}
TZ_OFFSET = int(os.environ.get("TZ_OFFSET", "5"))              # для отображения времени (UTC+5)
STATE_FILE = os.environ.get("STATE_FILE", "state.json")
UNIVERSE_SIZE = 200
SL_BUF = 0.0005          # буфер стопа за sweep (0.05%)
PIV_N = 2                # фрактал для swing-точек
SCAN_MAX_AGE = 6         # максимум свечей давности при поиске
WORKERS = 6

TFSEC = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
LTF_MAP = {
    "fast": {"1w": "1h", "1d": "15m", "4h": "5m", "1h": "1m"},
    "auto": {"1w": "4h", "1d": "1h", "4h": "15m", "1h": "5m"},
    "slow": {"1w": "1d", "1d": "4h", "4h": "1h", "1h": "15m"},
}
MODEL_NAME = {"mps_a": "MPS · вход по закрытию", "mps_b": "MPS · откат в OTE 50–66%", "m1": "Model #1 · Turtle Soup"}

DEFAULTS = dict(tfs=["4h", "1d"], ltf_mode="auto", models=["mps_a", "mps_b", "m1"], side="both",
                top=100, min_rr=1.0, min_range=0.5, max_age=2, sessions=False, phase="both", c1_body=1.0)

SETTINGS_UI = {
    "tfs": dict(title="🕯 CRT-таймфреймы", kind="multi",
                help="Свеча-диапазон C1 (старший ТФ). Можно выбрать несколько.",
                opts=[("1h", "1H"), ("4h", "4H"), ("1d", "1D"), ("1w", "1W")]),
    "ltf_mode": dict(title="⏱ Таймфрейм входа (MPS)", kind="single",
                     help="Быстрый: 1W→1h, 1D→15m, 4H→5m, 1H→1m\nАвто: 1W→4h, 1D→1h, 4H→15m, 1H→5m\nМедленный: 1W→1d, 1D→4h, 4H→1h, 1H→15m",
                     opts=[("fast", "Быстрый"), ("auto", "Авто"), ("slow", "Медленный")]),
    "models": dict(title="🎯 Модели входа", kind="multi",
                   help="MPS-A — вход по закрытию. MPS-B — лимитка на откате 50–66%. Model #1 — turtle soup.",
                   opts=[("mps_a", "MPS · по закрытию"), ("mps_b", "MPS · OTE 50–66%"), ("m1", "Model #1 · TS")]),
    "side": dict(title="↕️ Направление", kind="single", help="Какие сделки присылать.",
                 opts=[("both", "Лонг + Шорт"), ("long", "Только Лонг"), ("short", "Только Шорт")]),
    "top": dict(title="🏆 Монеты (топ по объёму)", kind="single", help="Сколько самых ликвидных USDT-пар сканировать.",
                opts=[(30, "Топ-30"), (50, "Топ-50"), (100, "Топ-100"), (200, "Топ-200")]),
    "min_rr": dict(title="⚖️ Мин. RR до TP1", kind="single", help="Сигналы с меньшим соотношением риск/прибыль до 50% диапазона отбрасываются.",
                   opts=[(0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0")]),
    "min_range": dict(title="📏 Мин. размер диапазона C1", kind="single", help="Слишком узкий диапазон не окупает комиссии и спред.",
                      opts=[(0.3, "0.3%"), (0.5, "0.5%"), (1.0, "1%"), (2.0, "2%")]),
    "max_age": dict(title="⏳ Свежесть сигнала", kind="single", help="Максимальный возраст сигнала в свечах таймфрейма входа.",
                    opts=[(1, "1 свеча"), (2, "2 свечи"), (3, "3 свечи"), (5, "5 свечей")]),
    "sessions": dict(title="🕐 Время (сессии)", kind="single",
                     help="Время важнее цены: можно оставить только сигналы в окне Лондон+Нью-Йорк (07:00–17:00 UTC).",
                     opts=[(False, "Любое время"), (True, "Лондон + NY")]),
    "phase": dict(title="🔄 Фаза свечи", kind="single",
                  help="Только C2 — сигналы в самой свече манипуляции. C2 + C3 — ещё и в следующей свече (дистрибуция).",
                  opts=[("c2", "Только C2"), ("both", "C2 + C3")]),
    "c1_body": dict(title="🕯 Тело свечи C1", kind="single",
                    help="Свечи-диапазоны с маленьким телом (дожи-тип) статистически чуть надёжнее.",
                    opts=[(1.0, "Любое"), (0.6, "Тело ≤ 60%"), (0.4, "Тело ≤ 40%")]),
}
SETTINGS_ORDER = ["tfs", "ltf_mode", "models", "side", "top", "min_rr", "min_range", "max_age", "sessions", "phase", "c1_body"]

START_TS = time.time()
DEADLINE = START_TS + RUN_HOURS * 3600
STOP = threading.Event()
LOCK = threading.RLock()
STATE = {"chats": {}, "sent": {}, "offset": 0, "trades": [], "tid": 0}
DIRTY = {"v": False}
UNIVERSE = {"syms": [], "ts": 0}
LAST_SCAN = {}
esc = html.escape


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------
# СОСТОЯНИЕ (state.json + коммит в репозиторий, чтобы настройки жили между запусками)
# ----------------------------------------------------------------------------
def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
        STATE.update({"chats": d.get("chats", {}), "sent": d.get("sent", {}), "offset": d.get("offset", 0),
                      "trades": d.get("trades", []), "tid": d.get("tid", 0)})
        log("state loaded:", len(STATE["chats"]), "chats,", len(STATE["sent"]), "sent")
    except FileNotFoundError:
        log("no state file, starting fresh")
    except Exception as e:
        log("state load error", e)


def save_state():
    with LOCK:
        now = time.time()
        STATE["sent"] = {k: v for k, v in STATE["sent"].items() if now - v < 4 * 86400}
        STATE["trades"] = [t for t in STATE["trades"] if t["status"] == "open" or now - (t.get("t_close") or now) < 90 * 86400]
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(STATE, f, ensure_ascii=False)
        os.replace(tmp, STATE_FILE)


def mark_dirty():
    DIRTY["v"] = True


def git_push_state():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    try:
        run = lambda *a: subprocess.run(a, capture_output=True, text=True)
        run("git", "config", "user.name", "crt-bot")
        run("git", "config", "user.email", "crt-bot@users.noreply.github.com")
        run("git", "add", STATE_FILE)
        if run("git", "diff", "--cached", "--quiet").returncode == 0:
            return
        run("git", "commit", "-m", "state update [skip ci]")
        for _ in range(4):
            run("git", "pull", "--rebase", "--autostash")
            if run("git", "push").returncode == 0:
                log("state pushed")
                return
            time.sleep(3)
        log("state push failed")
    except Exception as e:
        log("git error", e)


def sync_loop():
    last = time.time()
    while not STOP.wait(15):
        if DIRTY["v"]:
            save_state()
            if time.time() - last > 600:
                git_push_state()
                last = time.time()
            DIRTY["v"] = False


# ----------------------------------------------------------------------------
# BINANCE
# ----------------------------------------------------------------------------
BASES = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com",
         "https://api2.binance.com", "https://api3.binance.com", "https://api4.binance.com"]
_host = {"i": 0, "ban": 0.0}
_sess = requests.Session()
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "AEUR", "EUR", "USDE", "XUSD", "PYUSD", "USD1", "UST", "EURI", "RLUSD", "BFUSD"}


def bget(path, params=None, tries=6):
    last = None
    for _ in range(tries):
        wait = _host["ban"] - time.time()
        if wait > 0:
            time.sleep(min(wait, 30))
        base = BASES[_host["i"] % len(BASES)]
        try:
            r = _sess.get(base + path, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (418, 429):
                _host["ban"] = time.time() + int(r.headers.get("Retry-After", "10"))
                continue
            if r.status_code in (451, 403):
                _host["i"] += 1
                continue
            last = f"{r.status_code} {r.text[:80]}"
        except Exception as e:
            last = str(e)
            _host["i"] += 1
        time.sleep(0.4)
    raise RuntimeError(f"binance {path}: {last}")


class K:
    def __init__(self, t, o, h, l, c, v):
        self.t, self.o, self.h, self.l, self.c, self.v = t, o, h, l, c, v

    def __len__(self):
        return len(self.t)


def klines(sym, tf, limit=500, start=None, closed_only=False, now=None):
    p = {"symbol": sym, "interval": tf, "limit": limit}
    if start:
        p["startTime"] = int(start * 1000)
    raw = bget("/api/v3/klines", p)
    if not raw:
        return None
    a = np.array([[float(x[i]) for i in (0, 1, 2, 3, 4, 5, 6)] for x in raw])
    if closed_only:
        a = a[(a[:, 6] / 1000.0) < (now or time.time())]
        if len(a) == 0:
            return None
    return K((a[:, 0] // 1000).astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5])


def load_universe(force=False):
    if not force and UNIVERSE["syms"] and time.time() - UNIVERSE["ts"] < 1800:
        return UNIVERSE["syms"]
    data = bget("/api/v3/ticker/24hr")
    rows = []
    for d in data:
        s = d.get("symbol", "")
        if not s.endswith("USDT"):
            continue
        base = s[:-4]
        if base in STABLES or not base.isalnum():
            continue
        rows.append((float(d.get("quoteVolume", 0) or 0), s))
    rows.sort(reverse=True)
    UNIVERSE["syms"] = [s for _, s in rows[:UNIVERSE_SIZE]]
    UNIVERSE["ts"] = time.time()
    log("universe:", len(UNIVERSE["syms"]), "pairs")
    return UNIVERSE["syms"]


def expected_open(tf, now):
    sec = TFSEC[tf]
    if tf == "1w":
        base = 4 * 86400            # недельные свечи Binance открываются в понедельник 00:00 UTC
        return int((now - base) // sec * sec + base)
    return int(now // sec * sec)


_htf = {}


def get_htf(sym, tf, now):
    exp = expected_open(tf, now)
    v = _htf.get((sym, tf))
    if v and int(v[1].t[-1]) == exp and now - v[0] < 1800:
        return v[1]
    k = klines(sym, tf, limit=8)
    if k is None:
        return None
    _htf[(sym, tf)] = (now, k)
    return k


# ----------------------------------------------------------------------------
# СТРАТЕГИЯ CRT
# ----------------------------------------------------------------------------
def pivots(h, l, n=PIV_N):
    N = len(h)
    ph = [False] * N
    pl = [False] * N
    for i in range(n, N - n):
        if h[i] > max(h[i - n:i]) and h[i] >= max(h[i + 1:i + n + 1]):
            ph[i] = True
        if l[i] < min(l[i - n:i]) and l[i] <= min(l[i + 1:i + n + 1]):
            pl[i] = True
    return ph, pl


def find_setups(h, l, c, w0, crt_hi, crt_lo, buf):
    """Все расчёты в 'шорт-пространстве' (sweep CRT High). Для лонга массивы зеркалятся."""
    N = len(h)
    res = {"s": None, "m1": None, "A": None, "B": None}
    if N - w0 < 2:
        return res
    idx = np.where(h[w0:] > crt_hi)[0]
    if len(idx) == 0:
        return res
    s = w0 + int(idx[0])                       # первая свеча, снявшая CRT High
    if np.min(l[w0:]) <= crt_lo:               # противоположный край уже достигнут -> TP2 отыгран
        return res
    res["s"] = s
    mid = (crt_hi + crt_lo) / 2.0
    ph, pl = pivots(h, l)

    # --- Model #1 (turtle soup): возврат в диапазон + закрытие ниже low предыдущей свечи
    last_ext = -1
    for t in range(max(s, 1), N):
        e = s + int(np.argmax(h[s:t + 1]))
        ext = h[e]
        if c[t] < crt_hi and c[t] < l[t - 1] and c[t] > mid and e != last_ext:
            last_ext = e
            sl = ext + buf * abs(ext)
            if t + 1 < N and (h[t + 1:].max() > sl or l[t + 1:].min() <= mid):
                continue
            res["m1"] = dict(t=t, e=e, ext=ext, sl=sl, entry=c[t], soup="TBS" if np.any(c[s:t] > crt_hi) else "TWS")

    # --- MPS: High1 -> Low(L) -> Higher High(sweep) -> закрытие ниже L
    chains = {}
    for k in range(s + 1, N):
        e = s + int(np.argmax(h[s:k]))
        ext = h[e]
        p = None
        for q in range(min(e - 1, k - 1 - PIV_N), max(-1, e - 80), -1):
            if pl[q]:
                p = q
                break
        if p is None:
            continue
        L = l[p]
        if not c[k] < L:
            continue
        if k > e + 1 and np.any(c[e + 1:k] < L):
            continue
        q1 = None
        for q in range(p - 1, max(-1, p - 80), -1):
            if ph[q]:
                q1 = q
                break
        if q1 is None or h[q1] >= ext:
            continue
        if (e, p) in chains:
            continue
        chains[(e, p)] = dict(k=k, e=e, p=p, q1=q1, L=L, ext=ext)

    for (e, p), ch in sorted(chains.items(), key=lambda kv: kv[1]["k"]):
        k, ext = ch["k"], ch["ext"]
        sl = ext + buf * abs(ext)
        entry = c[k]
        if not entry > mid:
            continue
        if k + 1 < N and h[k + 1:].max() > sl:
            continue
        if not (k + 1 < N and l[k + 1:].min() <= mid):
            res["A"] = dict(ch, entry=entry, sl=sl)
        for j in range(k + 1, N):
            if h[j] > sl:
                break
            dl = l[e:j].min()
            rng = ext - dl
            z50, z66 = dl + 0.5 * rng, dl + 0.66 * rng
            if h[j] >= z50:
                if mid < z50 < sl and not (j + 1 < N and (h[j + 1:].max() > sl or l[j + 1:].min() <= mid)):
                    res["B"] = dict(ch, j=j, entry=z50, z66=z66, dl=dl, sl=sl)
                break
    return res


def analyze(sym, rank, tf, ltf, hk, lk):
    out = []
    N = len(lk)
    for phase in (0, 1):
        i2 = len(hk) - 1 - phase
        i1 = i2 - 1
        if i1 < 0:
            continue
        c2_open = int(hk.t[i2])
        hi, lo = float(hk.h[i1]), float(hk.l[i1])
        if hi <= lo:
            continue
        o1, cl1 = float(hk.o[i1]), float(hk.c[i1])
        rng_pct = (hi - lo) / ((hi + lo) / 2) * 100
        body = abs(cl1 - o1) / (hi - lo)
        w0 = int(np.searchsorted(lk.t, c2_open))
        if N - w0 < 3:
            continue
        for side in ("short", "long"):
            if phase == 1:
                c2c = float(hk.c[i2])
                if (side == "short" and not c2c < hi) or (side == "long" and not c2c > lo):
                    continue          # C2 должна закрыться обратно внутри диапазона
            if side == "short":
                sg, h, l, c, H, L = 1, lk.h, lk.l, lk.c, hi, lo
            else:
                sg, h, l, c, H, L = -1, -lk.l, -lk.h, -lk.c, -lo, -hi
            r = find_setups(h, l, c, w0, H, L, SL_BUF)
            if r["s"] is None:
                continue
            P = lambda x: sg * float(x)
            mid = (hi + lo) / 2
            tp2 = lo if side == "short" else hi
            level = hi if side == "short" else lo
            cands = []
            if r["m1"]:
                m = r["m1"]
                cands.append(("m1", m, m["t"]))
            if r["A"]:
                cands.append(("mps_a", r["A"], r["A"]["k"]))
            if r["B"]:
                cands.append(("mps_b", r["B"], r["B"]["j"]))
            for model, m, trig in cands:
                age = N - 1 - trig
                if age > SCAN_MAX_AGE:
                    continue
                entry, sl = P(m["entry"]), P(m["sl"])
                risk = abs(sl - entry)
                if risk <= 0:
                    continue
                rr1, rr2 = abs(entry - mid) / risk, abs(entry - tp2) / risk
                ext = P(m["ext"])
                sig = dict(
                    sym=sym, rank=rank, tf=tf, ltf=ltf, phase=phase, side=side, model=model,
                    entry=entry, sl=sl, tp1=mid, tp2=tp2, rr1=rr1, rr2=rr2,
                    risk_pct=risk / entry * 100, tp1_pct=abs(entry - mid) / entry * 100, tp2_pct=abs(entry - tp2) / entry * 100,
                    age=age, trig=trig, trig_t=int(lk.t[trig]),
                    c1_t=int(hk.t[i1]), c2_open=c2_open, c1_hi=hi, c1_lo=lo, c1_o=o1, c1_c=cl1,
                    range_pct=rng_pct, body=body, level=level,
                    s=r["s"], s_t=int(lk.t[r["s"]]), e=m["e"], ext=ext, e_t=int(lk.t[m["e"]]),
                    sweep_pct=abs(ext - level) / level * 100,
                    ldf=lk, price_now=float(lk.c[-1]),
                    session=7 <= datetime.fromtimestamp(int(lk.t[trig]), timezone.utc).hour < 17,
                )
                if model == "m1":
                    sig["soup"] = m["soup"]
                else:
                    sig.update(p=m["p"], q1=m["q1"], Lp=P(m["L"]), L_t=int(lk.t[m["p"]]), q1_t=int(lk.t[m["q1"]]),
                               q1p=(float(lk.h[m["q1"]]) if side == "short" else float(lk.l[m["q1"]])),
                               k=m["k"], k_t=int(lk.t[m["k"]]))
                    if model == "mps_b":
                        sig.update(z50=P(m["entry"]), z66=P(m["z66"]), dl=P(m["dl"]), k=m["k"])
                sig["key"] = f"{sym}|{tf}|{c2_open}|{side}|{model}|{sig['trig_t']}"
                sig["chart_start"] = max(0, min(sig["s"], sig.get("p", sig["s"])) - 25)
                if N - sig["chart_start"] > 220:
                    sig["chart_start"] = N - 220
                out.append(sig)
    # одно и то же событие из разных пар C1/C2 не дублируем (приоритет фазе C2)
    uniq = {}
    for s_ in sorted(out, key=lambda x: x["phase"]):
        uniq.setdefault((s_["sym"], s_["side"], s_["model"], s_["trig_t"]), s_)
    out = list(uniq.values())
    # конфлюэнс: какие модели сработали в одном сетапе
    groups = {}
    for s_ in out:
        groups.setdefault((s_["sym"], s_["tf"], s_["c2_open"], s_["side"]), []).append(s_["model"])
    for s_ in out:
        s_["others"] = sorted(set(groups[(s_["sym"], s_["tf"], s_["c2_open"], s_["side"])]))
    return out


def process(sym, rank, tf, ltf, now):
    hk = get_htf(sym, tf, now)
    if hk is None or len(hk) < 4:
        return []
    if int(hk.t[-1]) != expected_open(tf, now):
        return []
    sec = TFSEC[ltf]
    prev_open = expected_open(tf, now) - TFSEC[tf]
    start = max(prev_open - 30 * sec, now - 498 * sec)
    lk = klines(sym, ltf, limit=500, start=start, closed_only=True, now=now)
    if lk is None or len(lk) < 8:
        return []
    return analyze(sym, rank, tf, ltf, hk, lk)


# ----------------------------------------------------------------------------
# ФОРМАТИРОВАНИЕ
# ----------------------------------------------------------------------------
def fp(x):
    x = float(x)
    if x == 0:
        return "0"
    import math
    d = max(2, min(10, 5 - int(math.floor(math.log10(abs(x))))))
    s = f"{x:.{d}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def ft(ts):
    d = datetime.fromtimestamp(int(ts), timezone.utc)
    loc = d + timedelta(hours=TZ_OFFSET)
    return f"{d:%d.%m %H:%M} UTC · {loc:%H:%M} UTC+{TZ_OFFSET}"


def tfl(tf):
    return tf.upper() if tf.endswith(("h", "d", "w")) else tf


def cfg_of(ch):
    c = dict(DEFAULTS)
    c.update(ch.get("cfg", {}))
    return c


def build_text(s):
    short = s["side"] == "short"
    emoji = "🔴" if short else "🟢"
    d = "SHORT" if short else "LONG"
    hi_n, lo_n = ("CRT High", "CRT Low") if short else ("CRT Low", "CRT High")
    liq = "buy-side ликвидность над CRT High (стопы покупателей и пробойные входы)" if short else "sell-side ликвидность под CRT Low (стопы продавцов и пробойные входы)"
    ltf, tf = tfl(s["ltf"]), tfl(s["tf"])
    sign_tp = "−" if short else "+"
    L = []
    L.append(f"{emoji} <b>{d} · {esc(s['sym'])}</b>")
    L.append(f"🕯 CRT {tf} → вход по {ltf} · <b>{MODEL_NAME[s['model']]}</b>")
    L.append(f"⏰ Свеча сигнала закрылась: {ft(s['trig_t'] + TFSEC[s['ltf']])}")
    L.append("")
    entry_lbl = "Вход (лимитка)" if s["model"] == "mps_b" else "Вход (по закрытию)"
    L.append("<b>📌 Сделка</b>")
    L.append(f"<code>{entry_lbl}: {fp(s['entry'])}</code>")
    if s["model"] == "mps_b":
        L.append(f"<code>Зона OTE 50–66%: {fp(s['z50'])} – {fp(s['z66'])}</code>")
    L.append(f"<code>Стоп:  {fp(s['sl'])}  (риск {s['risk_pct']:.2f}%)</code>")
    L.append(f"<code>TP1:   {fp(s['tp1'])}  (50% диапазона, {sign_tp}{s['tp1_pct']:.2f}%)</code>")
    L.append(f"<code>TP2:   {fp(s['tp2'])}  ({lo_n}, {sign_tp}{s['tp2_pct']:.2f}%)</code>")
    L.append(f"<code>RR: TP1 {s['rr1']:.2f} · TP2 {s['rr2']:.2f}</code>")
    L.append(f"Цена сейчас: <code>{fp(s['price_now'])}</code>")
    L.append("")
    L.append("<b>🧠 Почему заходим</b>")
    body_txt = "дожи-тип ✅" if s["body"] <= 0.4 else ("небольшое тело" if s["body"] <= 0.6 else "тело крупное")
    L.append(f"<b>1️⃣ Диапазон (C1).</b> Свеча {tf} от {ft(s['c1_t'])}: High <code>{fp(s['c1_hi'])}</code> / Low <code>{fp(s['c1_lo'])}</code>, "
             f"размер {s['range_pct']:.2f}%, тело {s['body']*100:.0f}% ({body_txt}). Это CRT-диапазон; 50% = <code>{fp(s['tp1'])}</code>.")
    phase_txt = "ещё формируется (C2)" if s["phase"] == 0 else "уже закрылась обратно внутри диапазона, идёт C3"
    L.append(f"<b>2️⃣ Манипуляция (C2).</b> В {ft(s['s_t'])} цена вышла за {hi_n} и сняла {liq}. "
             f"Экстремум sweep <code>{fp(s['ext'])}</code> ({s['sweep_pct']:.2f}% за уровнем). Свеча {tf} {phase_txt}; противоположный край {lo_n} не тронут — значит, цель всего хода ещё впереди.")
    if s["model"] == "m1":
        soup = "тело закрылось за уровнем (TBS)" if s.get("soup") == "TBS" else "только тень за уровнем (TWS)"
        prev = "ниже минимума" if short else "выше максимума"
        L.append(f"<b>3️⃣ Turtle Soup / Model #1.</b> Sweep: {soup}. Затем свеча {ltf} закрылась обратно внутри диапазона и "
                 f"{prev} предыдущей свечи — это подтверждение ложного пробоя. Входим по закрытию этой свечи.")
        L.append(f"<b>4️⃣ Стоп.</b> {fp(s['sl'])} — за экстремум sweep (там сняты стопы). Если цена вернётся за него, идея манипуляции сломана.")
    else:
        h1, lw, hh = ("High 1", "Low (L)", "Higher High") if short else ("Low 1", "High (H)", "Lower Low")
        brk = "ниже" if short else "выше"
        L.append(f"<b>3️⃣ MPS (смена профиля) на {ltf}.</b> Последовательность: {h1} <code>{fp(s['q1p'])}</code> ({ft(s['q1_t'])}) → "
                 f"{lw} <code>{fp(s['Lp'])}</code> ({ft(s['L_t'])}) → {hh} = sweep <code>{fp(s['ext'])}</code> ({ft(s['e_t'])}). "
                 f"Затем свеча {ltf} закрылась {brk} {lw} в {ft(s['k_t'] + TFSEC[s['ltf']])}: "
                 f"профиль сменился с {'бычьего на медвежий' if short else 'медвежьего на бычий'}.")
        if s["model"] == "mps_a":
            L.append(f"<b>4️⃣ Вход.</b> Вход по закрытию свечи, сломавшей {lw} — самый точный вариант MPS (если не паттерн-трейдить). Стоп {fp(s['sl'])} за экстремумом sweep.")
        else:
            L.append(f"<b>4️⃣ Вход в OTE.</b> После MPS цена сделала глубокий откат в зону 50–66% ноги "
                     f"(<code>{fp(s['z50'])}</code>–<code>{fp(s['z66'])}</code>; нога от sweep <code>{fp(s['ext'])}</code> до <code>{fp(s['dl'])}</code>). "
                     f"Стоп {fp(s['sl'])} за turtle soup: если bias верный, цена туда не вернётся. RR ниже, но точность выше.")
    L.append(f"<b>5️⃣ Цели.</b> TP1 — 50% диапазона (<code>{fp(s['tp1'])}</code>), TP2 — {lo_n} (<code>{fp(s['tp2'])}</code>). "
             f"На TP1 зафиксировать часть позиции и стоп в безубыток, остаток вести к TP2.")
    oth = [MODEL_NAME[m].split(' · ')[0] + (" (" + MODEL_NAME[m].split(' · ')[1] + ")") for m in s.get("others", []) if m != s["model"]]
    if oth:
        L.append(f"✨ <b>Конфлюэнс:</b> в этом же сетапе сработали ещё: {', '.join(oth)}.")
    if s.get("session"):
        L.append("🕐 Сигнал в окне Лондон/Нью-Йорк — время работает на сетап.")
    L.append("")
    L.append(f"❌ <b>Отмена:</b> цена выше {fp(s['sl'])}" if short else f"❌ <b>Отмена:</b> цена ниже {fp(s['sl'])}")
    L.append("<i>Это не финансовая рекомендация. Рискуйте малой долей депозита.</i>")
    return "\n".join(L)[:4090]


# ----------------------------------------------------------------------------
# ГРАФИКИ
# ----------------------------------------------------------------------------
BG, GRID, UPC, DNC = "#0e1117", "#1b2230", "#26a69a", "#ef5350"


def _candles(ax, o, h, l, c, x0=0):
    for i in range(len(o)):
        col = UPC if c[i] >= o[i] else DNC
        ax.vlines(x0 + i, l[i], h[i], color=col, lw=1)
        lo_, hi_ = min(o[i], c[i]), max(o[i], c[i])
        ax.add_patch(Rectangle((x0 + i - 0.32, lo_), 0.64, max(hi_ - lo_, (h[i] - l[i]) * 0.02 + 1e-12), color=col, lw=0))


def _style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.grid(color=GRID, lw=0.6)
    for sp in ax.spines.values():
        sp.set_color("#2a3345")
    ax.tick_params(colors="#9aa4b5", labelsize=8)
    ax.yaxis.tick_right()


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def draw_ltf(s):
    K_ = s["ldf"]
    st = s["chart_start"]
    N = len(K_)
    o, h, l, c = K_.o[st:], K_.h[st:], K_.l[st:], K_.c[st:]
    n = len(o)
    short = s["side"] == "short"
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=110)
    _style(ax, fig)
    _candles(ax, o, h, l, c)
    xr = n + 15
    cs = h.max() - l.min()
    ys = [l.min(), h.max(), s["sl"], s["entry"], s["tp1"]]
    vis = lambda y: (l.min() - 1.6 * cs) <= y <= (h.max() + 1.6 * cs)
    for y in (s["c1_lo"], s["c1_hi"], s["tp2"]):
        if vis(y):
            ys.append(y)
    ymin, ymax = min(ys), max(ys)
    span = ymax - ymin
    ax.set_ylim(ymin - span * (0.06 if short else 0.16), ymax + span * (0.16 if short else 0.06))
    ax.set_xlim(-1, xr)
    for y, name, col, ls in [(s["c1_hi"], "CRT High" + ("" if short else " · TP2"), "#ffa726", "-"),
                             (s["c1_lo"], "CRT Low" + (" · TP2" if short else ""), "#42a5f5", "-"), (s["tp1"], "50% · TP1", "#9e9e9e", "--")]:
        if not vis(y):
            far_up = y > h.max()
            ax.text(xr - 0.3, ymax if far_up else ymin, f"{name} {fp(y)} {'↑' if far_up else '↓'} ", color=col, fontsize=8, ha="right", va="top" if far_up else "bottom")
            continue
        ax.axhline(y, color=col, lw=1.2, ls=ls, alpha=0.9)
        ax.text(xr - 0.3, y, f" {name} {fp(y)}", color=col, fontsize=8, ha="right", va="bottom")
    ax.axhspan(max(s["c1_lo"], ymin - span), min(s["c1_hi"], ymax + span), color="#ffffff", alpha=0.03)
    x_tr = s["trig"] - st
    # зоны риск/прибыль
    risk_lo, risk_hi = (s["entry"], s["sl"]) if short else (s["sl"], s["entry"])
    ax.add_patch(Rectangle((x_tr, risk_lo), xr - x_tr, risk_hi - risk_lo, color="#ef5350", alpha=0.18, lw=0))
    rw_lo, rw_hi = (s["tp1"], s["entry"]) if short else (s["entry"], s["tp1"])
    ax.add_patch(Rectangle((x_tr, rw_lo), xr - x_tr, rw_hi - rw_lo, color="#26a69a", alpha=0.14, lw=0))
    ax.hlines(s["entry"], x_tr, xr, color="#ffffff", lw=1.3)
    ax.hlines(s["sl"], x_tr, xr, color="#ef5350", lw=1.3)
    ax.hlines(s["tp1"], x_tr, xr, color="#66bb6a", lw=1.1)
    ax.text(xr - 0.3, s["entry"], f"Entry {fp(s['entry'])} ", color="white", fontsize=8, ha="right", va="top" if short else "bottom")
    ax.text(xr - 0.3, s["sl"], f"SL {fp(s['sl'])} ", color="#ef5350", fontsize=8, ha="right", va="bottom" if short else "top")
    if not vis(s["tp2"]):
        ax.text(xr - 0.3, ymin if short else ymax, f"TP2 {fp(s['tp2'])} {'↓' if short else '↑'} ", color="#66bb6a", fontsize=8, ha="right", va="bottom" if short else "top")
    if s["model"] == "mps_b":
        ax.add_patch(Rectangle((s["k"] - st, s["z50"]), xr - (s["k"] - st), s["z66"] - s["z50"], color="#ab47bc", alpha=0.28, lw=0))
        ax.text(s["k"] - st + 0.5, (s["z50"] + s["z66"]) / 2, "OTE 50–66%", color="#ce93d8", fontsize=8, va="center")
    off = span * 0.07 * (1 if short else -1)
    # sweep
    ex = s["e"] - st
    ax.annotate("Sweep " + ("CRT High" if short else "CRT Low"), xy=(ex, s["ext"]), xytext=(max(ex - 6, 1), s["ext"] + off * 1.6),
                color="#ffa726", fontsize=8, arrowprops=dict(arrowstyle="->", color="#ffa726"), ha="center")
    if s["model"] != "m1":
        lab_hi, lab_lo, lab_hh = ("H1", "L", "HH") if short else ("L1", "H", "LL")
        ax.hlines(s["Lp"], s["p"] - st, s["k"] - st + 0.4, color="#ffee58", lw=1.1, ls="--")
        ax.text(s["p"] - st, s["Lp"], f" {lab_lo}", color="#ffee58", fontsize=8, va="top" if short else "bottom")
        ax.text(s["q1"] - st, s["q1p"], lab_hi, color="#b0bec5", fontsize=8, ha="center", va="bottom" if short else "top")
        ax.text(ex, s["ext"], lab_hh, color="#ffa726", fontsize=8, ha="center", va="bottom" if short else "top")
        kx = s["k"] - st
        ax.annotate("MPS", xy=(kx, c[kx]), xytext=(kx, c[kx] - off * 2), color="#ffee58", fontsize=9, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#ffee58"), ha="center")
    else:
        ax.annotate("Model #1 / TS", xy=(x_tr, c[x_tr]), xytext=(x_tr, c[x_tr] - off * 2), color="#ffee58", fontsize=9, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#ffee58"), ha="center")
    ticks = np.linspace(0, n - 1, 7).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([datetime.fromtimestamp(int(K_.t[st + i]), timezone.utc).strftime("%d.%m %H:%M") for i in ticks])
    ax.set_title(f"{s['sym']} · CRT {tfl(s['tf'])} · вход {tfl(s['ltf'])} · {s['side'].upper()} · {MODEL_NAME[s['model']]}", color="white", fontsize=11, loc="left")
    return _png(fig)


def draw_htf(s, hk):
    n_all = len(hk)
    idx2 = int(np.where(hk.t == s["c2_open"])[0][0]) if np.any(hk.t == s["c2_open"]) else n_all - 1 - s["phase"]
    i1 = idx2 - 1
    st = max(0, i1 - 8)
    o, h, l, c = hk.o[st:], hk.h[st:], hk.l[st:], hk.c[st:]
    n = len(o)
    short = s["side"] == "short"
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=110)
    _style(ax, fig)
    _candles(ax, o, h, l, c)
    xr = n + 3
    x1, x2 = i1 - st, idx2 - st
    ax.add_patch(Rectangle((x1 - 0.45, s["c1_lo"]), xr - x1 + 0.45, s["c1_hi"] - s["c1_lo"], color="#ffffff", alpha=0.06, lw=0))
    for y, name, col, ls in [(s["c1_hi"], "CRT High", "#ffa726", "-"), (s["c1_lo"], "CRT Low", "#42a5f5", "-"), (s["tp1"], "50%", "#9e9e9e", "--")]:
        ax.hlines(y, x1 - 0.45, xr, color=col, lw=1.3, ls=ls)
        ax.text(xr - 0.1, y, f" {name} {fp(y)}", color=col, fontsize=8, ha="right", va="bottom")
    ys = [l.min(), h.max(), s["c1_lo"], s["c1_hi"]]
    ymin, ymax = min(ys), max(ys)
    pad = (ymax - ymin) * 0.08
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_xlim(-1, xr)
    ax.annotate("C1 · диапазон", xy=(x1, h[x1] if short else l[x1]), xytext=(x1, (h[x1] + pad) if short else (l[x1] - pad)),
                color="white", fontsize=9, ha="center", fontweight="bold")
    ax.annotate("C2 · манипуляция\n(sweep)", xy=(x2, s["ext"]), xytext=(x2, s["ext"] + (pad * 1.6 if short else -pad * 1.6)),
                color="#ffa726", fontsize=9, ha="center", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#ffa726"))
    if x2 + 1 < n:
        ax.text(x2 + 1, (h[x2 + 1] + pad * 0.6) if short else (l[x2 + 1] - pad * 0.6), "C3", color="white", fontsize=9, ha="center")
    xe = min(n - 1, x2 + (1 if x2 + 1 < n else 0))
    ax.annotate("", xy=(xr - 1.2, s["tp2"]), xytext=(xe + 0.2, s["entry"]),
                arrowprops=dict(arrowstyle="->", color="#66bb6a", lw=2, ls="--"))
    ax.text(xr - 1.3, s["tp2"], "цель: " + ("CRT Low" if short else "CRT High"), color="#66bb6a", fontsize=8, ha="right", va="top" if short else "bottom")
    ax.set_xticks(range(n))
    fmt = "%d.%m" if s["tf"] in ("1d", "1w") else "%d.%m %H:%M"
    ax.set_xticklabels([datetime.fromtimestamp(int(hk.t[st + i]), timezone.utc).strftime(fmt) for i in range(n)], rotation=45)
    ax.set_title(f"{s['sym']} · {tfl(s['tf'])}: C1 → C2 sweep → дистрибуция к {'Low' if short else 'High'}", color="white", fontsize=11, loc="left")
    return _png(fig)


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
API = f"https://api.telegram.org/bot{TOKEN}"


def tg(method, **p):
    for _ in range(3):
        try:
            r = requests.post(f"{API}/{method}", json=p, timeout=45)
            j = r.json()
            if j.get("ok"):
                return j["result"]
            if j.get("error_code") == 429:
                time.sleep(j.get("parameters", {}).get("retry_after", 3) + 1)
                continue
            desc = j.get("description", "")
            if "not modified" in desc:
                return None
            if j.get("error_code") in (403,) and "chat_id" in p:
                with LOCK:
                    ch = STATE["chats"].get(str(p["chat_id"]))
                    if ch:
                        ch["enabled"] = False
                        mark_dirty()
            log("tg error", method, desc)
            return None
        except Exception as e:
            log("tg exc", method, e)
            time.sleep(2)
    return None


def send_album(chat_id, pngs, caption=""):
    media, files = [], {}
    for i, b in enumerate(pngs):
        media.append({"type": "photo", "media": f"attach://p{i}", **({"caption": caption} if i == 0 and caption else {})})
        files[f"p{i}"] = (f"p{i}.png", b, "image/png")
    for _ in range(3):
        try:
            r = requests.post(f"{API}/sendMediaGroup", data={"chat_id": chat_id, "media": json.dumps(media)}, files=files, timeout=90)
            j = r.json()
            if j.get("ok"):
                return True
            if j.get("error_code") == 429:
                time.sleep(j.get("parameters", {}).get("retry_after", 3) + 1)
                continue
            log("album error", j.get("description"))
            if j.get("error_code") == 403:
                with LOCK:
                    ch = STATE["chats"].get(str(chat_id))
                    if ch:
                        ch["enabled"] = False
                        mark_dirty()
            return False
        except Exception as e:
            log("album exc", e)
            time.sleep(2)
    return False


def kb(rows):
    return {"inline_keyboard": rows}


def b(text, data=None, url=None):
    return {"text": text, **({"callback_data": data} if data else {}), **({"url": url} if url else {})}


def ensure_chat(chat):
    cid = str(chat["id"])
    with LOCK:
        if cid not in STATE["chats"]:
            STATE["chats"][cid] = {"cfg": {}, "enabled": True, "name": chat.get("title") or chat.get("username") or chat.get("first_name", "")}
            mark_dirty()
        return STATE["chats"][cid]


def val_label(key, v):
    for ov, ol in SETTINGS_UI[key]["opts"]:
        if ov == v:
            return ol
    return str(v)


def short_val(cfg, key):
    v = cfg[key]
    if SETTINGS_UI[key]["kind"] == "multi":
        order = [o[0] for o in SETTINGS_UI[key]["opts"]]
        return ", ".join(val_label(key, x) for x in order if x in v) or "—"
    return val_label(key, v)


def summary(cfg):
    ltfs = LTF_MAP[cfg["ltf_mode"]]
    pairs = ", ".join(f"{tfl(t)}→{tfl(ltfs[t])}" for t in ["1h", "4h", "1d", "1w"] if t in cfg["tfs"]) or "—"
    return (f"CRT → вход: <b>{pairs}</b>\nМодели: <b>{short_val(cfg, 'models')}</b>\nНаправление: <b>{short_val(cfg, 'side')}</b> · Монеты: <b>{short_val(cfg, 'top')}</b>\n"
            f"RR ≥ <b>{short_val(cfg, 'min_rr')}</b> · Диапазон ≥ <b>{short_val(cfg, 'min_range')}</b> · Свежесть: <b>{short_val(cfg, 'max_age')}</b>\n"
            f"Время: <b>{short_val(cfg, 'sessions')}</b> · Фаза: <b>{short_val(cfg, 'phase')}</b> · C1: <b>{short_val(cfg, 'c1_body')}</b>")


def main_screen(ch):
    cfg = cfg_of(ch)
    st = "🟢 включены" if ch.get("enabled") else "⏸ выключены"
    text = f"<b>🕯 CRT Scanner</b>\nСигналы по стратегии Candle Range Theory (Binance, USDT-пары)\n\nУведомления: {st}\n\n{summary(cfg)}"
    rows = [[b("⚙️ Настройки", "m:set"), b("🔍 Сканировать сейчас", "m:scan")],
            [b("⏸ Выключить" if ch.get("enabled") else "▶️ Включить", "m:tog"), b("📊 Статус", "m:stat")],
            [b("📈 Мои сделки", "t:stat:0"), b("🧪 Бэктест", "m:bt")],
            [b("📖 О стратегии", "m:info")]]
    return text, kb(rows)


def settings_screen(ch):
    cfg = cfg_of(ch)
    rows, row = [], []
    for key in SETTINGS_ORDER:
        row.append(b(f"{SETTINGS_UI[key]['title'].split(' ', 1)[0]} {short_val(cfg, key)}"[:30], f"o:{key}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([b("♻️ Сбросить", "m:reset"), b("⬅️ Назад", "m:main")])
    return "<b>⚙️ Настройки</b>\nНажмите на параметр, чтобы изменить.", kb(rows)


def option_screen(ch, key):
    cfg = cfg_of(ch)
    ui = SETTINGS_UI[key]
    rows, row = [], []
    for i, (ov, ol) in enumerate(ui["opts"]):
        on = (ov in cfg[key]) if ui["kind"] == "multi" else (cfg[key] == ov)
        row.append(b(("✅ " if on else "▫️ ") + ol, f"v:{key}:{i}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([b("⬅️ К настройкам", "m:set")])
    return f"<b>{ui['title']}</b>\n{esc(ui['help'])}", kb(rows)


INFO = ("<b>📖 CRT — Candle Range Theory</b>\n\n"
        "<b>C1</b> — свеча-диапазон на старшем ТФ (High/Low/50%).\n"
        "<b>C2</b> — манипуляция: цена снимает ликвидность за High или Low C1.\n"
        "<b>C3</b> — дистрибуция к 50% (TP1) и противоположному краю (TP2).\n\n"
        "<b>Модели входа</b>\n"
        "• <b>MPS-A</b>: после sweep структура High→Low→Higher High, затем закрытие ниже Low — вход по закрытию.\n"
        "• <b>MPS-B</b>: вход лимиткой на откате в зону 50–66% ноги, стоп за sweep.\n"
        "• <b>Model #1</b>: turtle soup — возврат в диапазон и закрытие за экстремум предыдущей свечи.\n\n"
        "Каждый сигнал приходит с двумя графиками (старший ТФ + вход) и подробным разбором. Время важнее цены: включите фильтр сессий, если хотите только Лондон/Нью-Йорк.")


def edit(chat_id, mid, text, markup):
    tg("editMessageText", chat_id=chat_id, message_id=mid, text=text, parse_mode="HTML", reply_markup=markup, disable_web_page_preview=True)


def send_menu(chat_id, ch):
    t, m = main_screen(ch)
    tg("sendMessage", chat_id=chat_id, text=t, parse_mode="HTML", reply_markup=m)


def status_text():
    up = (time.time() - START_TS) / 3600
    left = max(0, (DEADLINE - time.time()) / 3600)
    with LOCK:
        n = sum(1 for c in STATE["chats"].values() if c.get("enabled"))
    scans = ", ".join(f"{k}: {datetime.fromtimestamp(v, timezone.utc):%H:%M:%S}" for k, v in sorted(LAST_SCAN.items())) or "ещё не было"
    return (f"<b>📊 Статус</b>\nЗапуск работает: {up:.1f} ч, до автоперезапуска ≈ {left:.1f} ч\nПар в списке: {len(UNIVERSE['syms'])}\n"
            f"Активных чатов: {n}\nПоследние сканы (UTC): {scans}")


# ----------------------------------------------------------------------------
# ФИЛЬТР, ОТПРАВКА, СКАНЕР
# ----------------------------------------------------------------------------
def passes(cfg, s):
    if s["tf"] not in cfg["tfs"] or s["model"] not in cfg["models"]:
        return False
    if LTF_MAP[cfg["ltf_mode"]].get(s["tf"]) != s["ltf"]:
        return False
    if cfg["side"] != "both" and cfg["side"] != s["side"]:
        return False
    if s["rank"] > cfg["top"]:
        return False
    if s["rr1"] < cfg["min_rr"] or s["range_pct"] < cfg["min_range"]:
        return False
    if s["age"] + 1 > cfg["max_age"]:
        return False
    if cfg["sessions"] and not s["session"]:
        return False
    if cfg["phase"] == "c2" and s["phase"] != 0:
        return False
    if s["body"] > cfg["c1_body"]:
        return False
    return True


_chart_cache = {}


def make_pngs(s):
    if s["key"] in _chart_cache:
        return _chart_cache[s["key"]]
    pngs = []
    try:
        hk = klines(s["sym"], s["tf"], limit=16)
        if hk is not None:
            pngs.append(draw_htf(s, hk))
    except Exception:
        log("htf chart error", traceback.format_exc()[-300:])
    try:
        pngs.append(draw_ltf(s))
    except Exception:
        log("ltf chart error", traceback.format_exc()[-300:])
    if len(_chart_cache) > 40:
        _chart_cache.clear()
    _chart_cache[s["key"]] = pngs
    return pngs


def deliver(chat_id, s):
    pngs = make_pngs(s)
    d = "SHORT" if s["side"] == "short" else "LONG"
    cap = f"{'🔴' if s['side']=='short' else '🟢'} {d} {s['sym']} · CRT {tfl(s['tf'])}"
    try:
        if len(pngs) >= 2:
            send_album(chat_id, pngs, cap)
        elif len(pngs) == 1:
            requests.post(f"{API}/sendPhoto", data={"chat_id": chat_id, "caption": cap}, files={"photo": ("c.png", pngs[0], "image/png")}, timeout=60)
    except Exception as e:
        log("photo send error", str(e)[:120])
    base = s["sym"][:-4]
    tg("sendMessage", chat_id=chat_id, text=build_text(s), parse_mode="HTML", disable_web_page_preview=True,
       reply_markup=kb([[b("📈 Открыть на Binance", url=f"https://www.binance.com/en/trade/{base}_USDT?type=spot"), b("⚙️ Настройки", "m:set")]]))
    time.sleep(0.6)


def dispatch(sigs):
    if not sigs:
        return
    sigs = sorted(sigs, key=lambda x: (x["age"], -x["rr1"]))
    with LOCK:
        chats = [(cid, cfg_of(ch)) for cid, ch in STATE["chats"].items() if ch.get("enabled")]
    for cid, cfg in chats:
        for s in sigs:
            k = f"{cid}|{s['key']}"
            if k in STATE["sent"] or not passes(cfg, s):
                continue
            with LOCK:
                STATE["sent"][k] = time.time()
                mark_dirty()
            try:
                deliver(int(cid), s)
                register_trade(cid, s)
                log("signal sent", s["key"], "->", cid)
            except Exception:
                log("deliver error", traceback.format_exc()[-300:])


def needed_pairs():
    out = {}
    with LOCK:
        for ch in STATE["chats"].values():
            if not ch.get("enabled"):
                continue
            cfg = cfg_of(ch)
            for tf in cfg["tfs"]:
                ltf = LTF_MAP[cfg["ltf_mode"]][tf]
                out[(tf, ltf)] = max(out.get((tf, ltf), 0), cfg["top"])
    return out


def run_units(units, now):
    sigs = []
    def work(u):
        sym, rank, tf, ltf = u
        try:
            return process(sym, rank, tf, ltf, now)
        except Exception as e:
            log("process err", sym, tf, str(e)[:120])
            return []
    with ThreadPoolExecutor(WORKERS) as ex:
        for res in ex.map(work, units):
            sigs.extend(res)
    return sigs


def scanner_loop():
    last_b = {}
    while not STOP.is_set():
        try:
            now = time.time()
            syms = load_universe()
            need = needed_pairs()
            by_ltf = {}
            for (tf, ltf), top in need.items():
                by_ltf.setdefault(ltf, []).append((tf, top))
            for ltf, items in by_ltf.items():
                bnd = int(now // TFSEC[ltf])
                if last_b.get(ltf) == bnd or now - bnd * TFSEC[ltf] < 4:
                    continue
                last_b[ltf] = bnd
                units = [(sym, i + 1, tf, ltf) for tf, top in items for i, sym in enumerate(syms[:top])]
                t0 = time.time()
                sigs = run_units(units, now)
                LAST_SCAN[ltf] = time.time()
                log(f"scan {ltf}: {len(units)} units, {len(sigs)} raw signals, {time.time()-t0:.0f}s")
                dispatch(sigs)
        except Exception:
            log("scanner error", traceback.format_exc()[-400:])
        STOP.wait(5)


def manual_scan(chat_id):
    cid = str(chat_id)
    with LOCK:
        ch = STATE["chats"].get(cid)
    if not ch:
        return
    cfg = cfg_of(ch)
    try:
        syms = load_universe()
        now = time.time()
        units = []
        for tf in cfg["tfs"]:
            ltf = LTF_MAP[cfg["ltf_mode"]][tf]
            units += [(sym, i + 1, tf, ltf) for i, sym in enumerate(syms[:cfg["top"]])]
        sigs = [s for s in run_units(units, now) if passes(cfg, s)]
        sigs.sort(key=lambda x: (x["age"], -x["rr1"]))
        if not sigs:
            tg("sendMessage", chat_id=chat_id, text=f"🔍 Просканировано {len(units)} комбинаций. Подходящих сетапов по вашим настройкам сейчас нет.\n"
               f"Можно ослабить фильтры в ⚙️ Настройках (свежесть, RR, диапазон).")
            return
        tg("sendMessage", chat_id=chat_id, text=f"🔍 Найдено сетапов: {len(sigs)}. Показываю до 5 лучших.")
        for s in sigs[:5]:
            deliver(chat_id, s)
    except Exception:
        log("manual scan error", traceback.format_exc()[-300:])
        tg("sendMessage", chat_id=chat_id, text="⚠️ Ошибка при сканировании, попробуйте ещё раз.")



# ----------------------------------------------------------------------------
# ОТСЛЕЖИВАНИЕ СДЕЛОК И СТАТИСТИКА
# ----------------------------------------------------------------------------
def register_trade(cid, s):
    with LOCK:
        STATE["tid"] = STATE.get("tid", 0) + 1
        t_open = s["trig_t"] + TFSEC[s["ltf"]]
        STATE.setdefault("trades", []).append(dict(
            id=STATE["tid"], chat=str(cid), key=s["key"], sym=s["sym"], side=s["side"], model=s["model"], tf=s["tf"], ltf=s["ltf"],
            entry=s["entry"], sl=s["sl"], tp1=s["tp1"], tp2=s["tp2"], rr1=s["rr1"], rr2=s["rr2"], risk_pct=s["risk_pct"],
            t_open=t_open, horizon=s["c2_open"] + 2 * TFSEC[s["tf"]], status="open", st=0, sl_cur=s["sl"], last_ts=t_open,
            tp1_hit=False, r=None, t_close=None, outcome=None))
        mark_dirty()


def _close(tr, r, outcome, notes):
    tr.update(status="closed", r=round(float(r), 3), outcome=outcome, t_close=int(time.time()))
    d = "SHORT" if tr["side"] == "short" else "LONG"
    ic = {"SL": "🛑 Стоп", "TP2": "🏁 TP2 достигнут", "TP1+BE": "➖ Безубыток после TP1", "TP1+timeout": "⏱ Время вышло (TP1 был)", "timeout": "⏱ Время вышло"}[outcome]
    notes.append((tr["chat"], f"{ic} · <b>{esc(tr['sym'])}</b> {d} ({MODEL_NAME[tr['model']].split(' · ')[0]})\nИтог: <b>{tr['r']:+.2f}R</b> (без комиссий)"))


def track_trade(tr):
    now = time.time()
    age = now - tr["t_open"]
    itv = "1m" if age < 57600 else ("5m" if age < 280000 else "15m")
    sec = TFSEC[itv]
    k = None
    try:
        k = klines(tr["sym"], itv, limit=1000, start=tr["last_ts"], closed_only=True, now=now)
    except Exception as e:
        log("track fetch err", tr["sym"], str(e)[:80])
        return
    sg = 1 if tr["side"] == "short" else -1
    notes = []
    with LOCK:
        if tr["status"] != "open":
            return
        e = sg * tr["entry"]
        t1, t2 = sg * tr["tp1"], sg * tr["tp2"]
        r1, r2 = tr["rr1"], tr["rr2"]
        if k is not None:
            h = k.h if sg == 1 else -k.l
            l = k.l if sg == 1 else -k.h
            for i in range(len(k)):
                if int(k.t[i]) >= tr["horizon"]:
                    break
                tr["last_ts"] = int(k.t[i]) + sec
                s_ = sg * tr["sl_cur"]
                if tr["st"] == 0:
                    if h[i] >= s_:
                        _close(tr, -1.0, "SL", notes)
                        break
                    if l[i] <= t1:
                        tr["st"], tr["tp1_hit"], tr["sl_cur"] = 1, True, tr["entry"]
                        notes.append((tr["chat"], f"🎯 <b>TP1</b> достигнут · {esc(tr['sym'])} {'SHORT' if sg == 1 else 'LONG'}\n"
                                                  f"Зафиксируйте часть позиции и перенесите стоп в безубыток ({fp(tr['entry'])}). Дальше цель TP2 {fp(tr['tp2'])}."))
                        if l[i] <= t2:
                            _close(tr, 0.5 * r1 + 0.5 * r2, "TP2", notes)
                            break
                else:
                    if h[i] >= e:
                        _close(tr, 0.5 * r1, "TP1+BE", notes)
                        break
                    if l[i] <= t2:
                        _close(tr, 0.5 * r1 + 0.5 * r2, "TP2", notes)
                        break
        if tr["status"] == "open" and now >= tr["horizon"] + sec:
            try:
                px = float(bget("/api/v3/ticker/price", {"symbol": tr["sym"]})["price"])
            except Exception:
                px = None
            if px:
                rc = sg * (tr["entry"] - px) / abs(tr["sl"] - tr["entry"])
                _close(tr, (0.5 * r1 + 0.5 * rc) if tr["tp1_hit"] else rc, "TP1+timeout" if tr["tp1_hit"] else "timeout", notes)
        mark_dirty()
    for cid, txt in notes:
        tg("sendMessage", chat_id=int(cid), text=txt, parse_mode="HTML")


def tracker_loop():
    while not STOP.wait(45):
        try:
            with LOCK:
                opens = [t for t in STATE.get("trades", []) if t["status"] == "open"]
            for tr in opens:
                track_trade(tr)
                time.sleep(0.2)
        except Exception:
            log("tracker error", traceback.format_exc()[-300:])


def _pf(rs):
    w = sum(x for x in rs if x > 0)
    lo = -sum(x for x in rs if x < 0)
    return "∞" if lo == 0 and w > 0 else (f"{w / lo:.2f}" if lo > 0 else "—")


def trades_screen(cid, mode="stat", days=0):
    cid = str(cid)
    with LOCK:
        mine = [dict(t) for t in STATE.get("trades", []) if t["chat"] == cid]
    op = [t for t in mine if t["status"] == "open"]
    now = time.time()
    cl = [t for t in mine if t["status"] == "closed" and (days == 0 or t["t_close"] >= now - days * 86400)]
    nav = [[b("📂 Открытые", "t:open"), b("🗂 История", "t:hist")],
           [b("📊 Всё время", "t:stat:0"), b("30 дней", "t:stat:30"), b("7 дней", "t:stat:7")],
           [b("⬅️ Назад", "m:main")]]
    if mode == "open":
        if not op:
            return "📂 <b>Открытых сделок нет.</b>", kb(nav)
        try:
            prices = {d["symbol"]: float(d["price"]) for d in bget("/api/v3/ticker/price")}
        except Exception:
            prices = {}
        L = [f"📂 <b>Открытые сделки: {len(op)}</b>"]
        for t in sorted(op, key=lambda x: x["t_open"])[-12:]:
            sg = 1 if t["side"] == "short" else -1
            px = prices.get(t["sym"])
            fl = f"{sg * (t['entry'] - px) / abs(t['sl'] - t['entry']):+.2f}R" if px else "—"
            L.append(f"{'🔴' if sg == 1 else '🟢'} <b>{esc(t['sym'])}</b> {t['side'].upper()} · {MODEL_NAME[t['model']].split(' · ')[0]} · {tfl(t['tf'])}\n"
                     f"   вход <code>{fp(t['entry'])}</code> · сейчас <code>{fp(px) if px else '—'}</code> · <b>{fl}</b> · TP1 {'✅' if t['tp1_hit'] else '—'} · SL <code>{fp(t['sl_cur'])}</code>")
        return "\n".join(L), kb(nav)
    if mode == "hist":
        allc = sorted([t for t in mine if t["status"] == "closed"], key=lambda x: x["t_close"])[-10:]
        if not allc:
            return "🗂 <b>История пуста.</b> Закрытых сделок пока нет.", kb(nav)
        L = ["🗂 <b>Последние закрытые сделки</b>"]
        for t in reversed(allc):
            ic = "✅" if t["r"] > 0 else ("❌" if t["r"] < 0 else "➖")
            L.append(f"{ic} {esc(t['sym'])} {t['side'].upper()} · {MODEL_NAME[t['model']].split(' · ')[0]} · {t['outcome']} · <b>{t['r']:+.2f}R</b> · "
                     f"{datetime.fromtimestamp(t['t_close'], timezone.utc):%d.%m %H:%M} UTC")
        return "\n".join(L), kb(nav)
    per = "за всё время" if days == 0 else f"за {days} дн."
    if not cl:
        return f"📊 <b>Статистика {per}</b>\nЗакрытых сделок пока нет. Открытых: {len(op)}.", kb(nav)
    rs = [t["r"] for t in cl]
    wins = sum(1 for x in rs if x > 0)
    loss = sum(1 for x in rs if x < 0)
    flat = len(rs) - wins - loss
    tp1 = sum(1 for t in cl if t["tp1_hit"])
    tp2 = sum(1 for t in cl if t["outcome"] == "TP2")
    sls = sum(1 for t in cl if t["outcome"] == "SL")
    eq = np.cumsum([t["r"] for t in sorted(cl, key=lambda x: x["t_close"])])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    L = [f"📊 <b>Статистика {per}</b>",
         f"Закрыто: <b>{len(cl)}</b> · открыто: {len(op)}",
         f"✅ плюс: <b>{wins}</b> · ❌ минус: <b>{loss}</b> · ➖ ноль: {flat}",
         f"Win-rate: <b>{wins / len(cl) * 100:.0f}%</b> · дошли до TP1: {tp1 / len(cl) * 100:.0f}% · до TP2: {tp2 / len(cl) * 100:.0f}% · стопов: {sls}",
         f"Итого: <b>{sum(rs):+.2f}R</b> · средняя: {sum(rs) / len(rs):+.2f}R · PF: {_pf(rs)} · макс. просадка: {dd:.1f}R",
         f"Лучшая: {max(rs):+.2f}R · худшая: {min(rs):+.2f}R", "", "<b>По моделям</b>"]
    for m in ("mps_a", "mps_b", "m1"):
        mr = [t["r"] for t in cl if t["model"] == m]
        if mr:
            L.append(f"• {MODEL_NAME[m].split(' · ')[0]} ({MODEL_NAME[m].split(' · ')[1]}): {len(mr)} сд · win {sum(1 for x in mr if x > 0) / len(mr) * 100:.0f}% · {sum(mr):+.2f}R")
    L += ["", "<i>R — размер риска одной сделки (стоп = −1R). Учёт без комиссий. Результаты — по расчёту бота: TP1 забирает 50%, остаток в безубыток/TP2.</i>"]
    return "\n".join(L), kb(nav)


def start_backtest(chat_id, symbols=20, days=180, cfg=None):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not repo or not tok:
        return False, "Бэктест запускается только когда бот работает на GitHub Actions (нужны GH_TOKEN и репозиторий)."
    cfg = cfg or dict(DEFAULTS)
    inputs = {"symbols": str(symbols), "days": str(days), "tfs": ",".join(cfg["tfs"]), "ltf_mode": cfg["ltf_mode"],
              "models": ",".join(cfg["models"]), "min_rr": str(cfg["min_rr"]), "fee": "0.1", "chat_id": str(chat_id)}
    try:
        r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/backtest.yml/dispatches",
                          headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                          json={"ref": os.environ.get("GITHUB_REF_NAME", "main"), "inputs": inputs}, timeout=20)
        if r.status_code == 204:
            return True, (f"🧪 Бэктест запущен: {symbols} монет, {days} дн., TF {', '.join(tfl(t) for t in cfg['tfs'])}.\n"
                          "Отчёт, график и CSV придут сюда через несколько минут.")
        return False, f"Не удалось запустить бэктест: {r.status_code} {r.text[:120]}"
    except Exception as e:
        return False, f"Ошибка запуска: {str(e)[:100]}"

# ----------------------------------------------------------------------------
# ОБРАБОТКА ОБНОВЛЕНИЙ
# ----------------------------------------------------------------------------
def allowed(uid, cid):
    return not ALLOWED_IDS or uid in ALLOWED_IDS or cid in ALLOWED_IDS


def handle_message(m):
    chat = m["chat"]
    uid = m.get("from", {}).get("id", 0)
    if not allowed(uid, chat["id"]):
        tg("sendMessage", chat_id=chat["id"], text="⛔ Нет доступа.")
        return
    ch = ensure_chat(chat)
    text = (m.get("text") or "").strip().lower()
    if text.startswith(("/start", "/menu", "/settings")):
        if text.startswith("/start"):
            with LOCK:
                ch["enabled"] = True
                mark_dirty()
        if text.startswith("/settings"):
            t, mk = settings_screen(ch)
            tg("sendMessage", chat_id=chat["id"], text=t, parse_mode="HTML", reply_markup=mk)
        else:
            send_menu(chat["id"], ch)
    elif text.startswith("/scan"):
        tg("sendMessage", chat_id=chat["id"], text="🔍 Сканирую, это займёт до минуты…")
        threading.Thread(target=manual_scan, args=(chat["id"],), daemon=True).start()
    elif text.startswith(("/trades", "/stats")):
        t, mk = trades_screen(chat["id"], "stat", 0)
        tg("sendMessage", chat_id=chat["id"], text=t, parse_mode="HTML", reply_markup=mk)
    elif text.startswith("/open"):
        t, mk = trades_screen(chat["id"], "open")
        tg("sendMessage", chat_id=chat["id"], text=t, parse_mode="HTML", reply_markup=mk)
    elif text.startswith("/history"):
        t, mk = trades_screen(chat["id"], "hist")
        tg("sendMessage", chat_id=chat["id"], text=t, parse_mode="HTML", reply_markup=mk)
    elif text.startswith("/backtest"):
        nums = [x for x in text.split()[1:] if x.isdigit()]
        sy = min(max(int(nums[0]), 5), 100) if nums else 20
        dy = min(max(int(nums[1]), 30), 720) if len(nums) > 1 else 180
        ok, msg = start_backtest(chat["id"], sy, dy, cfg_of(ch))
        tg("sendMessage", chat_id=chat["id"], text=msg)
    elif text.startswith("/status"):
        tg("sendMessage", chat_id=chat["id"], text=status_text(), parse_mode="HTML")
    elif text.startswith("/help"):
        tg("sendMessage", chat_id=chat["id"], text=INFO, parse_mode="HTML")
    else:
        send_menu(chat["id"], ch)


def handle_callback(q):
    msg = q.get("message") or {}
    chat = msg.get("chat") or {}
    cid, mid = chat.get("id"), msg.get("message_id")
    uid = q.get("from", {}).get("id", 0)
    if cid is None or not allowed(uid, cid):
        tg("answerCallbackQuery", callback_query_id=q["id"], text="Нет доступа")
        return
    ch = ensure_chat(chat)
    data = q.get("data", "")
    note = None
    parts = data.split(":")
    if data == "m:main":
        t, mk = main_screen(ch)
    elif data == "m:set":
        t, mk = settings_screen(ch)
    elif data == "m:tog":
        with LOCK:
            ch["enabled"] = not ch.get("enabled", True)
            mark_dirty()
        t, mk = main_screen(ch)
    elif data == "m:reset":
        with LOCK:
            ch["cfg"] = {}
            mark_dirty()
        note = "Настройки сброшены"
        t, mk = settings_screen(ch)
    elif data == "m:info":
        t, mk = INFO, kb([[b("⬅️ Назад", "m:main")]])
    elif data == "m:stat":
        t, mk = status_text(), kb([[b("⬅️ Назад", "m:main")]])
    elif data == "m:scan":
        note = "Сканирую…"
        threading.Thread(target=manual_scan, args=(cid,), daemon=True).start()
        t, mk = main_screen(ch)
    elif data == "m:bt":
        ok, msg = start_backtest(cid, 20, 180, cfg_of(ch))
        tg("sendMessage", chat_id=cid, text=msg)
        note = "Запускаю" if ok else "Не получилось"
        t, mk = main_screen(ch)
    elif parts[0] == "t":
        t, mk = trades_screen(cid, parts[1], int(parts[2]) if len(parts) > 2 else 0)
        if parts[1] == "stat":
            parts = ["t"]
    elif parts[0] == "o" and parts[1] in SETTINGS_UI:
        t, mk = option_screen(ch, parts[1])
    elif parts[0] == "v" and parts[1] in SETTINGS_UI:
        key, i = parts[1], int(parts[2])
        ui = SETTINGS_UI[key]
        ov = ui["opts"][i][0]
        with LOCK:
            cfg = cfg_of(ch)
            if ui["kind"] == "multi":
                cur = list(cfg[key])
                if ov in cur:
                    if len(cur) > 1:
                        cur.remove(ov)
                    else:
                        note = "Нужен хотя бы один вариант"
                else:
                    cur.append(ov)
                ch.setdefault("cfg", {})[key] = cur
            else:
                ch.setdefault("cfg", {})[key] = ov
            mark_dirty()
        t, mk = option_screen(ch, key)
    else:
        t, mk = main_screen(ch)
    tg("answerCallbackQuery", callback_query_id=q["id"], **({"text": note} if note else {}))
    edit(cid, mid, t, mk)


def poll_loop():
    tg("deleteWebhook", drop_pending_updates=False)
    while not STOP.is_set() and time.time() < DEADLINE:
        try:
            r = requests.post(f"{API}/getUpdates", json={"offset": STATE["offset"], "timeout": 20, "allowed_updates": ["message", "callback_query"]}, timeout=40)
            j = r.json()
            if not j.get("ok"):
                if j.get("error_code") == 409:
                    log("409 conflict (другой экземпляр), жду")
                    time.sleep(8)
                else:
                    time.sleep(3)
                continue
            for u in j["result"]:
                STATE["offset"] = u["update_id"] + 1
                mark_dirty()
                try:
                    if "message" in u:
                        handle_message(u["message"])
                    elif "callback_query" in u:
                        handle_callback(u["callback_query"])
                except Exception:
                    log("update error", traceback.format_exc()[-400:])
        except Exception as e:
            log("poll error", str(e)[:150])
            time.sleep(3)


def main():
    if not TOKEN:
        print("TELEGRAM_TOKEN не задан")
        sys.exit(1)
    log(f"start, run for {RUN_HOURS} h")
    load_state()
    tg("setMyCommands", commands=[
        {"command": "menu", "description": "Главное меню"}, {"command": "settings", "description": "Настройки"},
        {"command": "scan", "description": "Сканировать сейчас"}, {"command": "trades", "description": "Статистика сделок"},
        {"command": "open", "description": "Открытые сделки"}, {"command": "history", "description": "История сделок"},
        {"command": "backtest", "description": "Бэктест: /backtest 20 180"}, {"command": "status", "description": "Статус бота"}])
    threads = [threading.Thread(target=scanner_loop, daemon=True), threading.Thread(target=sync_loop, daemon=True),
               threading.Thread(target=tracker_loop, daemon=True)]
    for t in threads:
        t.start()
    try:
        poll_loop()
    finally:
        STOP.set()
        for t in threads:
            t.join(timeout=60)
        save_state()
        git_push_state()
        log("finished, next run will be triggered by workflow")


if __name__ == "__main__":
    main()
