#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markov Regime Scanner — Telegram-бот по стратегии «Hedge Fund Method» (Markov regime model).

Как работает стратегия (из видео + классическая теория марковских цепей):
  1. Состояние дня: сумма доходностей за последние 20 свечей >= +5% -> BULL, <= -5% -> BEAR, иначе SIDEWAYS.
  2. Каждая свеча истории получает такую метку.
  3. Считаем переходы «сегодня -> завтра» и получаем матрицу 3x3 (строки = 100%).
  4. Диагональ матрицы = persistence / stickiness (насколько состояние «липкое»).
  5. Матрица в степени n = прогноз на n свечей вперёд; при больших n -> стационарное распределение (сигнала нет).
  6. Сигнал: edge = P(bull завтра) - P(bear завтра). Знак = направление, модуль = размер позиции.
  7. Walk-forward: матрица на каждой свече пересчитывается только на прошлых данных.
  8. HMM (скрытая марковская модель) находит режимы без заданных порогов; когда HMM и пороги
     совпадают — «зелёный свет».
Уровни входа / стопа / целей в видео не описаны — это наше дополнение (ATR-логика, все параметры в config.json).
"""
from __future__ import annotations

import html
import io
import json
import os
import resource
import signal
import subprocess
import sys
import textwrap
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
STATE_PATH = os.path.join(BASE_DIR, "state.json")
OUT_DIR = os.path.join(BASE_DIR, "out")

TF_SEC = {"5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400}
BEAR, SIDE, BULL = 0, 1, 2
NAMES = ["BEAR", "SIDE", "BULL"]
HORIZONS = [1, 2, 3, 5, 7]

SPOT_HOSTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
    "https://api4.binance.com",
]
FUT_HOSTS = ["https://fapi.binance.com"]

STABLES = {
    "USDC", "USDP", "TUSD", "BUSD", "FDUSD", "DAI", "EUR", "GBP", "AEUR", "USDE", "PYUSD", "USD1",
    "XUSD", "BFUSD", "RLUSD", "USDS", "UST", "EURI", "TRY", "BRL", "USDT", "UUSD", "USDD", "FRAX",
}

# ---------------------------------------------------------------------------------------------
# НАСТРОЙКИ: (ключ, значение по умолчанию, описание). Хранятся в config.json, меняются командой /set
# ---------------------------------------------------------------------------------------------
SETTINGS = [
    ("# Рынок и данные", None, None),
    ("timeframe", "1d", "таймфрейм: 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d"),
    ("profile", "swing", "режим торговли: swing, intraday_4h, intraday_1h, scalp_15m, scalp_5m, custom (меняйте командой /profile)"),
    ("market", "spot", "spot или futures"),
    ("quote_asset", "USDT", "котируемая валюта"),
    ("max_symbols", 150, "сколько самых ликвидных монет сканировать"),
    ("min_volume_musdt", 10.0, "мин. оборот за 24ч, млн USDT"),
    ("history_bars", 1000, "сколько свечей истории брать (200-5000)"),
    ("whitelist", [], "только эти монеты (через запятую), пусто = все"),
    ("blacklist", [], "исключить монеты (через запятую)"),
    ("# Модель состояний", None, None),
    ("lookback_bars", 20, "окно состояния (в видео 20 дней)"),
    ("bull_threshold_pct", 5.0, "порог BULL, % за окно"),
    ("bear_threshold_pct", -5.0, "порог BEAR, % за окно"),
    ("threshold_mode", "fixed", "fixed = пороги в %, vol = пороги от волатильности монеты (для интрадея)"),
    ("vol_k", 0.35, "множитель порога в режиме vol (меньше = больше сигналов)"),
    ("return_mode", "sum", "sum = сумма доходностей (как в видео), compound = сложный процент"),
    ("laplace_alpha", 1.0, "сглаживание счётчиков матрицы"),
    ("forecast_horizon", 1, "горизонт прогноза в свечах (матрица^n)"),
    ("# Фильтры сигнала", None, None),
    ("min_edge", 0.5, "мин. |P(bull)-P(bear)| для сигнала (0..1)"),
    ("min_persistence", 0.6, "мин. stickiness текущего состояния (0..1)"),
    ("min_row_samples", 30, "мин. число исторических переходов из текущего состояния"),
    ("require_state_alignment", True, "LONG только в BULL, SHORT только в BEAR"),
    ("allow_long", True, "разрешить LONG"),
    ("allow_short", True, "разрешить SHORT (на споте — только как информация)"),
    ("use_hmm", True, "требовать подтверждение скрытой марковской моделью"),
    ("hmm_iters", 40, "итераций обучения HMM"),
    ("use_walk_forward", True, "проверять сигнал walk-forward бэктестом"),
    ("wf_min_trades", 30, "мин. число walk-forward сделок"),
    ("wf_min_hit_rate", 50.0, "мин. процент верных направлений в walk-forward"),
    ("max_signals_per_scan", 8, "макс. сигналов за один скан (лучшие по edge)"),
    ("cooldown_bars", 5, "не повторять сигнал по монете N свечей"),
    ("# Вход, стоп, цели (наше дополнение)", None, None),
    ("entry_mode", "market", "market = по закрытию свечи, pullback = лимитка на откате"),
    ("pullback_atr", 0.5, "глубина отката в ATR (для pullback)"),
    ("entry_valid_bars", 3, "сколько свечей ждать лимитку"),
    ("atr_period", 14, "период ATR"),
    ("sl_mode", "atr", "atr = стоп от ATR, swing = за экстремум последних свечей"),
    ("sl_atr_mult", 2.0, "стоп в ATR"),
    ("swing_bars", 5, "свечей для swing-стопа"),
    ("tp1_r", 1.5, "TP1 в R (R = расстояние до стопа)"),
    ("tp2_r", 3.0, "TP2 в R"),
    ("tp1_close_pct", 50.0, "сколько % позиции закрыть на TP1"),
    ("move_sl_to_be", True, "после TP1 стоп в безубыток"),
    ("max_hold_bars", 20, "макс. свечей в сделке"),
    ("exit_on_model_flip", True, "выход, если edge сменил знак"),
    ("# Риск", None, None),
    ("account_size", 1000.0, "размер депозита, USDT"),
    ("base_risk_pct", 1.0, "базовый риск на сделку, % депозита"),
    ("edge_for_full_size", 0.8, "edge, при котором риск = 100% базового"),
    ("min_size_mult", 0.25, "минимальный множитель риска"),
    ("# Вид и уведомления", None, None),
    ("chart_bars", 90, "свечей на графике"),
    ("utc_offset_hours", 5, "ваш часовой пояс (UTC+N) для времени в сообщениях"),
    ("notify_startup", True, "сообщение при запуске"),
    ("notify_scan_summary", True, "итог после каждого скана"),
    ("notify_trade_updates", True, "уведомления TP/SL/отмена по сигналам"),
    ("scan_delay_sec", 20, "задержка после закрытия свечи перед сканом"),
    ("workers", 6, "параллельных запросов к Binance"),
    ("# Работа", None, None),
    ("enabled", True, "бот включён"),
    ("auto_restart", True, "автоперезапуск workflow бесконечно"),
    ("max_runtime_min", 340, "сколько минут работает один запуск (лимит GitHub 360)"),
]
DEFAULTS = {k: v for k, v, _ in SETTINGS if v is not None}
DOCS = {k: d for k, v, d in SETTINGS if v is not None}
ENUMS = {
    "timeframe": list(TF_SEC),
    "threshold_mode": ["fixed", "vol"],
    "profile": ["swing", "intraday_4h", "intraday_1h", "scalp_15m", "scalp_5m", "custom"],
    "market": ["spot", "futures"],
    "return_mode": ["sum", "compound"],
    "entry_mode": ["market", "pullback"],
    "sl_mode": ["atr", "swing"],
}
RANGES = {
    "max_symbols": (1, 600), "min_volume_musdt": (0, 1e6), "history_bars": (200, 5000),
    "lookback_bars": (5, 200), "laplace_alpha": (0, 100), "forecast_horizon": (1, 60),
    "min_edge": (0, 1), "min_persistence": (0, 1), "min_row_samples": (0, 10000),
    "hmm_iters": (5, 200), "wf_min_trades": (0, 5000), "wf_min_hit_rate": (0, 100),
    "max_signals_per_scan": (1, 30), "cooldown_bars": (0, 500), "pullback_atr": (0, 10),
    "entry_valid_bars": (1, 50), "atr_period": (2, 100), "sl_atr_mult": (0.2, 20),
    "swing_bars": (2, 50), "tp1_r": (0.1, 50), "tp2_r": (0.1, 100), "tp1_close_pct": (0, 100),
    "max_hold_bars": (1, 500), "account_size": (1, 1e9), "base_risk_pct": (0.01, 100),
    "edge_for_full_size": (0.05, 1), "min_size_mult": (0, 1), "chart_bars": (30, 300),
    "utc_offset_hours": (-12, 14), "scan_delay_sec": (0, 600), "workers": (1, 16),
    "max_runtime_min": (10, 350), "vol_k": (0.05, 3),
}


PROFILES = {
    "swing": dict(timeframe="1d", lookback_bars=20, threshold_mode="fixed", bull_threshold_pct=5.0, bear_threshold_pct=-5.0,
                  max_hold_bars=20, cooldown_bars=5, sl_atr_mult=2.0, tp1_r=1.5, tp2_r=3.0, chart_bars=90, min_volume_musdt=10.0, max_signals_per_scan=8),
    "intraday_4h": dict(timeframe="4h", lookback_bars=20, threshold_mode="vol", max_hold_bars=12, cooldown_bars=3,
                        sl_atr_mult=2.0, tp1_r=1.5, tp2_r=3.0, chart_bars=100, min_volume_musdt=10.0, max_signals_per_scan=8),
    "intraday_1h": dict(timeframe="1h", lookback_bars=24, threshold_mode="vol", max_hold_bars=12, cooldown_bars=4,
                        sl_atr_mult=1.8, tp1_r=1.5, tp2_r=3.0, chart_bars=120, min_volume_musdt=20.0, max_signals_per_scan=6),
    "scalp_15m": dict(timeframe="15m", lookback_bars=32, threshold_mode="vol", max_hold_bars=16, cooldown_bars=8,
                      sl_atr_mult=1.5, tp1_r=1.0, tp2_r=2.0, chart_bars=120, min_volume_musdt=30.0, max_signals_per_scan=5),
    "scalp_5m": dict(timeframe="5m", lookback_bars=36, threshold_mode="vol", max_hold_bars=24, cooldown_bars=12,
                     sl_atr_mult=1.5, tp1_r=1.0, tp2_r=2.0, chart_bars=150, min_volume_musdt=50.0, max_signals_per_scan=4),
}


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------
# Конфиг и состояние
# ---------------------------------------------------------------------------------------------
def coerce(key, raw):
    """Преобразовать строку из Telegram в значение нужного типа. Возвращает (ok, value|error)."""
    default = DEFAULTS[key]
    s = str(raw).strip()
    try:
        if isinstance(default, bool):
            if s.lower() in ("1", "true", "yes", "on", "да", "вкл"):
                return True, True
            if s.lower() in ("0", "false", "no", "off", "нет", "выкл"):
                return True, False
            return False, "нужно true/false"
        if isinstance(default, list):
            if s.lower() in ("", "-", "none", "нет", "пусто"):
                return True, []
            return True, [x.strip().upper() for x in s.replace(";", ",").split(",") if x.strip()]
        if isinstance(default, int):
            v = int(float(s))
        elif isinstance(default, float):
            v = float(s)
        else:
            v = s.lower() if key in ENUMS else s
        if key in ENUMS and v not in ENUMS[key]:
            return False, "допустимо: " + ", ".join(ENUMS[key])
        if key in RANGES and not (RANGES[key][0] <= v <= RANGES[key][1]):
            return False, f"допустимо от {RANGES[key][0]} до {RANGES[key][1]}"
        return True, v
    except ValueError:
        return False, "не удалось разобрать число"


def load_config():
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if k in DEFAULTS:
                ok, val = coerce(k, v if not isinstance(v, list) else ",".join(map(str, v)))
                if ok:
                    cfg[k] = val
                else:
                    log(f"config: значение {k}={v!r} отклонено ({val}), взято по умолчанию")
    except FileNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001
        log("config: ошибка чтения, используются значения по умолчанию:", e)
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({k: cfg[k] for k in DEFAULTS}, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_state():
    st = {"run_count": 0, "last_scan_bar": 0, "offset": 0, "cooldown": {}, "trades": {}, "closed": []}
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            st.update(json.load(f))
    except FileNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001
        log("state: ошибка чтения, начинаем с нуля:", e)
    return st


def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE_PATH)


def git_commit_push(message):
    """Сохраняет state.json и config.json в репозиторий (только внутри GitHub Actions)."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    def run(*cmd):
        return subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True, timeout=120)
    try:
        run("git", "config", "user.name", "markov-bot")
        run("git", "config", "user.email", "markov-bot@users.noreply.github.com")
        run("git", "add", "state.json", "config.json")
        if run("git", "diff", "--cached", "--quiet").returncode == 0:
            return
        run("git", "commit", "-m", message)
        for _ in range(3):
            run("git", "pull", "--rebase", "--autostash")
            r = run("git", "push")
            if r.returncode == 0:
                return
            time.sleep(3)
        log("git push не удался:", r.stderr[-300:])
    except Exception as e:  # noqa: BLE001
        log("git: ошибка:", e)


# ---------------------------------------------------------------------------------------------
# Binance (публичные данные, зеркала по очереди — как в прошлых ботах)
# ---------------------------------------------------------------------------------------------
class Binance:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "markov-regime-bot/1.0"
        self.idx = {"spot": 0, "fut": 0}

    def get(self, path, params=None, futures=False):
        hosts = FUT_HOSTS if futures else SPOT_HOSTS
        key = "fut" if futures else "spot"
        last = None
        for attempt in range(len(hosts) * 2):
            host = hosts[(self.idx[key] + attempt) % len(hosts)]
            try:
                r = self.s.get(host + path, params=params or {}, timeout=20)
                if r.status_code in (451, 403, 404):
                    last = f"{host}: HTTP {r.status_code}"
                    continue
                if r.status_code in (418, 429):
                    wait = int(r.headers.get("Retry-After", "5") or 5)
                    last = f"{host}: лимит запросов, пауза {wait}с"
                    time.sleep(min(wait, 30))
                    continue
                r.raise_for_status()
                self.idx[key] = (self.idx[key] + attempt) % len(hosts)
                return r.json()
            except requests.RequestException as e:
                last = f"{host}: {e}"
                time.sleep(1)
        raise RuntimeError(f"Binance недоступен: {last}")

    def klines(self, symbol, interval, bars, futures=False):
        path = "/fapi/v1/klines" if futures else "/api/v3/klines"
        out, end, remaining = [], None, bars
        while remaining > 0:
            lim = min(1000, remaining)
            params = {"symbol": symbol, "interval": interval, "limit": lim}
            if end:
                params["endTime"] = end
            chunk = self.get(path, params, futures)
            if not chunk:
                break
            out = chunk + out
            remaining -= len(chunk)
            if len(chunk) < lim:
                break
            end = chunk[0][0] - 1
        return out


def klines_to_df(rows):
    a = np.array([[float(x) for x in r[:6]] for r in rows], dtype=float)
    df = pd.DataFrame(a, columns=["open_time", "open", "high", "low", "close", "volume"])
    df["open_time"] = df["open_time"].astype("int64")
    return df


# ---------------------------------------------------------------------------------------------
# Математика стратегии
# ---------------------------------------------------------------------------------------------
def analyze(df, cfg):
    """Состояния, матрица переходов, прогнозы. Только по закрытым свечам."""
    close = df["close"].values
    n = len(close)
    L = int(cfg["lookback_bars"])
    s = pd.Series(close)
    if cfg["return_mode"] == "sum":
        roll = (s.pct_change().rolling(L).sum() * 100).values
    else:
        roll = ((s / s.shift(L) - 1) * 100).values
    valid = ~np.isnan(roll)
    if valid.sum() < 150:
        return None
    if cfg["threshold_mode"] == "vol":
        sigma = float(s.pct_change().std())
        thr = float(cfg["vol_k"]) * sigma * np.sqrt(L) * 100
        bt, br = thr, -thr
    else:
        bt, br = float(cfg["bull_threshold_pct"]), float(cfg["bear_threshold_pct"])
    states = np.full(n, -1, dtype=int)
    states[valid] = np.where(roll[valid] >= bt, BULL, np.where(roll[valid] <= br, BEAR, SIDE))
    i0 = int(np.argmax(valid))
    seq = states[i0:]
    C = np.zeros((3, 3))
    np.add.at(C, (seq[:-1], seq[1:]), 1)
    a = cfg["laplace_alpha"]
    P = (C + a) / (C.sum(axis=1, keepdims=True) + 3 * a)
    st = int(seq[-1])
    h = int(cfg["forecast_horizon"])
    Ph = np.linalg.matrix_power(P, h)
    return {
        "states": states, "roll": roll, "C": C, "P": P, "st": st, "Ph": Ph,
        "row": Ph[st], "edge": float(Ph[st, BULL] - Ph[st, BEAR]),
        "persistence": float(P[st, st]), "samples": int(C[st].sum()),
        "horizons": {k: np.linalg.matrix_power(P, k)[st] for k in HORIZONS},
        "stationary": np.linalg.matrix_power(P, 512)[0],
        "ret_now": float(roll[-1]), "bull_thr": bt, "bear_thr": br,
    }


def decide_direction(P, C, st, cfg):
    """+1 LONG, -1 SHORT, 0 нет сигнала. Один и тот же код для live и walk-forward."""
    h = int(cfg["forecast_horizon"])
    Ph = P if h == 1 else np.linalg.matrix_power(P, h)
    edge = float(Ph[st, BULL] - Ph[st, BEAR])
    if abs(edge) < cfg["min_edge"]:
        return 0, edge
    d = 1 if edge > 0 else -1
    if (d == 1 and not cfg["allow_long"]) or (d == -1 and not cfg["allow_short"]):
        return 0, edge
    if cfg["require_state_alignment"] and ((d == 1 and st != BULL) or (d == -1 and st != BEAR)):
        return 0, edge
    if P[st, st] < cfg["min_persistence"] or C[st].sum() < cfg["min_row_samples"]:
        return 0, edge
    return d, edge


def walk_forward(states, close, cfg, min_train=100):
    """Матрица на каждой свече считается только по прошлому. Сделка = удержание 1 свечу."""
    valid = np.where(states >= 0)[0]
    if len(valid) < min_train + 30:
        return None
    i0 = int(valid[0])
    C = np.zeros((3, 3))
    a = cfg["laplace_alpha"]
    res = []
    for t in range(i0, len(close) - 1):
        if t > i0:
            C[states[t - 1], states[t]] += 1
        if t - i0 < min_train:
            continue
        P = (C + a) / (C.sum(axis=1, keepdims=True) + 3 * a)
        d, _ = decide_direction(P, C, int(states[t]), cfg)
        if d:
            res.append(d * (close[t + 1] / close[t] - 1))
    if not res:
        return {"n": 0, "hit": 0.0, "avg": 0.0, "pf": 0.0, "total": 0.0}
    r = np.array(res)
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": len(r), "hit": float((r > 0).mean() * 100), "avg": float(r.mean() * 100),
            "pf": float(wins / losses) if losses > 0 else 99.0, "total": float(r.sum() * 100)}


# ---- HMM (Gaussian, диагональная ковариация, обучение Баума-Велша; без внешних библиотек) ----
def _emission_log(X, mu, var):
    out = np.empty((X.shape[0], mu.shape[0]))
    for k in range(mu.shape[0]):
        out[:, k] = -0.5 * np.sum(np.log(2 * np.pi * var[k]) + (X - mu[k]) ** 2 / var[k], axis=1)
    return out


def _forward(B, pi, A):
    T, K = B.shape
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def _backward(B, A, c):
    T, K = B.shape
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    return beta


def fit_hmm(X, K=3, iters=40):
    T, _ = X.shape
    groups = np.array_split(np.argsort(X[:, 0]), K)
    mu = np.array([X[g].mean(axis=0) for g in groups])
    var = np.array([X[g].var(axis=0) + 1e-3 for g in groups])
    A = np.full((K, K), 0.1 / (K - 1))
    np.fill_diagonal(A, 0.9)
    pi = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(iters):
        logB = _emission_log(X, mu, var)
        m = logB.max(axis=1, keepdims=True)
        B = np.exp(logB - m) + 1e-300
        alpha, c = _forward(B, pi, A)
        beta = _backward(B, A, c)
        ll = float(np.log(c).sum() + m.sum())
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = A * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
        pi = gamma[0] + 1e-6
        pi /= pi.sum()
        A = xi + 1e-6
        A /= A.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0) + 1e-9
        mu = (gamma.T @ X) / w[:, None]
        var = np.array([(gamma[:, k, None] * (X - mu[k]) ** 2).sum(axis=0) / w[k] for k in range(K)]) + 1e-3
        if ll - prev < 1e-3:
            break
        prev = ll
    logB = _emission_log(X, mu, var)
    m = logB.max(axis=1, keepdims=True)
    alpha, _ = _forward(np.exp(logB - m) + 1e-300, pi, A)
    return {"mu": mu, "var": var, "A": A, "alpha_last": alpha[-1]}


def hmm_regime(df, cfg):
    """Режим по HMM для последней свечи (фильтрованная вероятность — без заглядывания вперёд)."""
    sub = df.tail(int(cfg["history_bars"]))
    cl, hi, lo = sub["close"].values, sub["high"].values, sub["low"].values
    r = np.log(cl[1:] / cl[:-1])
    rng = np.log(np.maximum(hi[1:], 1e-12) / np.maximum(lo[1:], 1e-12))
    X = np.column_stack([r, rng])
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-12
    res = fit_hmm((X - mean) / std, 3, int(cfg["hmm_iters"]))
    order = np.argsort(res["mu"][:, 0])  # по средней доходности: худший -> BEAR, лучший -> BULL
    mapping = {int(order[0]): BEAR, int(order[1]): SIDE, int(order[2]): BULL}
    post, nxt, mean_ret = np.zeros(3), np.zeros(3), np.zeros(3)
    after = res["alpha_last"] @ res["A"]
    for k in range(3):
        post[mapping[k]] = res["alpha_last"][k]
        nxt[mapping[k]] = after[k]
        mean_ret[mapping[k]] = (res["mu"][k, 0] * std[0] + mean[0]) * 100
    return {"state": int(np.argmax(post)), "post": post, "next": nxt, "mean_ret": mean_ret}


# ---------------------------------------------------------------------------------------------
# План сделки (вход / стоп / цели / размер)
# ---------------------------------------------------------------------------------------------
def atr_last(df, period):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])


def build_plan(df, d, edge, cfg):
    close = float(df["close"].iloc[-1])
    atr = atr_last(df, int(cfg["atr_period"]))
    if not atr > 0:
        return None
    entry = close if cfg["entry_mode"] == "market" else close - d * cfg["pullback_atr"] * atr
    sl, sl_kind = None, f"{cfg['sl_atr_mult']:g}×ATR({int(cfg['atr_period'])})"
    if cfg["sl_mode"] == "swing":
        w = df.tail(int(cfg["swing_bars"]))
        cand = float(w["low"].min() - 0.1 * atr) if d == 1 else float(w["high"].max() + 0.1 * atr)
        risk = abs(entry - cand)
        if 0.5 * atr <= risk <= 4 * atr and ((d == 1 and cand < entry) or (d == -1 and cand > entry)):
            sl, sl_kind = cand, f"за экстремумом последних {int(cfg['swing_bars'])} свечей"
    if sl is None:
        sl = entry - d * cfg["sl_atr_mult"] * atr
    risk = abs(entry - sl)
    tp1, tp2 = entry + d * cfg["tp1_r"] * risk, entry + d * cfg["tp2_r"] * risk
    if min(sl, tp1, tp2, entry) <= 0 or risk <= 0:
        return None
    mult = float(np.clip(abs(edge) / cfg["edge_for_full_size"], cfg["min_size_mult"], 1.0))
    risk_pct = cfg["base_risk_pct"] * mult
    risk_usd = cfg["account_size"] * risk_pct / 100
    qty = risk_usd / risk
    return {"close": close, "atr": atr, "entry": entry, "sl": sl, "sl_kind": sl_kind, "tp1": tp1, "tp2": tp2,
            "risk": risk, "size_mult": mult, "risk_pct": risk_pct, "risk_usd": risk_usd, "qty": qty,
            "notional": qty * entry, "leverage": qty * entry / cfg["account_size"]}


# ---------------------------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------------------------
def fp(x):
    ax = abs(x)
    d = 2 if ax >= 1000 else 3 if ax >= 100 else 4 if ax >= 1 else 5 if ax >= 0.01 else 7 if ax >= 0.0001 else 9
    s = f"{x:.{d}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def pct_from(a, b):
    return (a / b - 1) * 100


def tz_str(ts, cfg):
    u = datetime.fromtimestamp(ts, tz=timezone.utc)
    off = cfg["utc_offset_hours"]
    loc = u + timedelta(hours=off)
    return f"{u:%d.%m %H:%M} UTC ({loc:%H:%M} UTC{off:+d})"


def base_of(sym, cfg):
    q = cfg["quote_asset"]
    return sym[:-len(q)] if sym.endswith(q) else sym


# ---------------------------------------------------------------------------------------------
# Графики (matplotlib, тёмная тема)
# ---------------------------------------------------------------------------------------------
BG, FG, GRID = "#0d1117", "#e6edf3", "#30363d"
UPC, DNC, BLUE, GOLD = "#26a69a", "#ef5350", "#58a6ff", "#f2cc60"
REG = {BULL: "#2ea043", SIDE: "#8b949e", BEAR: "#da3633"}


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(color=GRID, alpha=0.4, lw=0.5)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def render_chart(sym, df, an, plan, d, hm, cfg):
    n = min(int(cfg["chart_bars"]), len(df))
    v = df.tail(n).reset_index(drop=True)
    off = len(df) - n
    st, roll = an["states"][off:], an["roll"][off:]
    ext = max(14, n // 5)
    x = np.arange(n)
    o, h, l, c = (v[k].values for k in ("open", "high", "low", "close"))

    fig = plt.figure(figsize=(12, 8), dpi=100, facecolor=BG)
    gs = GridSpec(2, 1, height_ratios=[3.6, 1], hspace=0.07, left=0.065, right=0.975, top=0.885, bottom=0.075)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    _style(ax)
    _style(ax2)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and st[j + 1] == st[i]:
            j += 1
        if st[i] >= 0:
            for a_ in (ax, ax2):
                a_.axvspan(i - 0.5, j + 0.5, color=REG[st[i]], alpha=0.11, lw=0)
        i = j + 1

    col = np.where(c >= o, UPC, DNC)
    tiny = (h.max() - l.min()) * 0.0006
    ax.vlines(x, l, h, colors=col, lw=1)
    ax.bar(x, np.abs(c - o) + tiny, bottom=np.minimum(o, c), width=0.66, color=col)

    x0, x1 = n - 0.5, n + ext - 1
    entry, sl, tp1, tp2 = plan["entry"], plan["sl"], plan["tp1"], plan["tp2"]
    ax.fill_between([x0, x1], entry, tp2, color="#2ea043", alpha=0.12, lw=0)
    ax.fill_between([x0, x1], sl, entry, color="#da3633", alpha=0.16, lw=0)
    lines = [(entry, FG, "ВХОД", None), (sl, DNC, "STOP", sl), (tp1, "#7ee787", "TP1", tp1), (tp2, "#2ea043", "TP2", tp2)]
    for y, colr, lab, _ in lines:
        ax.axhline(y, color=colr, lw=0.8, ls=":", alpha=0.45)
        ax.hlines(y, x0, x1, colors=colr, lw=2.0, ls="-" if lab != "ВХОД" else "--")
        extra = "" if lab == "ВХОД" else f"  ({pct_from(y, entry):+.1f}%)"
        ax.text(x1 - 0.2, y, f"{lab} {fp(y)}{extra}", color=colr, ha="right", va="bottom", fontsize=10.5,
                fontweight="bold", bbox=dict(facecolor=BG, alpha=0.75, edgecolor="none", pad=1.5))
    if cfg["entry_mode"] == "pullback":
        ax.axhline(plan["close"], color=BLUE, lw=1, ls="-.", alpha=0.7)
        ax.text(0.2, plan["close"], f"close {fp(plan['close'])}", color=BLUE, fontsize=9, va="bottom")
    ax.annotate("сигнал", xy=(n - 1, h[-1] if d == 1 else l[-1]), xytext=(n - 1, (h[-1] + (h.max() - l.min()) * 0.06) if d == 1 else (l[-1] - (h.max() - l.min()) * 0.06)),
                color=GOLD, ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color=GOLD))
    ys = [l.min(), h.max(), entry, sl, tp1, tp2]
    pad = (max(ys) - min(ys)) * 0.05
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_xlim(-1, n + ext)
    ax.legend(handles=[Patch(color=REG[BULL], alpha=.5, label="BULL"), Patch(color=REG[SIDE], alpha=.5, label="SIDEWAYS"),
                       Patch(color=REG[BEAR], alpha=.5, label="BEAR")], loc="upper left", fontsize=9,
              facecolor=BG, edgecolor=GRID, labelcolor=FG, ncol=3)
    plt.setp(ax.get_xticklabels(), visible=False)

    ax2.plot(x, roll, color=BLUE, lw=1.6)
    ax2.axhline(an["bull_thr"], color=REG[BULL], ls="--", lw=1)
    ax2.axhline(an["bear_thr"], color=REG[BEAR], ls="--", lw=1)
    ax2.axhline(0, color=GRID, lw=1)
    ax2.fill_between(x, roll, an["bull_thr"], where=roll >= an["bull_thr"], color=REG[BULL], alpha=0.35)
    ax2.fill_between(x, roll, an["bear_thr"], where=roll <= an["bear_thr"], color=REG[BEAR], alpha=0.35)
    ax2.set_xlim(-1, n + ext)
    ax2.text(0.01, 0.9, f"Сумма доходностей за {int(cfg['lookback_bars'])} св.: {roll[-1]:+.1f}%  (BULL ≥ {an['bull_thr']:+.0f}%, BEAR ≤ {an['bear_thr']:+.0f}%)",
             transform=ax2.transAxes, color=FG, fontsize=9.5, va="top")
    step = max(1, n // 9)
    ticks = list(range(0, n, step))
    fmt = "%d.%m" if cfg["timeframe"] == "1d" else "%d.%m %H:%M"
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([datetime.fromtimestamp(v["open_time"].iloc[k] / 1000, tz=timezone.utc).strftime(fmt) for k in ticks])
    ax2.set_ylabel("%", color=FG)

    dcol = "#3fb950" if d == 1 else "#f85149"
    fig.suptitle(f"{sym}  ·  {cfg['timeframe'].upper()}  ·  {'LONG' if d == 1 else 'SHORT'}", color=dcol,
                 fontsize=22, fontweight="bold", y=0.975)
    hm_txt = f"HMM: {NAMES[hm['state']]}" if hm else "HMM: выкл"
    fig.text(0.5, 0.915, f"Режим: {NAMES[an['st']]}   ·   {hm_txt}   ·   edge {an['edge']:+.2f}   ·   свеча закрыта {datetime.fromtimestamp(df['open_time'].iloc[-1] / 1000 + TF_SEC[cfg['timeframe']], tz=timezone.utc):%d.%m.%Y %H:%M} UTC",
             ha="center", color=FG, fontsize=11)
    return _png(fig)


def render_model(sym, an, hm, wf, d, cfg):
    fig = plt.figure(figsize=(11, 8.4), dpi=100, facecolor=BG)
    gs = GridSpec(3, 2, height_ratios=[1, 1, 0.62], width_ratios=[1.05, 1], left=0.09, right=0.97, top=0.79,
                  bottom=0.03, hspace=0.55, wspace=0.28)
    order = [BULL, SIDE, BEAR]
    P, C, st = an["P"], an["C"], an["st"]

    ax1 = fig.add_subplot(gs[0:2, 0])
    cmap = LinearSegmentedColormap.from_list("g", ["#161b22", "#1f6f3a", "#3fb950"])
    M = P[np.ix_(order, order)]
    ax1.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, a_ in enumerate(order):
        for j, b_ in enumerate(order):
            ax1.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", color="white", fontsize=17,
                     fontweight="bold" if i == j else "normal")
        ax1.text(2.62, i, f"n={int(C[a_].sum())}", va="center", color="#8b949e", fontsize=9)
    ri = order.index(st)
    ax1.add_patch(Rectangle((-0.5, ri - 0.5), 3, 1, fill=False, ec=GOLD, lw=3))
    for k in range(3):
        ax1.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="white", lw=1, ls="--", alpha=0.6))
    ax1.set_xticks(range(3))
    ax1.set_xticklabels([NAMES[o] for o in order], color=FG, fontsize=11)
    ax1.set_yticks(range(3))
    ax1.set_yticklabels([NAMES[o] for o in order], color=FG, fontsize=11)
    ax1.xaxis.tick_top()
    ax1.set_xlabel("ЗАВТРА →", color=FG, fontsize=10)
    ax1.xaxis.set_label_position("bottom")
    ax1.set_ylabel("СЕГОДНЯ", color=FG, fontsize=10)
    ax1.set_title("Матрица переходов (строка = 100%)\nжёлтая рамка — сегодняшнее состояние, пунктир — stickiness",
                  color=FG, fontsize=10.5, pad=30)
    for sp in ax1.spines.values():
        sp.set_color(GRID)

    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2)
    bottoms = np.zeros(len(HORIZONS))
    for k, (name, idx) in enumerate([("bull", BULL), ("side", SIDE), ("bear", BEAR)]):
        vals = np.array([an["horizons"][hh][idx] for hh in HORIZONS])
        ax2.bar(range(len(HORIZONS)), vals, bottom=bottoms, color=REG[idx], alpha=0.85, label=name, width=0.7)
        for i, vv in enumerate(vals):
            if vv >= 0.09:
                ax2.text(i, bottoms[i] + vv / 2, f"{vv:.0%}", ha="center", va="center", color="white", fontsize=9)
        bottoms += vals
    for i, hh in enumerate(HORIZONS):
        e = an["horizons"][hh][BULL] - an["horizons"][hh][BEAR]
        ax2.text(i, 1.03, f"{e:+.2f}", ha="center", color=GOLD, fontsize=9, fontweight="bold")
    ax2.set_xticks(range(len(HORIZONS)))
    ax2.set_xticklabels([f"+{hh}" for hh in HORIZONS])
    ax2.set_ylim(0, 1.14)
    ax2.set_yticks([])
    ax2.set_title("Прогноз на n свечей вперёд (матрица^n)\nжёлтое = edge", color=FG, fontsize=10.5)
    ax2.legend(fontsize=8, ncol=3, facecolor=BG, edgecolor=GRID, labelcolor=FG, loc="lower center", bbox_to_anchor=(0.5, -0.32))

    ax3 = fig.add_subplot(gs[1, 1])
    _style(ax3)
    xs = np.arange(3)
    stick = [P[o, o] for o in order]
    stat = [an["stationary"][o] for o in order]
    ax3.bar(xs - 0.18, stick, 0.36, color=BLUE, label="stickiness (диагональ)")
    ax3.bar(xs + 0.18, stat, 0.36, color="#6e7681", label="долгосрочный микс (n→∞)")
    for i in range(3):
        ax3.text(xs[i] - 0.18, stick[i] + 0.02, f"{stick[i]:.0%}", ha="center", color=FG, fontsize=9)
        ax3.text(xs[i] + 0.18, stat[i] + 0.02, f"{stat[i]:.0%}", ha="center", color=FG, fontsize=9)
    ax3.set_xticks(xs)
    ax3.set_xticklabels([NAMES[o] for o in order])
    ax3.set_ylim(0, 1.45)
    ax3.set_yticks([])
    ax3.set_title("Липкость состояний и стационарное распределение", color=FG, fontsize=10.5)
    ax3.legend(fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=FG, loc="upper center", ncol=2)

    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis("off")
    lines = []
    if wf and wf["n"]:
        lines.append(f"Walk-forward (матрица каждую свечу только по прошлому): {wf['n']} сделок · верное направление {wf['hit']:.0f}% · "
                     f"среднее {wf['avg']:+.2f}% за свечу · profit factor {wf['pf']:.2f}")
    else:
        lines.append("Walk-forward: нет данных / выключен")
    if hm:
        mr = hm["mean_ret"]
        lines.append(f"HMM (без заданных порогов): сейчас режим {NAMES[hm['state']]} ({hm['post'][hm['state']]:.0%}) · средняя доходность режимов за свечу: "
                     f"bear {mr[BEAR]:+.2f}% · side {mr[SIDE]:+.2f}% · bull {mr[BULL]:+.2f}% · P(след. свеча bull/bear) = {hm['next'][BULL]:.0%}/{hm['next'][BEAR]:.0%}")
    else:
        lines.append("HMM: выключен")
    lines.append(f"Правило «зелёного света»: режим по порогам ({NAMES[st]}) и режим HMM совпадают с направлением сделки ({'LONG→BULL' if d == 1 else 'SHORT→BEAR'}).")
    y = 0.95
    for t in lines:
        for k, part in enumerate(textwrap.wrap(t, 118)):
            ax4.text(0.0, y, part, color=FG, fontsize=10, va="top", transform=ax4.transAxes)
            y -= 0.2
        y -= 0.05
    dcol = "#3fb950" if d == 1 else "#f85149"
    fig.suptitle(f"{sym} — разбор модели · edge {an['edge']:+.2f}", color=dcol, fontsize=18, fontweight="bold", y=0.975)
    return _png(fig)


def plan_sections(sym, d, an, plan, hm, wf, cfg):
    st, row, P = an["st"], an["row"], an["P"]
    L, h = int(cfg["lookback_bars"]), int(cfg["forecast_horizon"])
    horizon = "следующей свечи" if h == 1 else f"через {h} св."
    S = []
    S.append(("1. Что сейчас происходит",
              f"За последние {L} свечей сумма доходностей {an['ret_now']:+.1f}% — это состояние {NAMES[st]} "
              f"(BULL ≥ {an['bull_thr']:+.0f}%, BEAR ≤ {an['bear_thr']:+.0f}%). "
              f"По истории монеты ({an['samples']} переходов из этого состояния) вероятность {horizon}: "
              f"bull {row[BULL]:.0%} · side {row[SIDE]:.0%} · bear {row[BEAR]:.0%}."))
    S.append(("2. Сигнал модели",
              f"edge = P(bull) − P(bear) = {row[BULL]:.0%} − {row[BEAR]:.0%} = {an['edge']:+.2f}. "
              f"Знак задаёт направление ({'плюс → LONG' if d == 1 else 'минус → SHORT'}), модуль — уверенность: чем он больше, тем крупнее позиция. "
              f"Stickiness состояния (шанс остаться в нём) = {an['persistence']:.0%}."))
    if hm:
        S.append(("3. Подтверждение скрытой марковской моделью (HMM)",
                  f"HMM сама, без порогов ±{an['bull_thr']:g}%, определила режим {NAMES[hm['state']]} "
                  f"(вероятность {hm['post'][hm['state']]:.0%}). Два независимых метода совпали — зелёный свет."))
    if wf and wf["n"]:
        S.append(("4. Проверка на истории (walk-forward)",
                  f"Если бы матрица каждую свечу пересчитывалась только по прошлым данным: {wf['n']} сделок, направление угадано в "
                  f"{wf['hit']:.0f}% случаев, в среднем {wf['avg']:+.2f}% за свечу, profit factor {wf['pf']:.2f}. Это история, не гарантия."))
    if cfg["entry_mode"] == "market":
        ent = (f"Вход по рынку после закрытия свечи — около {fp(plan['entry'])}. "
               f"Свеча уже закрыта, ждать подтверждения не нужно.")
    else:
        ent = (f"Лимитный ордер на {fp(plan['entry'])} (откат {cfg['pullback_atr']:g}×ATR от цены закрытия {fp(plan['close'])}). "
               f"Если за {int(cfg['entry_valid_bars'])} св. цена не дошла — сигнал отменяется.")
    S.append(("5. Где входить", ent))
    S.append(("6. Стоп-лосс", f"{fp(plan['sl'])} ({pct_from(plan['sl'], plan['entry']):+.1f}%) — {plan['sl_kind']}. "
              f"Если цена ушла за стоп, сценарий не сработал — выходим без раздумий."))
    be = " и переносим стоп в безубыток" if cfg["move_sl_to_be"] else ""
    S.append(("7. Цели", f"TP1 {fp(plan['tp1'])} ({pct_from(plan['tp1'], plan['entry']):+.1f}%, {cfg['tp1_r']:g}R): фиксируем {cfg['tp1_close_pct']:g}% позиции{be}. "
              f"TP2 {fp(plan['tp2'])} ({pct_from(plan['tp2'], plan['entry']):+.1f}%, {cfg['tp2_r']:g}R): закрываем остаток."))
    S.append(("8. Размер позиции",
              f"Сила сигнала edge {abs(an['edge']):.2f} → {plan['size_mult']:.0%} базового риска. Риск {plan['risk_pct']:.2f}% депозита "
              f"({plan['risk_usd']:.2f} USDT при депозите {cfg['account_size']:g}) → объём ≈ {plan['qty']:.6g} {base_of(sym, cfg)} "
              f"(≈ {plan['notional']:.0f} USDT, плечо ≈ {plan['leverage']:.1f}×)."))
    S.append(("9. Когда выйти раньше",
              f"Бот сам напишет, если сработает SL/TP, если edge сменит знак (модель развернулась) или пройдёт {int(cfg['max_hold_bars'])} св. без результата."
              + (" Шорт на споте недоступен — нужны фьючерсы или маржа." if d == -1 and cfg["market"] == "spot" else "")))
    return S


def render_plan(sym, d, an, plan, hm, wf, cfg):
    secs = plan_sections(sym, d, an, plan, hm, wf, cfg)
    wrapped = [(hd, textwrap.wrap(tx, 92)) for hd, tx in secs]
    nlines = sum(len(w) for _, w in wrapped)
    H = 2.3 + 1.6 + nlines * 0.235 + len(wrapped) * 0.36
    fig = plt.figure(figsize=(10, H), dpi=100, facecolor=BG)
    dcol = "#3fb950" if d == 1 else "#f85149"
    ypos = lambda inch: 1 - inch / H  # noqa: E731
    fig.text(0.04, ypos(0.55), f"ПЛАН СДЕЛКИ — {'LONG' if d == 1 else 'SHORT'} {sym}", color=dcol, fontsize=20, fontweight="bold", va="center")
    fig.text(0.04, ypos(0.95), f"таймфрейм {cfg['timeframe'].upper()} · edge {an['edge']:+.2f} · режим {NAMES[an['st']]}", color=FG, fontsize=11, va="center")
    rows = [("ВХОД", plan["entry"], FG, ""), ("STOP", plan["sl"], DNC, f"{pct_from(plan['sl'], plan['entry']):+.2f}%  (−1R)"),
            ("TP1", plan["tp1"], "#7ee787", f"{pct_from(plan['tp1'], plan['entry']):+.2f}%  (+{cfg['tp1_r']:g}R)"),
            ("TP2", plan["tp2"], "#2ea043", f"{pct_from(plan['tp2'], plan['entry']):+.2f}%  (+{cfg['tp2_r']:g}R)")]
    y = 1.35
    fig.patches.append(Rectangle((0.03, ypos(y + 1.28)), 0.94, 1.25 / H, transform=fig.transFigure, fc="#161b22", ec=GRID))
    for lab, val, colr, extra in rows:
        fig.text(0.06, ypos(y + 0.22), lab, color=colr, fontsize=14, fontweight="bold", family="DejaVu Sans Mono", va="center")
        fig.text(0.22, ypos(y + 0.22), fp(val), color=colr, fontsize=14, family="DejaVu Sans Mono", va="center")
        fig.text(0.50, ypos(y + 0.22), extra, color=FG, fontsize=12, family="DejaVu Sans Mono", va="center")
        y += 0.3
    y += 0.55
    for hd, ls in wrapped:
        fig.text(0.04, ypos(y), hd, color=GOLD, fontsize=12.5, fontweight="bold", va="center")
        y += 0.3
        for ln in ls:
            fig.text(0.04, ypos(y), ln, color=FG, fontsize=11.2, va="center")
            y += 0.235
        y += 0.06
    fig.text(0.04, ypos(H - 0.3), "Статистическая модель, не гарантия прибыли. Рискуйте только тем, что готовы потерять.", color="#8b949e", fontsize=9.5, va="center")
    return _png(fig)


def build_caption(sym, d, an, plan, hm, wf, cfg, bar_close_ts):
    e = html.escape
    icon = "🟢" if d == 1 else "🔴"
    row = an["row"]
    t = [f"{icon} <b>{'LONG' if d == 1 else 'SHORT'} #{e(sym)}</b> · {cfg['timeframe'].upper()}",
         f"Режим: <b>{NAMES[an['st']]}</b> ({an['ret_now']:+.1f}% за {int(cfg['lookback_bars'])} св.)" + (f" · HMM: <b>{NAMES[hm['state']]}</b> ✅" if hm else ""),
         f"Edge: <b>{an['edge']:+.2f}</b> (bull {row[BULL]:.0%} − bear {row[BEAR]:.0%}) · stickiness {an['persistence']:.0%}",
         "",
         f"📍 Вход: <code>{fp(plan['entry'])}</code> ({'по рынку' if cfg['entry_mode'] == 'market' else 'лимит на откате'})",
         f"🛑 Стоп: <code>{fp(plan['sl'])}</code> ({pct_from(plan['sl'], plan['entry']):+.1f}%)",
         f"🎯 TP1: <code>{fp(plan['tp1'])}</code> ({pct_from(plan['tp1'], plan['entry']):+.1f}%) · TP2: <code>{fp(plan['tp2'])}</code> ({pct_from(plan['tp2'], plan['entry']):+.1f}%)",
         f"⚖️ Риск {plan['risk_pct']:.2f}% депозита · объём ≈ {plan['qty']:.6g} {e(base_of(sym, cfg))}"]
    if wf and wf["n"]:
        t.append(f"📊 Walk-forward: {wf['hit']:.0f}% верно · PF {wf['pf']:.2f} · n={wf['n']}")
    if d == -1 and cfg["market"] == "spot":
        t.append("ℹ️ SHORT — только фьючерсы/маржа")
    t.append(f"🕒 Свеча закрыта {tz_str(bar_close_ts, cfg)}")
    t.append("<i>Подробности — на картинках ниже ⬇️</i>")
    s = "\n".join(t)
    return s if len(s) <= 1020 else s[:1017] + "..."


# ---------------------------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------------------------
class Telegram:
    def __init__(self, token, chat_id, admin_id=None, dry=False):
        self.api = f"https://api.telegram.org/bot{token}"
        self.chat_id = str(chat_id)
        self.allowed = {str(chat_id)} | ({str(admin_id)} if admin_id else set())
        self.dry = dry
        self.counter = 0

    def _req(self, method, data=None, files=None, timeout=40, retries=3):
        for attempt in range(retries):
            try:
                r = requests.post(f"{self.api}/{method}", data=data, files=files, timeout=timeout)
                j = r.json()
                if j.get("ok"):
                    return j["result"]
                if r.status_code == 429:
                    time.sleep(j.get("parameters", {}).get("retry_after", 5) + 1)
                    continue
                log(f"Telegram {method}: {j.get('description')}")
                return None
            except Exception as e:  # noqa: BLE001
                log(f"Telegram {method} ошибка: {e}")
                time.sleep(2 * (attempt + 1))
        return None

    def text(self, text, chat_id=None):
        chat_id = chat_id or self.chat_id
        if self.dry:
            log("[DRY] сообщение:\n" + text)
            return
        for i in range(0, len(text), 3900):
            self._req("sendMessage", {"chat_id": chat_id, "text": text[i:i + 3900], "parse_mode": "HTML",
                                      "disable_web_page_preview": "true"})
            time.sleep(0.4)

    def album(self, images, caption, chat_id=None):
        chat_id = chat_id or self.chat_id
        if self.dry:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.counter += 1
            for name, b in images:
                with open(os.path.join(OUT_DIR, f"{self.counter:02d}_{name}"), "wb") as f:
                    f.write(b)
            log("[DRY] альбом сохранён в out/\n" + caption)
            return True
        media, files = [], {}
        for i, (name, b) in enumerate(images):
            key = f"p{i}"
            item = {"type": "photo", "media": f"attach://{key}"}
            if i == 0:
                item.update({"caption": caption, "parse_mode": "HTML"})
            media.append(item)
            files[key] = (name, b, "image/png")
        res = self._req("sendMediaGroup", {"chat_id": chat_id, "media": json.dumps(media)}, files, timeout=120)
        if res:
            return True
        ok = False  # запасной путь: фото по одному
        for i, (name, b) in enumerate(images):
            d = {"chat_id": chat_id}
            if i == 0:
                d.update({"caption": caption, "parse_mode": "HTML"})
            ok = bool(self._req("sendPhoto", d, {"photo": (name, b, "image/png")}, timeout=120)) or ok
        return ok

    def updates(self, offset, timeout):
        if self.dry:
            time.sleep(min(timeout, 2))
            return []
        try:
            r = requests.post(f"{self.api}/getUpdates", data={"offset": offset, "timeout": timeout,
                              "allowed_updates": json.dumps(["message"])}, timeout=timeout + 15)
            j = r.json()
            if j.get("ok"):
                return j["result"]
            log("getUpdates:", j.get("description"))
        except Exception as e:  # noqa: BLE001
            log("getUpdates ошибка:", e)
        time.sleep(3)
        return []

    def drop_webhook(self):
        if not self.dry:
            self._req("deleteWebhook", {"drop_pending_updates": "false"}, retries=1)


# ---------------------------------------------------------------------------------------------
# Основной бот
# ---------------------------------------------------------------------------------------------
class Bot:
    def __init__(self, cfg, state, tg, bn):
        self.cfg, self.state, self.tg, self.bn = cfg, state, tg, bn
        self.t_start = time.time()
        self.stop = False
        self.force_scan = False
        self.table = []        # для /top
        self.last_scan_ts = 0
        self.last_info = ""

    # ---------- данные ----------
    def universe(self):
        c = self.cfg
        fut = c["market"] == "futures"
        data = self.bn.get("/fapi/v1/ticker/24hr" if fut else "/api/v3/ticker/24hr", {}, fut)
        q = c["quote_asset"]
        rows = []
        for t in data:
            s = t["symbol"]
            if not s.endswith(q) or "_" in s:
                continue
            base = s[:-len(q)]
            if not base or base in STABLES:
                continue
            qv = float(t.get("quoteVolume") or 0)
            if qv >= c["min_volume_musdt"] * 1e6:
                rows.append((s, qv))
        rows.sort(key=lambda r: -r[1])
        syms = [s for s, _ in rows]
        if c["whitelist"]:
            syms = [w if w.endswith(q) else w + q for w in c["whitelist"]]
        syms = [s for s in syms if s not in set(c["blacklist"]) and s not in {b + q for b in c["blacklist"]}]
        return syms[: int(c["max_symbols"])]

    def fetch_all(self, symbols, exp_open_ms):
        c = self.cfg
        fut = c["market"] == "futures"

        def one(sym):
            try:
                rows = self.bn.klines(sym, c["timeframe"], int(c["history_bars"]), fut)
                if not rows:
                    return sym, None
                df = klines_to_df(rows)
                df = df[df["open_time"] <= exp_open_ms].reset_index(drop=True)  # только закрытые свечи
                if df.empty or df["open_time"].iloc[-1] != exp_open_ms:
                    return sym, None
                return sym, df
            except Exception as e:  # noqa: BLE001
                log(f"{sym}: {e}")
                return sym, None

        with ThreadPoolExecutor(max_workers=int(c["workers"])) as ex:
            return dict(ex.map(one, symbols))

    # ---------- сопровождение сделок ----------
    def update_trades(self, data, analyses, exp_open_ms):
        c, S = self.cfg, TF_SEC[self.cfg["timeframe"]]
        msgs = []
        for sym in list(self.state["trades"]):
            tr = self.state["trades"][sym]
            df, an = data.get(sym), analyses.get(sym)
            if df is None:
                continue
            d = tr["dir"]
            risk = tr["risk"]
            rr = lambda p: d * (p - tr["entry"]) / risk  # noqa: E731
            closed = None

            def finish(rest_r, reason, text, tr=tr):
                part = c["tp1_close_pct"] / 100
                total = part * c["tp1_r"] + (1 - part) * rest_r if tr["tp1_done"] else rest_r
                return {"symbol": sym, "dir": d, "r": round(total, 3), "reason": reason, "text": text,
                        "entry": tr["entry"], "bars": tr["bars"], "closed_bar": int(exp_open_ms)}

            for _, bar in df[df["open_time"] > tr["last_bar"]].iterrows():
                hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
                tr["last_bar"] = int(bar["open_time"])
                if tr["status"] == "pending":
                    tr["waited"] += 1
                    filled = lo <= tr["entry"] if d == 1 else hi >= tr["entry"]
                    if filled:
                        tr["status"] = "open"
                        tr["bars"] = 0
                        msgs.append(f"✅ <b>#{sym}</b> лимитный вход исполнен по <code>{fp(tr['entry'])}</code>")
                        if (lo <= tr["sl"] if d == 1 else hi >= tr["sl"]):
                            closed = finish(-1.0, "SL", f"🛑 <b>#{sym}</b> вход исполнен и сразу выбит стопом (−1R)")
                            break
                    elif tr["waited"] >= c["entry_valid_bars"]:
                        closed = {"symbol": sym, "dir": d, "r": 0.0, "reason": "CANCEL", "entry": tr["entry"], "bars": 0,
                                  "closed_bar": int(exp_open_ms), "text": f"❌ <b>#{sym}</b> лимитка не исполнена за {int(c['entry_valid_bars'])} св. — сигнал отменён"}
                        break
                    continue
                tr["bars"] += 1
                sl_hit = lo <= tr["sl"] if d == 1 else hi >= tr["sl"]
                tp1_hit = hi >= tr["tp1"] if d == 1 else lo <= tr["tp1"]
                tp2_hit = hi >= tr["tp2"] if d == 1 else lo <= tr["tp2"]
                if sl_hit:  # консервативно: если в одной свече и стоп, и цель — считаем стоп
                    rest = rr(tr["sl"])
                    if tr["tp1_done"] and c["move_sl_to_be"]:
                        closed = finish(rest, "BE", f"⚪ <b>#{sym}</b> возврат в безубыток после TP1: итог <b>{finish(rest, 'BE', '')['r']:+.2f}R</b>")
                    else:
                        closed = finish(rest, "SL", f"🛑 <b>#{sym}</b> стоп сработал: итог <b>{finish(rest, 'SL', '')['r']:+.2f}R</b>")
                    break
                if tp2_hit:
                    tr["tp1_done"] = True if tp1_hit or tr["tp1_done"] else tr["tp1_done"]
                    closed = finish(c["tp2_r"], "TP2", f"🏆 <b>#{sym}</b> TP2 достигнут: итог <b>{finish(c['tp2_r'], 'TP2', '')['r']:+.2f}R</b>")
                    break
                if tp1_hit and not tr["tp1_done"]:
                    tr["tp1_done"] = True
                    note = f" Закройте {c['tp1_close_pct']:g}% позиции"
                    if c["move_sl_to_be"]:
                        tr["sl"] = tr["entry"]
                        note += ", стоп → безубыток"
                    msgs.append(f"🎯 <b>#{sym}</b> TP1 достигнут (+{c['tp1_r']:g}R).{note}")
            if closed is None and tr["status"] == "open" and an is not None:
                last_close = float(df["close"].iloc[-1])
                if c["exit_on_model_flip"] and d * an["edge"] < 0:
                    closed = finish(rr(last_close), "FLIP", f"🔄 <b>#{sym}</b> модель развернулась (edge {an['edge']:+.2f}). Закройте остаток по рынку ≈ <code>{fp(last_close)}</code> ({finish(rr(last_close), 'FLIP', '')['r']:+.2f}R)")
                elif tr["bars"] >= c["max_hold_bars"]:
                    closed = finish(rr(last_close), "TIME", f"⏱ <b>#{sym}</b> прошло {int(c['max_hold_bars'])} св. Закройте по рынку ≈ <code>{fp(last_close)}</code> ({finish(rr(last_close), 'TIME', '')['r']:+.2f}R)")
            if closed:
                msgs.append(closed.pop("text"))
                if closed["reason"] != "CANCEL":
                    self.state["closed"].append(closed)
                    self.state["closed"] = self.state["closed"][-500:]
                self.state["cooldown"][sym] = {"dir": d, "bar": int(exp_open_ms)}
                del self.state["trades"][sym]
        if msgs and c["notify_trade_updates"]:
            self.tg.text("\n".join(msgs))
        return len(msgs)

    # ---------- один скан ----------
    def run_scan(self):
        c, S = self.cfg, TF_SEC[self.cfg["timeframe"]]
        t0 = time.time()
        exp_open_ms = (int(t0) // S) * S * 1000 - S * 1000
        syms = self.universe()
        extra = [s for s in self.state["trades"] if s not in syms]
        data = self.fetch_all(syms + extra, exp_open_ms)
        analyses, breadth = {}, [0, 0, 0]
        for sym, df in data.items():
            if df is None:
                continue
            a = analyze(df, c)
            if a:
                analyses[sym] = a
                if sym in syms:
                    breadth[a["st"]] += 1
        if not analyses:
            raise RuntimeError("нет данных ни по одной монете")
        self.table = sorted(({"sym": s, "st": a["st"], "edge": a["edge"], "pers": a["persistence"], "ret": a["ret_now"]}
                             for s, a in analyses.items() if s in syms), key=lambda r: -abs(r["edge"]))
        n_upd = self.update_trades(data, analyses, exp_open_ms)

        # кандидаты по модели
        cands = []
        for sym in syms:
            a = analyses.get(sym)
            if not a or sym in self.state["trades"]:
                continue
            d, edge = decide_direction(a["P"], a["C"], a["st"], c)
            if not d:
                continue
            cd = self.state["cooldown"].get(sym)
            if cd and cd["dir"] == d and (exp_open_ms - cd["bar"]) / 1000 < c["cooldown_bars"] * S:
                continue
            cands.append((sym, d, edge))
        cands.sort(key=lambda x: (-abs(x[2]), -analyses[x[0]]["persistence"]))
        rej = {"wf": 0, "hmm": 0, "plan": 0}
        sent = []
        for sym, d, edge in cands:
            if len(sent) >= c["max_signals_per_scan"]:
                break
            df, a = data[sym], analyses[sym]
            try:
                wf = walk_forward(a["states"], df["close"].values, c) if c["use_walk_forward"] else None
                if c["use_walk_forward"] and (not wf or wf["n"] < c["wf_min_trades"] or wf["hit"] < c["wf_min_hit_rate"]):
                    rej["wf"] += 1
                    continue
                hm = None
                if c["use_hmm"]:
                    hm = hmm_regime(df, c)
                    if hm["state"] != (BULL if d == 1 else BEAR):
                        rej["hmm"] += 1
                        continue
                plan = build_plan(df, d, edge, c)
                if not plan:
                    rej["plan"] += 1
                    continue
                an = dict(a)
                an["edge"] = edge
                images = [(f"{sym}_chart.png", render_chart(sym, df, an, plan, d, hm, c)),
                          (f"{sym}_model.png", render_model(sym, an, hm, wf, d, c)),
                          (f"{sym}_plan.png", render_plan(sym, d, an, plan, hm, wf, c))]
                bar_close_ts = int(df["open_time"].iloc[-1]) / 1000 + S
                if self.tg.album(images, build_caption(sym, d, an, plan, hm, wf, c, bar_close_ts)):
                    self.state["trades"][sym] = {
                        "symbol": sym, "dir": d, "status": "open" if c["entry_mode"] == "market" else "pending",
                        "entry": plan["entry"], "sl": plan["sl"], "tp1": plan["tp1"], "tp2": plan["tp2"],
                        "risk": plan["risk"], "tp1_done": False, "bars": 0, "waited": 0,
                        "last_bar": int(exp_open_ms), "edge": edge}
                    self.state["cooldown"][sym] = {"dir": d, "bar": int(exp_open_ms)}
                    sent.append(sym)
                time.sleep(1.5)
            except Exception as e:  # noqa: BLE001
                log(f"{sym}: ошибка при создании сигнала: {e}\n{traceback.format_exc()[-600:]}")
        self.state["last_scan_bar"] = int(exp_open_ms)
        self.last_scan_ts = time.time()
        save_state(self.state)
        git_commit_push("state: scan")
        if c["notify_scan_summary"]:
            nxt = (int(time.time()) // S + 1) * S + c["scan_delay_sec"]
            self.tg.text(
                f"📡 <b>Скан завершён</b> · {c['timeframe'].upper()} · свеча {datetime.fromtimestamp(exp_open_ms / 1000, tz=timezone.utc):%d.%m %H:%M} UTC\n"
                f"Монет проверено: {len(syms)} · BULL {breadth[BULL]} · SIDE {breadth[SIDE]} · BEAR {breadth[BEAR]}\n"
                f"Прошли фильтры модели: {len(cands)} · отсеяно WF {rej['wf']}, HMM {rej['hmm']}, план {rej['plan']}\n"
                f"Новых сигналов: <b>{len(sent)}</b>" + (": " + ", ".join("#" + s for s in sent) if sent else "") +
                f" · активных сделок: {len(self.state['trades'])}\n"
                f"Время скана {time.time() - t0:.0f} с · следующий: {tz_str(nxt, c)}")
        log(f"скан готов: кандидатов {len(cands)}, сигналов {len(sent)}, обновлений {n_upd}, {time.time() - t0:.0f}с")
        return True

    # ---------- команды ----------
    def settings_text(self):
        out, cur = [], ""
        for k, v, d in SETTINGS:
            if v is None:
                cur += f"\n<b>{html.escape(k[2:])}</b>\n"
            else:
                val = self.cfg[k]
                val = ",".join(val) if isinstance(val, list) else val
                cur += f"<code>{k}</code> = <b>{html.escape(str(val))}</b> — {html.escape(d)}\n"
            if len(cur) > 3300:
                out.append(cur)
                cur = ""
        out.append(cur + "\nИзменить: <code>/set min_edge 0.6</code>")
        return out

    def handle(self, msg):
        text = (msg.get("text") or "").strip()
        chat = str(msg["chat"]["id"])
        uid = str(msg.get("from", {}).get("id", ""))
        if not text.startswith("/"):
            return
        if chat not in self.tg.allowed and uid not in self.tg.allowed:
            return
        parts = text.split()
        cmd = parts[0].split("@")[0].lower()
        c, s = self.cfg, self.state
        reply = lambda t: self.tg.text(t, chat)  # noqa: E731
        if cmd in ("/start", "/help"):
            reply("🤖 <b>Markov Regime Bot</b>\n/status — состояние\n/top — топ-10 по edge сейчас (без фильтров)\n"
                  "/trades — активные сделки\n/stats — итоги закрытых сделок\n/scan — сканировать сейчас\n"
                  "/profile — режим торговли (swing / intraday / scalp)\n"
                  "/settings — все настройки\n/set ключ значение — изменить, напр. <code>/set min_edge 0.6</code>\n"
                  "/stop confirm — остановить бота совсем")
        elif cmd == "/status":
            up = (time.time() - self.t_start) / 60
            S = TF_SEC[c["timeframe"]]
            nxt = (int(time.time()) // S + 1) * S + c["scan_delay_sec"]
            reply(f"✅ Работает · сессия №{s['run_count']} · аптайм {up:.0f} мин из {c['max_runtime_min']}\n"
                  f"TF {c['timeframe'].upper()} · рынок {c['market']} · min_edge {c['min_edge']} · HMM {'вкл' if c['use_hmm'] else 'выкл'} · WF {'вкл' if c['use_walk_forward'] else 'выкл'}\n"
                  f"Последний скан: {tz_str(self.last_scan_ts, c) if self.last_scan_ts else 'ещё не было в этой сессии'}\n"
                  f"Следующий: {tz_str(nxt, c)}\nАктивных сделок: {len(s['trades'])}")
        elif cmd == "/top":
            if not self.table:
                reply("Данных пока нет — дождитесь первого скана или отправьте /scan")
            else:
                lines = [f"{'🟢' if r['edge'] > 0 else '🔴'} <b>{r['sym']}</b> {NAMES[r['st']]} · edge {r['edge']:+.2f} · stick {r['pers']:.0%} · {r['ret']:+.1f}%" for r in self.table[:10]]
                reply("🔝 <b>Топ по |edge| (без фильтров HMM/WF)</b>\n" + "\n".join(lines))
        elif cmd == "/trades":
            if not s["trades"]:
                reply("Активных сделок нет.")
            else:
                reply("📂 <b>Активные сделки</b>\n" + "\n".join(
                    f"{'🟢' if t['dir'] == 1 else '🔴'} <b>{k}</b> {t['status']} · вход {fp(t['entry'])} · SL {fp(t['sl'])} · TP1 {fp(t['tp1'])}{' ✔' if t['tp1_done'] else ''} · TP2 {fp(t['tp2'])} · {t['bars']} св."
                    for k, t in s["trades"].items()))
        elif cmd == "/stats":
            cl = s["closed"]
            if not cl:
                reply("Закрытых сделок пока нет.")
            else:
                r = np.array([x["r"] for x in cl])
                reply(f"📈 <b>Итоги (виртуальные, по сигналам бота)</b>\nСделок: {len(r)} · в плюсе {np.mean(r > 0):.0%}\n"
                      f"Сумма: <b>{r.sum():+.2f}R</b> · среднее {r.mean():+.2f}R\n"
                      f"Лучшая {r.max():+.2f}R · худшая {r.min():+.2f}R")
        elif cmd == "/scan":
            reply("⏳ Запускаю скан...")
            self.force_scan = True
        elif cmd == "/profile":
            name = parts[1].lower() if len(parts) > 1 else ""
            if name not in PROFILES:
                reply("Режимы торговли:\n<code>/profile swing</code> — 1d, сделки на недели (как в видео)\n"
                      "<code>/profile intraday_4h</code> — 4h, держим до 2 суток\n"
                      "<code>/profile intraday_1h</code> — 1h, внутри дня\n"
                      "<code>/profile scalp_15m</code> — 15m, на часы\n"
                      "<code>/profile scalp_5m</code> — 5m, быстрый скальп\n"
                      f"Сейчас: <b>{c['profile']}</b> ({c['timeframe']})")
                return
            c.update(PROFILES[name])
            c["profile"] = name
            save_config(c)
            git_commit_push(f"config: profile {name}")
            s["last_scan_bar"] = 0
            reply(f"✅ Режим <b>{name}</b>: TF {c['timeframe']}, окно {c['lookback_bars']} св., макс. удержание {c['max_hold_bars']} св. "
                  f"({c['max_hold_bars'] * TF_SEC[c['timeframe']] / 3600:.1f} ч). Запускаю скан. Активные сделки продолжат отслеживаться.")
            self.force_scan = True
        elif cmd == "/settings":
            for part in self.settings_text():
                reply(part)
        elif cmd == "/set":
            if len(parts) < 3 or parts[1] not in DEFAULTS:
                reply("Формат: <code>/set ключ значение</code>. Список ключей: /settings")
                return
            ok, val = coerce(parts[1], " ".join(parts[2:]))
            if not ok:
                reply(f"❌ {html.escape(str(val))}")
                return
            if parts[1] == "profile" and val in PROFILES:
                self.handle({**msg, "text": f"/profile {val}"})
                return
            c[parts[1]] = val
            if parts[1] != "profile":
                c["profile"] = "custom"
            save_config(c)
            git_commit_push(f"config: {parts[1]}")
            shown = ",".join(val) if isinstance(val, list) else val
            reply(f"✅ <code>{parts[1]}</code> = <b>{html.escape(str(shown))}</b>\nПрименится при следующем скане (или сразу: /scan).")
        elif cmd == "/stop":
            if len(parts) > 1 and parts[1].lower() == "confirm":
                c["enabled"] = False
                save_config(c)
                reply("🛑 Бот остановлен. Цепочка перезапуска прекращена. Чтобы включить: Actions → Run workflow (галочка force_start).")
                self.stop = True
            else:
                reply("Это остановит бота полностью. Подтвердите: <code>/stop confirm</code>")
        else:
            reply("Неизвестная команда. /help")

    # ---------- главный цикл ----------
    def loop(self):
        c = self.cfg
        deadline = self.t_start + c["max_runtime_min"] * 60
        retry_at = 0
        last_hb = 0
        while not self.stop and time.time() < deadline:
            if time.time() - last_hb > 600:
                last_hb = time.time()
                log(f"жив · {(time.time() - self.t_start) / 60:.0f} мин · память {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} МБ")
            S = TF_SEC[c["timeframe"]]
            now = time.time()
            exp_open_ms = (int(now) // S) * S * 1000 - S * 1000
            due = (int(now) // S) * S + c["scan_delay_sec"]
            need = (self.state["last_scan_bar"] < exp_open_ms and now >= due) or self.force_scan
            if need and now >= retry_at:
                self.force_scan = False
                try:
                    self.run_scan()
                except Exception as e:  # noqa: BLE001
                    log("ОШИБКА скана:", e, traceback.format_exc()[-800:])
                    retry_at = time.time() + 180
                    self.tg.text(f"⚠️ Ошибка скана: {html.escape(str(e))[:300]}\nПовтор через 3 минуты.")
            nxt = (int(time.time()) // S + 1) * S + c["scan_delay_sec"]
            wait = int(max(1, min(25, nxt - time.time(), deadline - time.time())))
            if need and self.state["last_scan_bar"] < exp_open_ms:
                wait = 5
            for u in self.tg.updates(self.state["offset"], wait):
                self.state["offset"] = u["update_id"] + 1
                if "message" in u:
                    try:
                        self.handle(u["message"])
                    except Exception as e:  # noqa: BLE001
                        log("ошибка команды:", e)
                if self.stop:
                    break
        save_state(self.state)


def main():
    args = sys.argv[1:]
    cfg = load_config()
    if "--should-restart" in args:
        print("yes" if cfg["enabled"] and cfg["auto_restart"] else "no")
        return
    if "--save" in args:
        git_commit_push("state: end of run")
        return
    dry = os.environ.get("DRY_RUN") == "1"
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not dry and (not token or not chat):
        sys.exit("Нужны секреты TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID (Settings → Secrets and variables → Actions)")
    if os.environ.get("FORCE_START", "").lower() == "true" and not cfg["enabled"]:
        cfg["enabled"] = True
        save_config(cfg)
    if not cfg["enabled"]:
        log("Бот выключен (enabled=false) — выход. Для запуска: Run workflow с force_start.")
        return
    state = load_state()
    state["run_count"] += 1
    tg = Telegram(token, chat, os.environ.get("TELEGRAM_ADMIN_ID"), dry)
    bot = Bot(cfg, state, tg, Binance())
    tg.drop_webhook()
    try:
        S = TF_SEC[cfg["timeframe"]]
        if cfg["notify_startup"]:
            nxt = (int(time.time()) // S + 1) * S + cfg["scan_delay_sec"]
            tg.text(f"🤖 <b>Markov Regime Bot запущен</b> (сессия №{state['run_count']})\n"
                    f"Режим {cfg['profile']} · TF {cfg['timeframe']} · {cfg['market']} · до {cfg['max_symbols']} монет · min_edge {cfg['min_edge']} · "
                    f"HMM {'вкл' if cfg['use_hmm'] else 'выкл'} · WF {'вкл' if cfg['use_walk_forward'] else 'выкл'}\n"
                    f"Следующий плановый скан: {tz_str(nxt, cfg)}\n/help — команды")
        if "--once" in args:
            bot.run_scan()
            return
        def on_signal(signum, _frame):
            mins = (time.time() - bot.t_start) / 60
            log(f"ПОЛУЧЕН СИГНАЛ {signum} через {mins:.0f} мин — GitHub останавливает запуск")
            try:
                tg.text(f"⚠️ Запуск остановлен снаружи (сигнал {signum}) через {mins:.0f} мин из {cfg['max_runtime_min']}. "
                        f"Это решение GitHub или отмена вручную, не ошибка бота. Следующий запуск стартует автоматически.")
            except Exception:  # noqa: BLE001
                pass
            bot.stop = True
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        # Супервизор: любая ошибка внутри цикла НЕ завершает запуск — бот работает до конца отведённого времени
        deadline = bot.t_start + cfg["max_runtime_min"] * 60
        last_alert = 0
        while not bot.stop and time.time() < deadline:
            try:
                bot.loop()
            except Exception as e:  # noqa: BLE001
                err = traceback.format_exc()
                log("ОШИБКА в цикле (бот продолжает работу):", err)
                if time.time() - last_alert > 900:
                    last_alert = time.time()
                    tg.text("⚠️ Ошибка в цикле, бот продолжает работать: " + html.escape(str(e))[:300])
                time.sleep(30)
            else:
                if not bot.stop and time.time() < deadline:
                    time.sleep(5)
        log(f"Выход: stop={bot.stop}, работал {(time.time() - bot.t_start) / 60:.0f} мин")
        if not bot.stop and cfg["notify_startup"]:
            tg.text(f"⏹ Сессия №{state['run_count']} отработала {(time.time() - bot.t_start) / 60:.0f} мин. Следующая стартует автоматически.")
    finally:
        save_state(state)


if __name__ == "__main__":
    main()
