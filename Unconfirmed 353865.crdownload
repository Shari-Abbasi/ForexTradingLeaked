"""
Forex Trading Leaked - backend API
==================================
TradingView-style backend that detects ICT (Inner Circle Trader) concepts on
live forex candles, returns them as chart overlays, builds long/short trade
setups (entry / stop / targets), and uses Groq (free tier) for an AI analysis.

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY=gsk_...            # free key from console.groq.com
    uvicorn api:app --reload --port 8000

Endpoints:
    GET  /api/health
    GET  /api/concepts                     list of ICT concepts detected
    GET  /api/symbols
    GET  /api/candles?symbol=EURUSD&timeframe=15m
    GET  /api/ict?symbol=EURUSD&timeframe=15m     candles + overlays + setups
    POST /api/analyze  {symbol, timeframe, question?}   Groq narrative
    GET  /api/groq/models                  models your Groq key can use
    WS   /ws/{symbol}/{timeframe}          live stream of candles + overlays

Data: yfinance (free, slightly delayed). Swap `fetch_candles()` for your broker
feed (Exness / MT5 / OANDA) later without touching the ICT engine.

Not financial advice. Rule-based ICT detection is a charting aid, not a signal
guarantee - always backtest and use your own risk management.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

NY = ZoneInfo("America/New_York")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FALLBACKS = ["openai/gpt-oss-120b", "llama-3.1-8b-instant"]

# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------
SYMBOLS = {
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X", "NZDUSD": "NZDUSD=X", "USDCAD": "CAD=X",
    "USDCHF": "CHF=X", "EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X",
    "EURGBP": "EURGBP=X", "AUDJPY": "AUDJPY=X",
    "XAUUSD": "GC=F", "XAGUSD": "SI=F", "NAS100": "NQ=F", "US30": "YM=F",
    "BTCUSD": "BTC-USD",
}

# interval, period, resample rule, cache TTL (seconds)
TIMEFRAMES = {
    "1m": ("1m", "5d", None, 5),
    "5m": ("5m", "30d", None, 8),
    "15m": ("15m", "30d", None, 10),
    "30m": ("30m", "30d", None, 15),
    "1h": ("1h", "180d", None, 30),
    "4h": ("1h", "360d", "4h", 60),
    "1d": ("1d", "3y", None, 120),
}
INTRADAY = {"1m", "5m", "15m", "30m", "1h"}
HTF_OF = {"1m": "15m", "5m": "1h", "15m": "1h", "30m": "4h", "1h": "1d", "4h": "1d", "1d": "1d"}

_cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}


class DataError(Exception):
    pass


def resolve_symbol(symbol: str) -> str:
    s = symbol.upper().replace("/", "").replace("_", "").strip()
    if s in SYMBOLS:
        return SYMBOLS[s]
    if len(s) == 6 and s.isalpha():
        return f"{s}=X"
    return symbol  # raw yfinance ticker


def fetch_candles(symbol: str, tf: str) -> pd.DataFrame:
    """Return OHLCV dataframe indexed by UTC time. Replace with a broker feed if desired."""
    if tf not in TIMEFRAMES:
        raise DataError(f"Unsupported timeframe '{tf}'. Use one of {list(TIMEFRAMES)}")
    interval, period, rule, ttl = TIMEFRAMES[tf]
    ticker = resolve_symbol(symbol)
    key = (ticker, tf)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1].copy()

    raw = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False, actions=False)
    if raw is None or raw.empty:
        raise DataError(f"No data returned for {symbol} ({ticker}) {tf}")
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")

    if rule:  # build 4h candles aligned to New York midnight
        ny = df.tz_convert(NY)
        ny = ny.resample(rule, origin="start_day").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["open"])
        df = ny.tz_convert("UTC")

    _cache[key] = (time.time(), df)
    return df.copy()


# --------------------------------------------------------------------------
# ICT engine helpers
# --------------------------------------------------------------------------
def calc_atr(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean().to_numpy()


def find_swings(h: np.ndarray, l: np.ndarray, n: int) -> tuple[list[int], list[int]]:
    sh, sl = [], []
    for i in range(n, len(h) - n):
        if h[i] >= h[i - n:i].max() and h[i] > h[i + 1:i + n + 1].max():
            sh.append(i)
        if l[i] <= l[i - n:i].min() and l[i] < l[i + 1:i + n + 1].min():
            sl.append(i)
    return sh, sl


def market_structure(df: pd.DataFrame, sh: list[int], sl: list[int], n: int) -> tuple[list[dict], int]:
    """BOS (continuation) and CHoCH (reversal / market structure shift), close-based."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    shs, sls = set(sh), set(sl)
    events, trend, last_h, last_l = [], 0, None, None
    for i in range(len(df)):
        j = i - n
        if j >= 0:
            if j in shs:
                last_h = (j, h[j])
            if j in sls:
                last_l = (j, l[j])
        if last_h is not None and c[i] > last_h[1]:
            events.append({"type": "BOS" if trend >= 0 else "CHoCH", "dir": "bull",
                           "level": last_h[1], "i1": last_h[0], "i2": i})
            trend, last_h = 1, None
        elif last_l is not None and c[i] < last_l[1]:
            events.append({"type": "BOS" if trend <= 0 else "CHoCH", "dir": "bear",
                           "level": last_l[1], "i1": last_l[0], "i2": i})
            trend, last_l = -1, None
    return events, trend


def find_fvgs(df: pd.DataFrame, atr: np.ndarray, min_size: float = 0.15) -> list[dict]:
    """Fair Value Gaps, plus Inversion FVGs (IFVG) once a candle closes through the gap."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n, out = len(df), []
    for i in range(2, n):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= min_size * atr[i]:
            d, top, bot = "bull", l[i], h[i - 2]
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= min_size * atr[i]:
            d, top, bot = "bear", l[i - 2], h[i]
        else:
            continue
        mit_i, inv_i, touched = None, None, False
        if i + 1 < n:
            fl, fh, fc = l[i + 1:], h[i + 1:], c[i + 1:]
            if d == "bull":
                touch = np.where(fl <= top)[0]
                fill = np.where(fl <= bot)[0]
                inv = np.where(fc < bot)[0]
            else:
                touch = np.where(fh >= bot)[0]
                fill = np.where(fh >= top)[0]
                inv = np.where(fc > top)[0]
            touched = touch.size > 0
            mit_i = int(fill[0]) + i + 1 if fill.size else None
            inv_i = int(inv[0]) + i + 1 if inv.size else None
        out.append({"kind": "FVG", "dir": d, "top": top, "bottom": bot, "ce": (top + bot) / 2,
                    "i1": i - 1, "i2": mit_i if mit_i is not None else n - 1,
                    "mitigated": mit_i is not None, "touched": touched})
        if inv_i is not None:  # inversion FVG: broken gap flips polarity
            out.append({"kind": "IFVG", "dir": "bear" if d == "bull" else "bull", "top": top, "bottom": bot,
                        "ce": (top + bot) / 2, "i1": inv_i, "i2": n - 1, "mitigated": False, "touched": False})
    return out


def find_order_blocks(df: pd.DataFrame, events: list[dict], atr: np.ndarray) -> list[dict]:
    """Order blocks = last opposing candle before the displacement that broke structure.
    Broken OBs flip into Breaker Blocks."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    seen: dict[tuple, dict] = {}
    for e in events:
        i1, i2, bull = e["i1"], e["i2"], e["dir"] == "bull"
        leg = slice(i1, i2 + 1)
        ext = i1 + int(np.argmin(l[leg]) if bull else np.argmax(h[leg]))
        body = np.abs(c[ext + 1:i2 + 1] - o[ext + 1:i2 + 1])
        if body.size == 0 or body.max() < 0.8 * atr[i2]:
            continue  # no displacement -> not a valid OB
        k = None
        for q in range(ext, max(ext - 6, -1), -1):
            if (c[q] < o[q]) if bull else (c[q] > o[q]):
                k = q
                break
        k = ext if k is None else k
        key = ("bull" if bull else "bear", k)
        if key in seen:
            continue
        top, bot = h[k], l[k]
        after_l, after_h, after_c = l[i2 + 1:], h[i2 + 1:], c[i2 + 1:]
        if bull:
            touch = np.where(after_l <= top)[0]
            brk = np.where(after_c < bot)[0]
        else:
            touch = np.where(after_h >= bot)[0]
            brk = np.where(after_c > top)[0]
        broken_i = int(brk[0]) + i2 + 1 if brk.size else None
        status = "broken" if broken_i is not None else ("tested" if touch.size else "fresh")
        seen[key] = {"kind": "OB", "dir": key[0], "top": top, "bottom": bot, "mean": (top + bot) / 2,
                     "i1": k, "i2": broken_i if broken_i is not None else n - 1, "status": status,
                     "origin": e["type"]}
        if broken_i is not None:  # breaker block (flipped OB)
            bd = "bear" if bull else "bull"
            rest_c, rest_h, rest_l = c[broken_i + 1:], h[broken_i + 1:], l[broken_i + 1:]
            if bd == "bear":
                invalid = np.where(rest_c > top)[0]
                touched = np.where(rest_h >= bot)[0]
            else:
                invalid = np.where(rest_c < bot)[0]
                touched = np.where(rest_l <= top)[0]
            if not invalid.size:
                seen[("breaker", bd, k)] = {"kind": "BREAKER", "dir": bd, "top": top, "bottom": bot,
                                            "mean": (top + bot) / 2, "i1": broken_i, "i2": n - 1,
                                            "status": "tested" if touched.size else "fresh", "origin": "OB flip"}
    return list(seen.values())


def find_liquidity(df: pd.DataFrame, sh: list[int], sl: list[int], atr: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Buy-side / sell-side liquidity (swing highs/lows), equal highs/lows, and liquidity sweeps."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n, tol = len(df), 0.25 * float(np.mean(atr[-100:]))
    levels, sweeps = [], []
    for side, idxs, arr in (("BSL", sh, h), ("SSL", sl, l)):
        for j in idxs:
            lvl = arr[j]
            if side == "BSL":
                hits = np.where(h[j + 1:] > lvl)[0]
            else:
                hits = np.where(l[j + 1:] < lvl)[0]
            k = int(hits[0]) + j + 1 if hits.size else None
            equal = any(abs(arr[m] - lvl) <= tol and abs(m - j) > 2 for m in idxs if m != j)
            levels.append({"side": side, "price": lvl, "i1": j, "i2": k if k is not None else n - 1,
                           "swept": k is not None, "equal": equal})
            if k is not None:
                rejected = c[k] < lvl if side == "BSL" else c[k] > lvl
                if rejected:  # wick through the level, close back inside -> stop hunt / sweep
                    sweeps.append({"side": side, "level": lvl, "i": k,
                                   "extreme": h[k] if side == "BSL" else l[k],
                                   "signal": "bearish" if side == "BSL" else "bullish"})
    return levels, sweeps


def dealing_range(df: pd.DataFrame, sh: list[int], sl: list[int]) -> dict:
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    price, n = float(df["close"].iloc[-1]), len(df)
    rh = h[sh[-1]] if sh else h.max()
    rl = l[sl[-1]] if sl else l.min()
    i_start = min(sh[-1] if sh else 0, sl[-1] if sl else 0)
    if rh <= rl:
        rh, rl, i_start = h[-100:].max(), l[-100:].min(), max(0, n - 100)
    r = rh - rl
    return {
        "high": rh, "low": rl, "eq": (rh + rl) / 2, "i1": i_start, "i2": n - 1,
        "zone": "premium" if price > (rh + rl) / 2 else "discount",
        "ote_long": {"top": rh - 0.62 * r, "bottom": rh - 0.79 * r, "sweet_spot": rh - 0.705 * r},
        "ote_short": {"top": rl + 0.79 * r, "bottom": rl + 0.62 * r, "sweet_spot": rl + 0.705 * r},
        "fib": {str(f): rh - f * r for f in (0, 0.236, 0.382, 0.5, 0.618, 0.705, 0.786, 1)},
    }


# Windows in New York time (start_hour, end_hour)
KILL_ZONES = {
    "ASIA": (20, 24), "LONDON_KZ": (2, 5), "NY_AM_KZ": (7, 10), "LONDON_CLOSE_KZ": (10, 12),
    "SILVER_BULLET_LONDON": (3, 4), "SILVER_BULLET_NY_AM": (10, 11), "SILVER_BULLET_NY_PM": (14, 15),
}


def active_kill_zones(now_utc: Optional[pd.Timestamp] = None) -> list[str]:
    now = (now_utc or pd.Timestamp.now(tz="UTC")).tz_convert(NY)
    hr = now.hour + now.minute / 60
    return [k for k, (s, e) in KILL_ZONES.items() if s <= hr < e]


def session_boxes(df: pd.DataFrame, days: int = 4) -> list[dict]:
    """Asia range, London / NY kill-zone ranges, silver bullet windows for the last N days."""
    ny = df.index.tz_convert(NY)
    hr = ny.hour + ny.minute / 60
    date = pd.Series(ny.date, index=df.index)
    t = to_epoch(df.index)
    boxes = []
    for d in sorted(set(ny.date))[-days:]:
        for name, (s, e) in KILL_ZONES.items():
            m = (date.to_numpy() == d) & (hr >= s) & (hr < e)
            if not m.any():
                continue
            boxes.append({"name": name, "date": str(d), "t1": int(t[m][0]), "t2": int(t[m][-1]),
                          "high": float(df["high"].to_numpy()[m].max()), "low": float(df["low"].to_numpy()[m].min())})
    return boxes


def key_levels(df: pd.DataFrame, tf: str) -> list[dict]:
    """Previous day / week high-low and midnight open."""
    out = []
    t = to_epoch(df.index)
    if tf == "1d":
        if len(df) >= 2:
            out += [{"name": "PDH", "price": float(df["high"].iloc[-2]), "t1": int(t[-2])},
                    {"name": "PDL", "price": float(df["low"].iloc[-2]), "t1": int(t[-2])}]
    else:
        ny = df.index.tz_convert(NY)
        g = df.groupby(ny.date)
        hi, lo = g["high"].max(), g["low"].min()
        if len(hi) >= 2:
            first_prev = t[np.where(ny.date == hi.index[-2])[0][0]]
            out += [{"name": "PDH", "price": float(hi.iloc[-2]), "t1": int(first_prev)},
                    {"name": "PDL", "price": float(lo.iloc[-2]), "t1": int(first_prev)}]
        if tf in INTRADAY:
            today = np.where(ny.date == hi.index[-1])[0]
            out.append({"name": "MIDNIGHT_OPEN", "price": float(df["open"].iloc[today[0]]), "t1": int(t[today[0]])})
        wk = ny.tz_localize(None).to_period("W")
        gw = df.groupby(wk)
        whi, wlo = gw["high"].max(), gw["low"].min()
        if len(whi) >= 2:
            first_pw = t[np.where(wk == whi.index[-2])[0][0]]
            out += [{"name": "PWH", "price": float(whi.iloc[-2]), "t1": int(first_pw)},
                    {"name": "PWL", "price": float(wlo.iloc[-2]), "t1": int(first_pw)}]
    return out


def judas_swings(df: pd.DataFrame, boxes: list[dict]) -> list[dict]:
    """Sweep of the Asia range during the London kill zone (Judas swing / Power of 3 manipulation)."""
    out = []
    ny = df.index.tz_convert(NY)
    hr = ny.hour + ny.minute / 60
    t = to_epoch(df.index)
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    for b in boxes:
        if b["name"] != "LONDON_KZ":
            continue
        asia_list = [a for a in boxes if a["name"] == "ASIA" and a["t2"] < b["t1"]]
        asia = asia_list[-1] if asia_list else None
        if not asia:
            continue
        m = np.where((t >= b["t1"]) & (t <= b["t2"]))[0]
        for i in m:
            if h[i] > asia["high"] and c[i] < asia["high"]:
                out.append({"time": int(t[i]), "price": float(h[i]), "swept": "ASIA_HIGH", "signal": "bearish"})
                break
            if l[i] < asia["low"] and c[i] > asia["low"]:
                out.append({"time": int(t[i]), "price": float(l[i]), "swept": "ASIA_LOW", "signal": "bullish"})
                break
    return out


def to_epoch(idx: pd.DatetimeIndex) -> np.ndarray:
    return ((idx - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy().astype("int64")


def htf_bias(symbol: str, tf: str) -> dict:
    """Higher-timeframe market-structure bias."""
    htf = HTF_OF[tf]
    try:
        d = fetch_candles(symbol, htf).tail(400)
        h, l = d["high"].to_numpy(), d["low"].to_numpy()
        sh, sl = find_swings(h, l, 3)
        ev, trend = market_structure(d, sh, sl, 3)
        last = ev[-1] if ev else None
        return {"timeframe": htf, "trend": trend,
                "label": {1: "bullish", -1: "bearish", 0: "neutral"}[trend],
                "last_event": f"{last['type']} {last['dir']}" if last else None}
    except Exception:
        return {"timeframe": htf, "trend": 0, "label": "neutral", "last_event": None}


# --------------------------------------------------------------------------
# Trade setups (entry / stop / targets)
# --------------------------------------------------------------------------
def _overlap(a_top, a_bot, b_top, b_bot) -> Optional[tuple[float, float]]:
    top, bot = min(a_top, b_top), max(a_bot, b_bot)
    return (top, bot) if top > bot else None


def build_setups(ctx: dict) -> list[dict]:
    price, atr = ctx["price"], ctx["atr"]
    n = ctx["n"]
    setups = []
    for direction in ("long", "short"):
        bull = direction == "long"
        want = "bull" if bull else "bear"
        ote = ctx["pd"]["ote_long" if bull else "ote_short"]
        in_pd_zone = ctx["pd"]["zone"] == ("discount" if bull else "premium")

        zones = []
        for z in ctx["obs"]:
            if z["dir"] == want and z["status"] != "broken":
                zones.append({**z, "src": z["kind"], "entry": z["mean"]})
        for z in ctx["fvgs"]:
            if z["dir"] == want and not z["mitigated"] and z["kind"] in ("FVG", "IFVG"):
                zones.append({**z, "src": z["kind"], "entry": z["ce"]})
        # zone must be on the correct side of price and not already violated
        zones = [z for z in zones if (z["bottom"] < price if bull else z["top"] > price)
                 and (n - 1 - z["i1"]) <= 250]

        scored = []
        for z in zones:
            conf, score = [], 1
            ov_ote = _overlap(z["top"], z["bottom"], ote["top"], ote["bottom"])
            if ov_ote:
                score += 2
                conf.append("Inside OTE (62-79%) of dealing range")
            if in_pd_zone:
                score += 1
                conf.append("Discount zone (buy low)" if bull else "Premium zone (sell high)")
            if z.get("status") == "fresh" or (z["src"] in ("FVG", "IFVG") and not z.get("touched")):
                score += 1
                conf.append("Fresh / untested zone")
            partner = [p for p in zones if p is not z and p["src"] != z["src"]
                       and _overlap(z["top"], z["bottom"], p["top"], p["bottom"])]
            if partner:
                score += 2
                conf.append(f"{z['src']} + {partner[0]['src']} confluence")
                ov = _overlap(z["top"], z["bottom"], partner[0]["top"], partner[0]["bottom"])
                z = {**z, "entry": (ov[0] + ov[1]) / 2}
            if z["src"] == "BREAKER":
                conf.append("Breaker block")
            if z["src"] == "IFVG":
                conf.append("Inversion FVG")
            scored.append((score, -abs(price - z["entry"]), z, conf))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        seen_entries: list[float] = []
        for base_score, _, z, conf in scored[:6]:
            if any(abs(z["entry"] - e) < 0.3 * atr for e in seen_entries):
                continue
            seen_entries.append(z["entry"])
            score, conf = base_score, list(conf)

            inside = z["bottom"] <= price <= z["top"]
            entry = (min(z["entry"], price) if bull else max(z["entry"], price)) if inside else z["entry"]

            # stop: beyond the zone and beyond any nearby liquidity-grab extreme
            buf = 0.15 * atr
            stop_base = z["bottom"] if bull else z["top"]
            for s in ctx["sweeps"]:
                if s["signal"] == ("bullish" if bull else "bearish") and abs(s["i"] - z["i1"]) <= 15:
                    stop_base = min(stop_base, s["extreme"]) if bull else max(stop_base, s["extreme"])
                    score += 1
                    conf.append("Liquidity sweep behind the zone (stop hunt done)")
                    break
            stop = stop_base - buf if bull else stop_base + buf
            risk = entry - stop if bull else stop - entry
            if risk <= 0 or (bull and price <= stop) or ((not bull) and price >= stop):
                continue

            # targets: opposing liquidity pools, key levels, dealing-range extreme
            cands = []
            for lv in ctx["liq"]:
                if not lv["swept"] and lv["side"] == ("BSL" if bull else "SSL"):
                    cands.append((lv["price"], ("Equal highs (EQH)" if lv["equal"] else "Buy-side liquidity")
                                  if bull else ("Equal lows (EQL)" if lv["equal"] else "Sell-side liquidity")))
            for k in ctx["levels"]:
                if k["name"] in ("PDH", "PWH") and bull:
                    cands.append((k["price"], k["name"]))
                if k["name"] in ("PDL", "PWL") and not bull:
                    cands.append((k["price"], k["name"]))
            cands.append((ctx["pd"]["high"] if bull else ctx["pd"]["low"], "Dealing range high" if bull else "Dealing range low"))
            cands = sorted({round(p, 6): (p, name) for p, name in cands
                            if (p > entry + 0.5 * risk if bull else p < entry - 0.5 * risk)}.values(),
                           key=lambda x: x[0] if bull else -x[0])
            tps = [{"price": p, "label": name, "rr": abs(p - entry) / risk} for p, name in cands[:3]]
            if not tps:
                p = entry + 2 * risk if bull else entry - 2 * risk
                tps = [{"price": p, "label": "2R projection", "rr": 2.0}]

            # confluence with bias / structure / timing
            bias_dir = ctx["bias"]["final"]
            if bias_dir == ("bullish" if bull else "bearish"):
                score += 2
                conf.append(f"Aligned with {ctx['bias']['source']} bias ({bias_dir})")
            elif bias_dir != "neutral":
                score -= 2
                conf.append(f"COUNTER-TREND vs {ctx['bias']['source']} bias ({bias_dir})")
            for e in ctx["structure"][-3:]:
                if e["dir"] == want and n - 1 - e["i2"] <= 40:
                    score += 2 if e["type"] == "CHoCH" else 1
                    conf.append(f"Recent {e['type']} {e['dir']}")
                    break
            if ctx["kz"]:
                score += 1
                conf.append("Active kill zone: " + ", ".join(ctx["kz"]))
            for j in ctx["judas"]:
                if j["signal"] == ("bullish" if bull else "bearish"):
                    score += 1
                    conf.append(f"Judas swing ({j['swept']} swept)")
                    break

            grade = "A+" if score >= 9 else "A" if score >= 7 else "B" if score >= 5 else "C"
            setups.append({
                "direction": direction, "grade": grade, "score": score,
                "zone": {"type": z["src"], "top": z["top"], "bottom": z["bottom"]},
                "entry": entry, "entry_type": "market (price in zone)" if inside else "limit",
                "stop_loss": stop, "risk": risk, "take_profits": tps,
                "status": "in_zone" if inside else "waiting",
                "distance_atr": abs(price - entry) / atr,
                "confluences": conf,
                "invalidation": f"Candle close {'below' if bull else 'above'} {stop:.5f} invalidates the setup",
            })
    setups.sort(key=lambda s: s["score"], reverse=True)
    # keep the best 2 per direction so the chart always shows both long and short ideas
    out, count = [], {"long": 0, "short": 0}
    for s in setups:
        if count[s["direction"]] < 2:
            out.append(s)
            count[s["direction"]] += 1
    return out


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def analyze_ict(df: pd.DataFrame, symbol: str, tf: str, htf: Optional[dict] = None) -> dict:
    df = df.tail(800)
    n = len(df)
    if n < 60:
        raise DataError("Not enough candles for ICT analysis (need 60+)")
    h, l, c, o = (df[k].to_numpy() for k in ("high", "low", "close", "open"))
    t = to_epoch(df.index)
    atr = calc_atr(df)
    price = float(c[-1])

    swing_n = 3 if tf in ("1m", "5m", "15m") else 2 if tf in ("30m", "1h") else 2
    sh, sl = find_swings(h, l, swing_n)
    events, trend = market_structure(df, sh, sl, swing_n)
    fvgs = find_fvgs(df, atr)
    obs = find_order_blocks(df, events, atr)
    liq, sweeps = find_liquidity(df, sh, sl, atr)
    pdr = dealing_range(df, sh, sl)

    intraday = tf in INTRADAY
    boxes = session_boxes(df) if intraday else []
    levels = key_levels(df, tf)
    judas = judas_swings(df, boxes) if intraday else []
    kz = active_kill_zones() if intraday else []

    body = np.abs(c - o)
    disp_idx = [i for i in range(max(0, n - 120), n) if body[i] > 1.5 * atr[i]]
    displacement = [{"time": int(t[i]), "dir": "bull" if c[i] > o[i] else "bear", "price": float(c[i])} for i in disp_idx[-15:]]

    ltf_label = {1: "bullish", -1: "bearish", 0: "neutral"}[trend]
    if htf and htf["label"] != "neutral":
        bias = {"final": htf["label"], "source": f"{htf['timeframe']} HTF", "htf": htf, "ltf": ltf_label}
    else:
        bias = {"final": ltf_label, "source": f"{tf} structure", "htf": htf, "ltf": ltf_label}

    # ---- trim to what a chart can show cleanly ----
    def T(i): return int(t[min(max(i, 0), n - 1)])

    live_obs = [z for z in obs if z["status"] != "broken" and n - 1 - z["i1"] <= 300][-14:]
    live_fvgs = [z for z in fvgs if (not z["mitigated"] and n - 1 - z["i1"] <= 300) or (z["mitigated"] and n - 1 - z["i2"] <= 25)][-24:]
    liq_show = [x for x in liq if (not x["swept"] and n - 1 - x["i1"] <= 400) or (x["swept"] and n - 1 - x["i2"] <= 40)][-24:]

    ctx = {"price": price, "atr": float(atr[-1]), "n": n, "pd": pdr, "obs": obs, "fvgs": fvgs, "liq": liq,
           "levels": levels, "sweeps": sweeps, "structure": events, "bias": bias, "kz": kz, "judas": judas}
    setups = build_setups(ctx)

    overlays = {
        "swings": [{"time": T(i), "price": float(h[i]), "type": "SH"} for i in sh[-20:]]
                  + [{"time": T(i), "price": float(l[i]), "type": "SL"} for i in sl[-20:]],
        "structure": [{"type": e["type"], "dir": e["dir"], "level": e["level"], "t1": T(e["i1"]), "t2": T(e["i2"])}
                      for e in events[-14:]],
        "fvg": [{"kind": z["kind"], "dir": z["dir"], "top": z["top"], "bottom": z["bottom"], "ce": z["ce"],
                 "t1": T(z["i1"]), "t2": T(z["i2"]), "mitigated": z["mitigated"]} for z in live_fvgs],
        "order_blocks": [{"kind": z["kind"], "dir": z["dir"], "top": z["top"], "bottom": z["bottom"], "mean": z["mean"],
                          "t1": T(z["i1"]), "t2": T(z["i2"]), "status": z["status"], "origin": z["origin"]} for z in live_obs],
        "liquidity": [{"side": x["side"], "price": x["price"], "t1": T(x["i1"]), "t2": T(x["i2"]),
                       "equal": x["equal"], "swept": x["swept"]} for x in liq_show],
        "sweeps": [{"time": T(s["i"]), "level": s["level"], "extreme": s["extreme"], "side": s["side"], "signal": s["signal"]}
                   for s in sweeps[-8:]],
        "premium_discount": {**{k: v for k, v in pdr.items() if k not in ("i1", "i2")}, "t1": T(pdr["i1"]), "t2": T(pdr["i2"])},
        "sessions": boxes,
        "key_levels": levels,
        "judas_swings": judas,
        "displacement": displacement,
    }

    nearest = lambda zs: sorted(zs, key=lambda z: abs(price - (z["top"] + z["bottom"]) / 2))[:3]
    summary = {
        "symbol": symbol.upper(), "timeframe": tf, "price": price, "atr": float(atr[-1]),
        "bias": bias, "active_kill_zones": kz, "ny_time": pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d %H:%M"),
        "dealing_range_zone": pdr["zone"], "equilibrium": pdr["eq"],
        "recent_structure": [f"{e['type']} {e['dir']} @ {e['level']:.5f} ({n-1-e['i2']} bars ago)" for e in events[-4:]],
        "nearest_order_blocks": [{"kind": z["kind"], "dir": z["dir"], "top": z["top"], "bottom": z["bottom"], "status": z["status"]}
                                 for z in nearest(live_obs)],
        "nearest_fvgs": [{"kind": z["kind"], "dir": z["dir"], "top": z["top"], "bottom": z["bottom"]}
                         for z in nearest([f for f in live_fvgs if not f["mitigated"]])],
        "unswept_liquidity": [{"side": x["side"], "price": x["price"], "equal": x["equal"]}
                              for x in sorted([x for x in liq_show if not x["swept"]], key=lambda x: abs(x["price"] - price))[:6]],
        "recent_sweeps": [f"{s['side']} swept at {s['level']:.5f} -> {s['signal']} ({n-1-s['i']} bars ago)" for s in sweeps[-3:]],
        "key_levels": {k["name"]: k["price"] for k in levels},
        "judas_swings": judas[-2:],
        "setups": setups,
    }
    return {
        "symbol": symbol.upper(), "timeframe": tf, "price": price, "atr": float(atr[-1]),
        "bias": bias, "kill_zones_active": kz, "overlays": overlays, "setups": setups,
        "candles": [{"time": int(t[i]), "open": float(o[i]), "high": float(h[i]), "low": float(l[i]), "close": float(c[i]),
                     "volume": float(df["volume"].iloc[i])} for i in range(n)],
        "_summary": summary,
    }


def _clean(obj: Any, dp: int) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v, dp) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, dp) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), dp)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def run_analysis(symbol: str, tf: str, limit: int = 600) -> dict:
    df = fetch_candles(symbol, tf).tail(max(100, min(limit, 1500)))
    htf = htf_bias(symbol, tf)
    res = analyze_ict(df, symbol, tf, htf)
    price = res["price"]
    dp = 2 if price >= 500 else 3 if price >= 20 else 5
    return _clean(res, dp)


# --------------------------------------------------------------------------
# Groq (free tier) analysis
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert ICT (Inner Circle Trader / Smart Money Concepts) forex analyst.
You receive a JSON snapshot of ICT concepts ALREADY DETECTED on a live chart (market structure, BOS/CHoCH,
order blocks, breakers, FVG/IFVG, liquidity pools, sweeps, premium/discount, OTE, kill zones, key levels,
and rule-based trade setups with entry/stop/targets).

Rules:
- Use ONLY price levels present in the snapshot. Never invent levels.
- Explain the story in ICT terms: HTF bias -> liquidity taken/targeted -> PD array (OB/FVG) to trade from -> target.
- Say clearly where to go LONG or SHORT (or to stay out), where the stop loss goes, and where price is likely heading.
- Be honest about conflicts (counter-trend setups, no kill zone, premium/discount mismatch) and about uncertainty.
- Always mention what would invalidate the idea. This is educational analysis, not financial advice.

Respond with a single JSON object with keys:
"bias" (bullish|bearish|neutral), "confidence" (0-100), "narrative" (3-6 sentences),
"best_setup" ({"direction","entry","stop_loss","take_profits":[...],"reasoning"} or null),
"wait_for" (string: confirmation to wait for before entering),
"risks" (array of short strings)."""


def _groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise HTTPException(503, "GROQ_API_KEY is not set. Create a free key at console.groq.com and export it.")
    from groq import Groq
    return Groq(api_key=key)


def call_groq(summary: dict, question: Optional[str]) -> tuple[str, dict]:
    client = _groq_client()
    user = "ICT snapshot:\n" + json.dumps(summary, default=str)
    if question:
        user += f"\n\nTrader question: {question}"
    errors = []
    for model in [GROQ_MODEL] + [m for m in GROQ_FALLBACKS if m != GROQ_MODEL]:
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0.2, max_tokens=1000,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            )
            return model, json.loads(resp.choices[0].message.content)
        except Exception as e:  # rate limit, retired model, bad JSON -> try next model
            errors.append(f"{model}: {e}")
    raise HTTPException(502, "Groq request failed: " + " | ".join(errors)[:600])


# --------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------
app = FastAPI(title="Forex Trading Leaked - ICT API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    symbol: str = "EURUSD"
    timeframe: str = "15m"
    question: Optional[str] = None


@app.get("/api/health")
def health():
    return {"status": "ok", "groq_configured": bool(os.getenv("GROQ_API_KEY")), "groq_model": GROQ_MODEL}


@app.get("/api/symbols")
def symbols():
    return {"symbols": list(SYMBOLS), "timeframes": list(TIMEFRAMES)}


@app.get("/api/concepts")
def concepts():
    return {"detected": [
        "Swing highs / lows", "Market structure: BOS and CHoCH (MSS)", "Displacement candles",
        "Fair Value Gaps (FVG) with consequent encroachment", "Inversion FVG (IFVG)",
        "Order Blocks (fresh / tested)", "Breaker Blocks",
        "Buy-side / sell-side liquidity, equal highs / lows", "Liquidity sweeps (stop hunts)",
        "Premium / Discount, equilibrium, OTE 62-79%, Fibonacci levels",
        "Asia range, London / NY AM / London-close kill zones, Silver Bullet windows",
        "Judas swing (Asia range sweep in London)", "PDH / PDL / PWH / PWL / midnight open",
        "HTF bias vs LTF structure", "Trade setups: entry, stop loss, 1-3 targets, RR, grade"],
        "not_yet": ["SMT divergence", "Rejection / propulsion / mitigation blocks", "Volume imbalance",
                    "Balanced price range", "Weekly/Monthly templates"]}


@app.get("/api/candles")
async def candles(symbol: str = "EURUSD", timeframe: str = "15m", limit: int = Query(500, ge=50, le=1500)):
    try:
        df = await asyncio.to_thread(fetch_candles, symbol, timeframe)
    except DataError as e:
        raise HTTPException(404, str(e))
    t = to_epoch(df.index)
    df = df.tail(limit)
    t = t[-len(df):]
    return {"symbol": symbol.upper(), "timeframe": timeframe,
            "candles": [{"time": int(t[i]), "open": float(r.open), "high": float(r.high), "low": float(r.low),
                         "close": float(r.close), "volume": float(r.volume)} for i, r in enumerate(df.itertuples())]}


@app.get("/api/ict")
async def ict(symbol: str = "EURUSD", timeframe: str = "15m", limit: int = Query(600, ge=100, le=1500)):
    try:
        res = await asyncio.to_thread(run_analysis, symbol, timeframe, limit)
    except DataError as e:
        raise HTTPException(404, str(e))
    res.pop("_summary", None)
    return res


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        res = await asyncio.to_thread(run_analysis, req.symbol, req.timeframe, 600)
    except DataError as e:
        raise HTTPException(404, str(e))
    model, ai = await asyncio.to_thread(call_groq, res["_summary"], req.question)
    return {"symbol": res["symbol"], "timeframe": res["timeframe"], "price": res["price"],
            "model": model, "ai": ai, "rule_based_setups": res["setups"]}


@app.get("/api/groq/models")
async def groq_models():
    client = _groq_client()
    models = await asyncio.to_thread(client.models.list)
    return {"models": sorted(m.id for m in models.data)}


@app.websocket("/ws/{symbol}/{timeframe}")
async def live(ws: WebSocket, symbol: str, timeframe: str, every: float = 5.0):
    """Streams a full snapshot first, then updates whenever the last candle or any overlay changes."""
    await ws.accept()
    every = max(3.0, min(every, 60.0))
    last_hash = None
    try:
        first = True
        while True:
            try:
                res = await asyncio.to_thread(run_analysis, symbol, timeframe, 600)
            except DataError as e:
                await ws.send_json({"type": "error", "message": str(e)})
                await asyncio.sleep(every)
                continue
            res.pop("_summary", None)
            digest = hashlib.md5(json.dumps([res["candles"][-1], res["overlays"], res["setups"]], sort_keys=True).encode()).hexdigest()
            if first:
                await ws.send_json({"type": "snapshot", **res})
                first = False
            elif digest != last_hash:
                await ws.send_json({"type": "update", "candle": res["candles"][-1], "price": res["price"],
                                    "bias": res["bias"], "overlays": res["overlays"], "setups": res["setups"]})
            last_hash = digest
            await asyncio.sleep(every)
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
