"""
Signal engine — multi-factor confluence model.

Factors (bull points vs bear points, max 100 each side):
  Trend      30  price vs EMA50 vs EMA200 on the signal timeframe
  HTF trend  20  same check on the higher timeframe (e.g. H1 -> H4)
  MACD       20  12/26/9 line vs signal + histogram slope
  RSI        15  14-period Wilder RSI, with overbought/oversold damping
  ADX        15  14-period ADX > 20 awards points to the dominant DI side

Levels:
  SL  = structural (last swing low/high +/- 0.25 ATR) if it sits between
        1.0 and 3.0 ATR from entry, otherwise 1.5 ATR.
  TP1 = 1R (partial / break-even trigger), TP2 = target_rr * R.
  A signal is REJECTED if confidence < min_confidence, or if an opposing
  swing level sits inside 1R (price would hit a wall before paying).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HTF_MAP = {"M1": "M15", "M5": "M30", "M15": "H1", "M30": "H4", "H1": "H4",
           "H4": "D1", "D1": "W1", "W1": "W1"}


# ------------------------------------------------------------- indicators

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(close: pd.Series, f=12, s=26, sig=9):
    line = ema(close, f) - ema(close, s)
    signal = ema(line, sig)
    return line, signal, line - signal


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                      (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14):
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema50"] = ema(df["close"], 50)
    df["ema200"] = ema(df["close"], 200)
    df["rsi"] = rsi(df["close"])
    df["macd"], df["macd_signal"], df["macd_hist"] = macd(df["close"])
    df["atr"] = atr(df)
    df["adx"], df["pdi"], df["mdi"] = adx(df)
    return df


# ------------------------------------------------------------------ model

def _trend_points(row) -> tuple[float, float, str]:
    c, e50, e200 = row["close"], row["ema50"], row["ema200"]
    if c > e50 > e200:
        return 1.0, 0.0, "Strong uptrend (price > EMA50 > EMA200)"
    if c < e50 < e200:
        return 0.0, 1.0, "Strong downtrend (price < EMA50 < EMA200)"
    if c > e200:
        return 0.5, 0.0, "Above EMA200 but below/near EMA50 (pullback in uptrend)"
    if c < e200:
        return 0.0, 0.5, "Below EMA200 but above/near EMA50 (rally in downtrend)"
    return 0.0, 0.0, "Flat"


def score(df: pd.DataFrame, htf: pd.DataFrame | None) -> dict:
    r = df.iloc[-1]
    prev = df.iloc[-2]
    bull = bear = 0.0
    notes = []

    # Trend 30
    b, s, note = _trend_points(r)
    bull += 30 * b; bear += 30 * s; notes.append(note)

    # HTF 20
    htf_bias = "n/a"
    if htf is not None and len(htf) > 60:
        hb, hs, hnote = _trend_points(htf.iloc[-1])
        bull += 20 * hb; bear += 20 * hs
        htf_bias = "bullish" if hb > hs else "bearish" if hs > hb else "neutral"
        notes.append(f"Higher timeframe: {hnote.lower()}")

    # MACD 20
    rising = r["macd_hist"] > prev["macd_hist"]
    if r["macd"] > r["macd_signal"]:
        bull += 20 if rising else 12
        notes.append("MACD above signal" + (", histogram expanding" if rising else ", momentum fading"))
    else:
        bear += 20 if not rising else 12
        notes.append("MACD below signal" + (", histogram expanding down" if not rising else ", selling fading"))

    # RSI 15
    v = r["rsi"]
    if 50 <= v < 70:
        bull += 15
    elif v >= 70:
        bull += 5; notes.append(f"RSI {v:.0f} overbought — chasing risk")
    elif 30 < v < 50:
        bear += 15
    else:
        bear += 5; notes.append(f"RSI {v:.0f} oversold — chasing risk")

    # ADX 15
    if r["adx"] >= 20:
        if r["pdi"] > r["mdi"]:
            bull += 15
        else:
            bear += 15
        notes.append(f"ADX {r['adx']:.0f}: trending market")
    else:
        notes.append(f"ADX {r['adx']:.0f}: weak trend / ranging — lower reliability")

    direction = "BUY" if bull >= bear else "SELL"
    conf = round(max(bull, bear))
    return {"direction": direction, "confidence": conf, "bull": round(bull),
            "bear": round(bear), "htf_bias": htf_bias, "notes": notes}


def levels(df: pd.DataFrame, direction: str, price: float, target_rr: float,
           swing_lookback: int = 12, wall_lookback: int = 60) -> dict:
    a = float(df["atr"].iloc[-1])
    recent = df.iloc[-swing_lookback - 1:-1]
    wall_zone = df.iloc[-wall_lookback - 1:-1]
    buy = direction == "BUY"

    if buy:
        structural = float(recent["low"].min()) - 0.25 * a
        dist = price - structural
    else:
        structural = float(recent["high"].max()) + 0.25 * a
        dist = structural - price

    if a > 0 and 1.0 * a <= dist <= 3.0 * a:
        sl, sl_type = structural, "structure"
    else:
        sl = price - 1.5 * a if buy else price + 1.5 * a
        sl_type = "atr"
    risk = abs(price - sl)
    tp1 = price + risk if buy else price - risk
    tp2 = price + target_rr * risk if buy else price - target_rr * risk

    # Opposing wall: nearest confirmed swing pivot (3 bars each side) above
    # (buy) / below (sell). Levels within 0.3 ATR of price are treated as
    # already being tested/broken and skipped.
    h, l = wall_zone["high"].values, wall_zone["low"].values
    k = 3
    piv_hi = [h[i] for i in range(k, len(h) - k) if h[i] == max(h[i - k:i + k + 1])]
    piv_lo = [l[i] for i in range(k, len(l) - k) if l[i] == min(l[i - k:i + k + 1])]
    if buy:
        cands = [x for x in piv_hi if x > price + 0.3 * a]
        wall = float(min(cands)) if cands else None
        wall_r = (wall - price) / risk if wall and risk else None
    else:
        cands = [x for x in piv_lo if x < price - 0.3 * a]
        wall = float(max(cands)) if cands else None
        wall_r = (price - wall) / risk if wall and risk else None

    return {"entry": price, "sl": sl, "tp1": tp1, "tp2": tp2, "risk_dist": risk,
            "atr": a, "sl_type": sl_type, "wall": wall,
            "wall_r": round(wall_r, 2) if wall_r is not None else None}


def generate(df: pd.DataFrame, htf: pd.DataFrame | None, price: float,
             cfg: dict) -> dict:
    if len(df) < 210:
        return {"ok": False, "error": "not enough bars (need 210+)"}
    df = enrich(df)
    htf = enrich(htf) if htf is not None and len(htf) > 60 else None
    sc = score(df, htf)
    lv = levels(df, sc["direction"], price, float(cfg.get("target_rr", 2.0)))
    r = df.iloc[-1]

    reasons = []
    if sc["confidence"] < float(cfg.get("min_confidence", 60)):
        reasons.append(f"confidence {sc['confidence']}% below minimum {cfg.get('min_confidence', 60)}%")
    if lv["wall_r"] is not None and lv["wall_r"] < 1.0:
        side = "resistance" if sc["direction"] == "BUY" else "support"
        reasons.append(f"{side} at {lv['wall']:.5g} sits only {lv['wall_r']}R away")
    if lv["risk_dist"] <= 0:
        reasons.append("invalid stop distance")

    atr_pct = lv["atr"] / price * 100 if price else 0
    vol = "high" if atr_pct > 1.0 else "normal" if atr_pct > 0.25 else "low"
    strength = "Strong" if sc["confidence"] >= 75 else "Moderate" if sc["confidence"] >= 60 else "Weak"

    return {
        "ok": True,
        **sc,
        "strength": strength,
        "tradeable": not reasons,
        "rejected_reasons": reasons,
        "levels": lv,
        "indicators": {
            "rsi": round(float(r["rsi"]), 2), "macd": float(r["macd"]),
            "macd_signal": float(r["macd_signal"]), "macd_hist": float(r["macd_hist"]),
            "ema50": float(r["ema50"]), "ema200": float(r["ema200"]),
            "atr": float(r["atr"]), "atr_pct": round(atr_pct, 3), "volatility": vol,
            "adx": round(float(r["adx"]), 1), "pdi": round(float(r["pdi"]), 1),
            "mdi": round(float(r["mdi"]), 1),
        },
        "series": {  # for chart overlays
            "ema50": [[int(t), float(v)] for t, v in zip(df["time"].tail(300), df["ema50"].tail(300))],
            "ema200": [[int(t), float(v)] for t, v in zip(df["time"].tail(300), df["ema200"].tail(300))],
        },
    }
