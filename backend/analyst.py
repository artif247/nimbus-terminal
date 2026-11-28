"""
AI analyst. If ANTHROPIC_API_KEY is set, questions go to Claude with the live
signal snapshot as context; otherwise a rule-based write-up is returned.
The analyst NEVER places trades — it only explains.
"""
from __future__ import annotations

import json
import os
import urllib.request

MODEL = os.environ.get("NIMBUS_AI_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You are a concise trading analyst inside a MetaTrader 5 terminal. You get a JSON "
    "snapshot of indicators, a confluence score and proposed levels. Explain what the "
    "data shows, the main risks, and what would invalidate the idea. Distinguish "
    "observation from prediction. Never promise outcomes. Keep it under 180 words, "
    "plain language, short bullet points allowed."
)


def _fmt(x, d=5):
    try:
        return f"{float(x):.{d}g}"
    except Exception:
        return str(x)


def rule_based(symbol: str, tf: str, sig: dict) -> str:
    if not sig.get("ok"):
        return f"No analysis available: {sig.get('error')}"
    i, lv = sig["indicators"], sig["levels"]
    lines = [f"**{symbol} {tf} — {sig['strength']} {sig['direction']} bias "
             f"({sig['confidence']}% confluence; bull {sig['bull']} / bear {sig['bear']})**", ""]
    lines += [f"• {n}" for n in sig["notes"]]
    lines.append(f"• Volatility {i['volatility']} (ATR {_fmt(i['atr'])}, {i['atr_pct']}% of price)")
    lines.append("")
    lines.append(f"Plan: entry ~{_fmt(lv['entry'], 6)}, stop {_fmt(lv['sl'], 6)} ({lv['sl_type']}), "
                 f"TP1 {_fmt(lv['tp1'], 6)} (1R), TP2 {_fmt(lv['tp2'], 6)}.")
    if lv.get("wall"):
        lines.append(f"Nearest opposing level {_fmt(lv['wall'], 6)} at {lv['wall_r']}R.")
    if sig["rejected_reasons"]:
        lines.append("")
        lines.append("⚠ Not tradeable right now: " + "; ".join(sig["rejected_reasons"]) + ".")
    else:
        lines.append("Invalidation: a close beyond the stop level, or MACD crossing against the trade.")
    return "\n".join(lines)


def ask(symbol: str, tf: str, sig: dict, question: str, history: list | None = None) -> dict:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"source": "rules", "text": rule_based(symbol, tf, sig)}
    snap = {k: v for k, v in sig.items() if k != "series"}
    msgs = list(history or [])[-8:]
    msgs.append({"role": "user", "content":
                 f"Symbol {symbol}, timeframe {tf}. Snapshot:\n{json.dumps(snap, default=str)}\n\n"
                 f"Question: {question or 'Give me your read on this setup.'}"})
    body = json.dumps({"model": MODEL, "max_tokens": 600, "system": SYSTEM,
                       "messages": msgs}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body,
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                          "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            data = json.loads(r.read())
        text = "".join(b.get("text", "") for b in data.get("content", []))
        return {"source": "claude", "text": text}
    except Exception as e:  # fall back gracefully
        return {"source": "rules", "text": rule_based(symbol, tf, sig) + f"\n\n(AI unavailable: {e})"}
