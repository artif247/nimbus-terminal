"""
Risk manager — every new order passes these gates, in this order:

  1. Kill switch           (manual "stop all new trades")
  2. Real-account guard    (real accounts blocked unless allow_real_trading)
  3. Daily loss lock       (prop-firm style; anchored to day-start equity)
  4. Max total / per-symbol open positions
  5. Max trades per day
  6. Risk % cap per trade  (and max lot cap)
  7. SL mandatory, RR minimum

Closing / reducing positions is NEVER blocked.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta

DEFAULTS = {
    "default_risk_percent": 0.5,
    "max_risk_percent": 1.0,
    "max_lot": 5.0,
    "max_open_positions": 3,
    "max_positions_per_symbol": 1,
    "max_trades_per_day": 6,
    "daily_loss_lock": True,
    "max_daily_loss_percent": 4.0,
    "daily_reset_hour": 0,
    "min_rr": 1.5,
    "target_rr": 2.0,
    "min_confidence": 60,
    "require_sl": True,
    "allow_real_trading": False,
    "kill_switch": False,
}


class RiskManager:
    def __init__(self, cfg: dict, state_path: str):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.state_path = state_path

    # --------------------------------------------------------------- state
    def _load(self) -> dict:
        try:
            with open(self.state_path) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save(self, st: dict):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        with open(self.state_path, "w") as f:
            json.dump(st, f, indent=2)

    def _day(self) -> str:
        h = int(self.cfg["daily_reset_hour"])
        return (datetime.now() - timedelta(hours=h)).strftime("%Y-%m-%d")

    def day_state(self, account: dict) -> dict:
        st = self._load()
        key = f"{account.get('broker')}:{account.get('login')}"
        d = st.get(key)
        if not d or d.get("day") != self._day():
            d = {"day": self._day(), "start_equity": account["equity"],
                 "locked": False, "trades": 0}
            st[key] = d
            self._save(st)
        eq0 = d["start_equity"] or 1
        d["dd_percent"] = round(max(0.0, (eq0 - account["equity"]) / eq0 * 100), 2)
        d["pnl_today"] = round(account["equity"] - eq0, 2)
        d["limit_percent"] = self.cfg["max_daily_loss_percent"]
        return d

    def _update(self, account: dict, **kv):
        st = self._load()
        key = f"{account.get('broker')}:{account.get('login')}"
        st.setdefault(key, {}).update(kv)
        self._save(st)

    def record_trade(self, account: dict):
        d = self.day_state(account)
        self._update(account, trades=d.get("trades", 0) + 1)

    # --------------------------------------------------------------- sizing
    @staticmethod
    def normalize_lot(lot: float, info: dict) -> float:
        step = info["vol_step"] or 0.01
        lot = math.floor(lot / step + 1e-9) * step  # round DOWN: never over-risk
        lot = max(0.0, min(lot, info["vol_max"]))
        return round(lot, 8) if lot >= info["vol_min"] else 0.0

    def lots_for_risk(self, equity: float, risk_pct: float, sl_dist: float,
                      info: dict) -> float:
        if sl_dist <= 0 or not info["tick_value"]:
            return 0.0
        loss_per_lot = sl_dist / info["tick_size"] * info["tick_value"]
        lot = equity * risk_pct / 100 / loss_per_lot
        lot = min(lot, float(self.cfg["max_lot"]))
        return self.normalize_lot(lot, info)

    @staticmethod
    def money_at(dist: float, lots: float, info: dict) -> float:
        return dist / info["tick_size"] * info["tick_value"] * lots

    # ---------------------------------------------------------------- gates
    def check(self, account: dict, positions: list, symbol: str, side: str,
              entry: float, sl: float | None, tp: float | None, lots: float,
              info: dict) -> dict:
        c = self.cfg
        problems, warnings = [], []
        if c["kill_switch"]:
            problems.append("Kill switch is ON — new trades are disabled.")
        if account.get("trade_mode") == "real" and not c["allow_real_trading"]:
            problems.append("This is a REAL account. Enable 'allow_real_trading' in Settings first.")
        if not account.get("algo_trading", True):
            problems.append("Algo trading is disabled in the MT5 terminal (Tools → Options → Expert Advisors).")

        day = self.day_state(account)
        if c["daily_loss_lock"]:
            if day.get("locked"):
                problems.append("Daily loss lock already triggered today.")
            elif day["dd_percent"] >= c["max_daily_loss_percent"]:
                self._update(account, locked=True)
                problems.append(f"Daily drawdown {day['dd_percent']}% ≥ limit {c['max_daily_loss_percent']}% — locked until reset.")

        if len(positions) >= c["max_open_positions"]:
            problems.append(f"Max open positions ({c['max_open_positions']}) reached.")
        if sum(1 for p in positions if p["symbol"] == info["name"]) >= c["max_positions_per_symbol"]:
            problems.append(f"Already holding {c['max_positions_per_symbol']} position(s) on {info['name']}.")
        if day.get("trades", 0) >= c["max_trades_per_day"]:
            problems.append(f"Max trades per day ({c['max_trades_per_day']}) reached.")

        if lots <= 0:
            problems.append("Lot size is zero — stop too wide for your risk, or below broker minimum.")
        if lots > c["max_lot"]:
            problems.append(f"Lots {lots} exceed max_lot {c['max_lot']}.")

        risk_money = reward_money = rr = 0.0
        if sl:
            wrong = (side == "BUY" and sl >= entry) or (side == "SELL" and sl <= entry)
            if wrong:
                problems.append("Stop loss is on the wrong side of entry.")
            dist = abs(entry - sl)
            min_dist = info["stops_level"] * info["point"]
            if dist < min_dist:
                problems.append(f"SL closer than broker minimum ({min_dist}).")
            risk_money = self.money_at(dist, lots, info)
            risk_pct = risk_money / account["equity"] * 100 if account["equity"] else 0
            if risk_pct > c["max_risk_percent"] + 1e-6:
                problems.append(f"Risk {risk_pct:.2f}% exceeds max {c['max_risk_percent']}% per trade.")
            # would this single loss breach the daily limit?
            if c["daily_loss_lock"]:
                room = c["max_daily_loss_percent"] - day["dd_percent"]
                if risk_pct > room:
                    problems.append(f"A full stop-out ({risk_pct:.2f}%) would breach today's remaining loss room ({room:.2f}%).")
            if tp:
                reward_money = self.money_at(abs(tp - entry), lots, info)
                rr = reward_money / risk_money if risk_money else 0
                if rr < c["min_rr"]:
                    problems.append(f"Reward:risk 1:{rr:.2f} below minimum 1:{c['min_rr']}.")
            else:
                warnings.append("No take-profit set.")
        elif c["require_sl"]:
            problems.append("Stop loss is mandatory.")

        return {"ok": not problems, "problems": problems, "warnings": warnings,
                "risk_money": round(risk_money, 2), "reward_money": round(reward_money, 2),
                "rr": round(rr, 2),
                "risk_percent": round(risk_money / account["equity"] * 100, 3) if account["equity"] else 0,
                "day": day}
