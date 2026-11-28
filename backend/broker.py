"""
Broker adapters.

  MT5Broker   — real MetaTrader 5 via the official `MetaTrader5` package
                (Windows only; the MT5 terminal must be installed & running).
  PaperBroker — built-in simulator with synthetic prices so the platform runs
                anywhere (Mac/Linux) for UI testing and strategy rehearsal.

Both expose the same methods, so the app never cares which one is live.
"""
from __future__ import annotations

import math
import random
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240,
              "D1": 1440, "W1": 10080}


class BrokerError(Exception):
    pass


# ======================================================================= MT5

class MT5Broker:
    name = "mt5"

    def __init__(self, symbol_map: dict | None = None, magic: int = 20261118,
                 slippage: int = 20):
        try:
            import MetaTrader5 as mt5  # noqa
        except ImportError as e:
            raise BrokerError("MetaTrader5 package not installed. Run on Windows: "
                              "pip install MetaTrader5") from e
        self.mt5 = mt5
        self.symbol_map = symbol_map or {}
        self.magic = magic
        self.slippage = slippage
        self.lock = threading.RLock()
        self.TF = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
                   "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
                   "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
                   "D1": mt5.TIMEFRAME_D1, "W1": mt5.TIMEFRAME_W1}

    # ---------------------------------------------------------- connection
    def connect(self, login=None, password=None, server=None, path=None) -> dict:
        mt5 = self.mt5
        with self.lock:
            kw = {}
            if path:
                kw["path"] = path
            if login and password and server:
                kw.update(login=int(login), password=str(password), server=str(server))
            if not mt5.initialize(**kw):
                raise BrokerError(f"MT5 initialize failed: {mt5.last_error()}. Is the "
                                  "terminal installed/running and are the login details right?")
            if mt5.account_info() is None:
                raise BrokerError("MT5 is running but no account is logged in.")
            return self.account()

    def disconnect(self):
        with self.lock:
            self.mt5.shutdown()

    def resolve(self, symbol: str) -> str:
        return self.symbol_map.get(symbol, symbol)

    # --------------------------------------------------------------- data
    def account(self) -> dict:
        a = self.mt5.account_info()
        t = self.mt5.terminal_info()
        if a is None:
            raise BrokerError("not connected")
        return {"login": a.login, "name": a.name, "server": a.server,
                "currency": a.currency, "leverage": a.leverage,
                "balance": a.balance, "equity": a.equity, "margin": a.margin,
                "free_margin": a.margin_free, "margin_level": a.margin_level,
                "profit": a.profit,
                "trade_mode": {0: "demo", 1: "contest", 2: "real"}.get(a.trade_mode, "unknown"),
                "algo_trading": bool(t.trade_allowed) if t else False,
                "broker": "mt5"}

    def symbols(self) -> list[str]:
        syms = self.mt5.symbols_get() or []
        visible = [s.name for s in syms if s.visible]
        return visible or [s.name for s in syms[:200]]

    def symbol_info(self, symbol: str) -> dict:
        s = self.resolve(symbol)
        info = self.mt5.symbol_info(s)
        if info is None:
            raise BrokerError(f"symbol {s} not found on this broker (check symbol_map)")
        if not info.visible:
            self.mt5.symbol_select(s, True)
            info = self.mt5.symbol_info(s)
        return {"name": info.name, "digits": info.digits, "point": info.point,
                "tick_size": info.trade_tick_size or info.point,
                "tick_value": info.trade_tick_value, "vol_min": info.volume_min,
                "vol_max": info.volume_max, "vol_step": info.volume_step,
                "stops_level": info.trade_stops_level,
                "contract_size": info.trade_contract_size,
                "description": info.description}

    def tick(self, symbol: str) -> dict:
        s = self.resolve(symbol)
        t = self.mt5.symbol_info_tick(s)
        if t is None:
            self.mt5.symbol_select(s, True)
            t = self.mt5.symbol_info_tick(s)
        if t is None:
            raise BrokerError(f"no price for {s}")
        return {"symbol": symbol, "bid": t.bid, "ask": t.ask, "time": t.time}

    def rates(self, symbol: str, tf: str, n: int = 500) -> pd.DataFrame:
        s = self.resolve(symbol)
        self.mt5.symbol_select(s, True)
        r = self.mt5.copy_rates_from_pos(s, self.TF[tf], 0, n)
        if r is None or len(r) == 0:
            raise BrokerError(f"no bars for {s} {tf}: {self.mt5.last_error()}")
        df = pd.DataFrame(r)
        return df[["time", "open", "high", "low", "close", "tick_volume"]]

    def positions(self) -> list[dict]:
        out = []
        for p in self.mt5.positions_get() or []:
            out.append({"ticket": p.ticket, "symbol": p.symbol,
                        "side": "BUY" if p.type == 0 else "SELL", "volume": p.volume,
                        "open_price": p.price_open, "price": p.price_current,
                        "sl": p.sl, "tp": p.tp, "profit": p.profit, "swap": p.swap,
                        "time": p.time, "magic": p.magic, "comment": p.comment})
        return out

    def history(self, days: int = 30) -> list[dict]:
        end = datetime.now() + timedelta(days=1)
        deals = self.mt5.history_deals_get(end - timedelta(days=days + 1), end) or []
        out = []
        for d in deals:
            if d.entry != 1:  # only closing deals (DEAL_ENTRY_OUT)
                continue
            out.append({"ticket": d.ticket, "position": d.position_id,
                        "symbol": d.symbol, "side": "SELL" if d.type == 1 else "BUY",
                        "volume": d.volume, "price": d.price, "profit": d.profit,
                        "commission": d.commission, "swap": d.swap, "time": d.time,
                        "comment": d.comment})
        return sorted(out, key=lambda x: -x["time"])

    # ------------------------------------------------------------ trading
    def _send(self, req: dict):
        mt5 = self.mt5
        last = None
        for mode in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN):
            req["type_filling"] = mode
            res = mt5.order_send(req)
            last = res
            if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
                return res
            if res is not None and res.retcode != mt5.TRADE_RETCODE_INVALID_FILL:
                break
        if last is None:
            raise BrokerError(f"order_send returned None: {mt5.last_error()}")
        raise BrokerError(f"rejected retcode={last.retcode}: {last.comment}")

    def market_order(self, symbol, side, lots, sl=None, tp=None, comment="nimbus") -> dict:
        mt5 = self.mt5
        s = self.resolve(symbol)
        with self.lock:
            t = mt5.symbol_info_tick(s)
            buy = side == "BUY"
            req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": s, "volume": float(lots),
                   "type": mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL,
                   "price": t.ask if buy else t.bid, "deviation": self.slippage,
                   "magic": self.magic, "comment": comment[:31],
                   "type_time": mt5.ORDER_TIME_GTC}
            if sl:
                req["sl"] = float(sl)
            if tp:
                req["tp"] = float(tp)
            res = self._send(req)
            return {"ticket": res.order, "deal": res.deal, "price": res.price,
                    "volume": res.volume}

    def close_position(self, ticket: int, volume: float | None = None) -> dict:
        mt5 = self.mt5
        with self.lock:
            ps = mt5.positions_get(ticket=int(ticket))
            if not ps:
                raise BrokerError(f"position {ticket} not found")
            p = ps[0]
            t = mt5.symbol_info_tick(p.symbol)
            buy = p.type == 0
            req = {"action": mt5.TRADE_ACTION_DEAL, "position": p.ticket,
                   "symbol": p.symbol, "volume": float(volume or p.volume),
                   "type": mt5.ORDER_TYPE_SELL if buy else mt5.ORDER_TYPE_BUY,
                   "price": t.bid if buy else t.ask, "deviation": self.slippage,
                   "magic": self.magic, "comment": "nimbus close"}
            res = self._send(req)
            return {"closed": p.ticket, "price": res.price}

    def modify_position(self, ticket: int, sl=None, tp=None) -> dict:
        mt5 = self.mt5
        with self.lock:
            ps = mt5.positions_get(ticket=int(ticket))
            if not ps:
                raise BrokerError(f"position {ticket} not found")
            p = ps[0]
            req = {"action": mt5.TRADE_ACTION_SLTP, "position": p.ticket,
                   "symbol": p.symbol, "sl": float(sl if sl is not None else p.sl),
                   "tp": float(tp if tp is not None else p.tp)}
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                raise BrokerError(f"modify failed: {getattr(res, 'comment', mt5.last_error())}")
            return {"ticket": p.ticket, "sl": req["sl"], "tp": req["tp"]}


# ===================================================================== PAPER

PAPER_SPECS = {
    # name: (start price, digits, tick_size, tick_value per lot, contract, daily vol %)
    "XAUUSD": (2650.0, 2, 0.01, 1.0, 100, 1.1),
    "EURUSD": (1.0850, 5, 0.00001, 1.0, 100000, 0.5),
    "GBPUSD": (1.2700, 5, 0.00001, 1.0, 100000, 0.6),
    "USDJPY": (151.50, 3, 0.001, 0.66, 100000, 0.6),
    "AUDUSD": (0.6550, 5, 0.00001, 1.0, 100000, 0.7),
    "USDCAD": (1.3900, 5, 0.00001, 0.72, 100000, 0.45),
    "BTCUSD": (91000.0, 2, 0.01, 0.01, 1, 3.0),
    "NAS100": (20800.0, 2, 0.01, 0.01, 1, 1.4),
    "US30": (43500.0, 2, 0.01, 0.01, 1, 0.9),
}


class PaperBroker:
    """Synthetic market + simulated account. Prices follow a random walk with
    mild trend regimes so the signal engine has something to chew on."""
    name = "paper"

    def __init__(self, balance: float = 10000.0, spread_ticks: int = 20, seed: int = 7):
        self.lock = threading.RLock()
        self.rng = random.Random(seed)
        self.balance = balance
        self.spread_ticks = spread_ticks
        self.prices = {s: v[0] for s, v in PAPER_SPECS.items()}
        self.drift = {s: 0.0 for s in PAPER_SPECS}
        self.last_t = time.time()
        self.pos: dict[int, dict] = {}
        self.closed: list[dict] = []
        self.next_ticket = 100001
        self._hist_cache: dict[tuple, pd.DataFrame] = {}
        self.connected = False

    def connect(self, **_) -> dict:
        self.connected = True
        return self.account()

    def disconnect(self):
        self.connected = False

    def resolve(self, s):
        return s

    # ------------------------------------------------------------- market
    def _step(self):
        now = time.time()
        dt_s = max(0.0, now - self.last_t)
        if dt_s < 0.25:
            return
        self.last_t = now
        for s, spec in PAPER_SPECS.items():
            daily = spec[5] / 100
            sigma = daily * math.sqrt(dt_s / 86400) * 6  # livelier for demo
            if self.rng.random() < 0.01:
                self.drift[s] = self.rng.uniform(-1, 1) * sigma * 0.15
            self.prices[s] *= math.exp(self.rng.gauss(self.drift[s], sigma))
        self._check_stops()

    def _spec(self, s):
        if s not in PAPER_SPECS:
            raise BrokerError(f"paper broker has no symbol {s}")
        return PAPER_SPECS[s]

    def symbols(self):
        return list(PAPER_SPECS)

    def symbol_info(self, symbol):
        p, digits, tick, tv, cs, _ = self._spec(symbol)
        return {"name": symbol, "digits": digits, "point": tick, "tick_size": tick,
                "tick_value": tv, "vol_min": 0.01, "vol_max": 100.0, "vol_step": 0.01,
                "stops_level": 0, "contract_size": cs, "description": f"{symbol} (paper)"}

    def tick(self, symbol):
        with self.lock:
            self._step()
            _, digits, tick, *_ = self._spec(symbol)
            mid = self.prices[symbol]
            half = self.spread_ticks * tick / 2
            return {"symbol": symbol, "bid": round(mid - half, digits),
                    "ask": round(mid + half, digits), "time": int(time.time())}

    def rates(self, symbol, tf, n=500):
        with self.lock:
            self._step()
            _, digits, tick, _, _, vol = self._spec(symbol)
            mins = TF_MINUTES[tf]
            key = (symbol, tf)
            now_bar = int(time.time() // (mins * 60) * mins * 60)
            base = self._hist_cache.get(key)
            if base is None or len(base) < n:
                rng = np.random.default_rng(abs(hash(key)) % (2**32))
                sigma = vol / 100 * math.sqrt(mins / 1440)
                # regime-switching drift so trends exist
                regimes = np.repeat(rng.normal(0, sigma * 0.25, n // 40 + 2), 40)[:n]
                rets = rng.normal(regimes, sigma, n)
                closes = np.exp(np.cumsum(rets[::-1]))[::-1]
                closes = closes / closes[-1]  # anchor last bar to 1.0
                opens = np.concatenate([[closes[0]], closes[:-1]])
                spread = np.abs(rng.normal(0, sigma * 0.6, n))
                highs = np.maximum(opens, closes) * (1 + spread)
                lows = np.minimum(opens, closes) * (1 - spread)
                times = now_bar - np.arange(n)[::-1] * mins * 60
                base = pd.DataFrame({"time": times, "open": opens, "high": highs,
                                     "low": lows, "close": closes,
                                     "tick_volume": rng.integers(100, 5000, n)})
                self._hist_cache[key] = base
            df = base.tail(n).copy()
            # rescale relative history to current live price, roll timestamps
            px = self.prices[symbol]
            for c in ("open", "high", "low", "close"):
                df[c] = (df[c] * px).round(digits)
            df["time"] = now_bar - np.arange(len(df))[::-1] * mins * 60
            df.iloc[-1, df.columns.get_loc("close")] = round(px, digits)
            df.iloc[-1, df.columns.get_loc("high")] = max(df["high"].iloc[-1], px)
            df.iloc[-1, df.columns.get_loc("low")] = min(df["low"].iloc[-1], px)
            return df.reset_index(drop=True)

    # ------------------------------------------------------------ account
    def _pnl(self, p, bid, ask):
        _, _, tick, tv, *_ = self._spec(p["symbol"])
        exit_px = bid if p["side"] == "BUY" else ask
        diff = (exit_px - p["open_price"]) if p["side"] == "BUY" else (p["open_price"] - exit_px)
        return diff / tick * tv * p["volume"], exit_px

    def positions(self):
        with self.lock:
            self._step()
            out = []
            for p in list(self.pos.values()):
                t = self.tick(p["symbol"])
                pnl, px = self._pnl(p, t["bid"], t["ask"])
                out.append({**p, "price": px, "profit": round(pnl, 2), "swap": 0.0})
            return out

    def account(self):
        with self.lock:
            floating = sum(p["profit"] for p in self.positions())
            margin = sum(p["volume"] * 1000 for p in self.pos.values())
            eq = self.balance + floating
            return {"login": 900001, "name": "Paper Trader", "server": "Nimbus-Paper",
                    "currency": "USD", "leverage": 100, "balance": round(self.balance, 2),
                    "equity": round(eq, 2), "margin": margin, "free_margin": round(eq - margin, 2),
                    "margin_level": round(eq / margin * 100, 1) if margin else 0,
                    "profit": round(floating, 2), "trade_mode": "demo",
                    "algo_trading": True, "broker": "paper"}

    def history(self, days=30):
        cutoff = time.time() - days * 86400
        return [d for d in reversed(self.closed) if d["time"] >= cutoff]

    # ------------------------------------------------------------ trading
    def market_order(self, symbol, side, lots, sl=None, tp=None, comment="nimbus"):
        with self.lock:
            t = self.tick(symbol)
            px = t["ask"] if side == "BUY" else t["bid"]
            tk = self.next_ticket
            self.next_ticket += 1
            self.pos[tk] = {"ticket": tk, "symbol": symbol, "side": side,
                            "volume": float(lots), "open_price": px, "sl": sl or 0.0,
                            "tp": tp or 0.0, "time": int(time.time()), "magic": 0,
                            "comment": comment}
            return {"ticket": tk, "deal": tk, "price": px, "volume": float(lots)}

    def close_position(self, ticket, volume=None, reason="manual"):
        with self.lock:
            p = self.pos.get(int(ticket))
            if not p:
                raise BrokerError(f"position {ticket} not found")
            t = self.tick(p["symbol"]) if reason == "manual" else {"bid": p["_hit"], "ask": p["_hit"]}
            vol = min(float(volume or p["volume"]), p["volume"])
            part = {**p, "volume": vol}
            pnl, px = self._pnl(part, t["bid"], t["ask"])
            self.balance += pnl
            self.closed.append({"ticket": p["ticket"], "position": p["ticket"],
                                "symbol": p["symbol"], "side": "SELL" if p["side"] == "BUY" else "BUY",
                                "volume": vol, "price": px, "profit": round(pnl, 2),
                                "commission": 0.0, "swap": 0.0, "time": int(time.time()),
                                "comment": reason})
            p["volume"] = round(p["volume"] - vol, 2)
            if p["volume"] <= 0:
                del self.pos[p["ticket"]]
            return {"closed": p["ticket"], "price": px, "profit": round(pnl, 2)}

    def modify_position(self, ticket, sl=None, tp=None):
        with self.lock:
            p = self.pos.get(int(ticket))
            if not p:
                raise BrokerError(f"position {ticket} not found")
            if sl is not None:
                p["sl"] = float(sl)
            if tp is not None:
                p["tp"] = float(tp)
            return {"ticket": p["ticket"], "sl": p["sl"], "tp": p["tp"]}

    def _check_stops(self):
        for p in list(self.pos.values()):
            _, digits, tick, *_ = self._spec(p["symbol"])
            mid = self.prices[p["symbol"]]
            half = self.spread_ticks * tick / 2
            bid, ask = mid - half, mid + half
            px = bid if p["side"] == "BUY" else ask
            hit = None
            if p["sl"] and ((p["side"] == "BUY" and px <= p["sl"]) or (p["side"] == "SELL" and px >= p["sl"])):
                hit = ("sl", p["sl"])
            elif p["tp"] and ((p["side"] == "BUY" and px >= p["tp"]) or (p["side"] == "SELL" and px <= p["tp"])):
                hit = ("tp", p["tp"])
            if hit:
                p["_hit"] = hit[1]
                self.close_position(p["ticket"], reason=f"[{hit[0]}]")
