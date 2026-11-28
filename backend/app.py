"""
Nimbus Terminal — FastAPI server.

Run:  python -m backend.app        (from the nimbus-terminal folder)
Then open the URL it prints (includes your access token).
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import analyst, signals
from .broker import BrokerError, MT5Broker, PaperBroker
from .risk import DEFAULTS, RiskManager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "config.json")
LOG_DIR = os.path.join(ROOT, "logs")
JOURNAL = os.path.join(LOG_DIR, "journal.jsonl")
os.makedirs(LOG_DIR, exist_ok=True)


def load_cfg() -> dict:
    if not os.path.exists(CFG_PATH):
        shutil.copy(os.path.join(ROOT, "config.example.json"), CFG_PATH)
    with open(CFG_PATH) as f:
        cfg = json.load(f)
    if not cfg.get("api_token"):
        cfg["api_token"] = secrets.token_urlsafe(24)
        save_cfg(cfg)
    return cfg


def save_cfg(cfg: dict):
    with open(CFG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


CFG = load_cfg()
STATE = {"broker": None, "risk": RiskManager(CFG.get("risk", {}), os.path.join(LOG_DIR, "risk_state.json"))}

app = FastAPI(title="Nimbus Terminal")


def journal(event: str, **data):
    with open(JOURNAL, "a") as f:
        f.write(json.dumps({"t": int(time.time()), "event": event, **data}, default=str) + "\n")


# ------------------------------------------------------------------ auth
@app.middleware("http")
async def auth(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        tok = request.headers.get("x-token") or request.query_params.get("token")
        if tok != CFG["api_token"]:
            return JSONResponse({"detail": "bad or missing token"}, status_code=401)
    return await call_next(request)


def B():
    b = STATE["broker"]
    if b is None:
        raise HTTPException(409, "Not connected. Connect a paper or MT5 account first.")
    return b


def guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except BrokerError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "frontend", "index.html"))


@app.get("/vendor/{name}")
def vendor(name: str):
    path = os.path.join(ROOT, "frontend", "vendor", os.path.basename(name))
    if not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path)


# --------------------------------------------------------- connection
class ConnectReq(BaseModel):
    mode: str = "paper"          # paper | mt5
    login: Optional[str] = None
    password: Optional[str] = None
    server: Optional[str] = None
    path: Optional[str] = None
    paper_balance: float = 10000


@app.post("/api/connect")
def connect(r: ConnectReq):
    if STATE["broker"]:
        try:
            STATE["broker"].disconnect()
        except Exception:
            pass
    if r.mode == "mt5":
        b = guard(MT5Broker, CFG.get("symbol_map", {}), CFG.get("magic", 20261118),
                  CFG.get("slippage_points", 20))
        acc = guard(b.connect, r.login, r.password, r.server, r.path or CFG.get("mt5_terminal_path"))
    else:
        b = PaperBroker(balance=r.paper_balance)
        acc = b.connect()
    STATE["broker"] = b
    journal("connect", mode=r.mode, login=acc.get("login"), server=acc.get("server"))
    # password is used once for initialize() and never stored
    return {"ok": True, "account": acc}


@app.post("/api/disconnect")
def disconnect():
    if STATE["broker"]:
        STATE["broker"].disconnect()
    STATE["broker"] = None
    return {"ok": True}


@app.get("/api/status")
def status():
    b = STATE["broker"]
    if not b:
        return {"connected": False}
    acc = guard(b.account)
    return {"connected": True, "broker": b.name, "account": acc,
            "day": STATE["risk"].day_state(acc), "ai": bool(os.environ.get("ANTHROPIC_API_KEY"))}


# --------------------------------------------------------------- market
@app.get("/api/symbols")
def symbols():
    b = B()
    wl = CFG.get("watchlist") or []
    avail = guard(b.symbols)
    resolved = [s for s in wl if b.resolve(s) in avail or s in avail]
    return {"watchlist": resolved or avail[:12], "all": avail}


@app.get("/api/quote/{symbol}")
def quote(symbol: str):
    return guard(B().tick, symbol)


@app.get("/api/rates")
def rates(symbol: str, tf: str = "H1", n: int = 400):
    df = guard(B().rates, symbol, tf, min(n, 2000))
    return {"bars": df.to_dict(orient="records")}


def build_signal(symbol: str, tf: str) -> dict:
    b = B()
    df = guard(b.rates, symbol, tf, 500)
    htf_name = signals.HTF_MAP.get(tf, "H4")
    try:
        htf = b.rates(symbol, htf_name, 300)
    except BrokerError:
        htf = None
    t = guard(b.tick, symbol)
    info = guard(b.symbol_info, symbol)
    risk: RiskManager = STATE["risk"]
    s0 = signals.generate(df, htf, (t["ask"] + t["bid"]) / 2, risk.cfg)
    if not s0.get("ok"):
        return s0
    entry = t["ask"] if s0["direction"] == "BUY" else t["bid"]
    s = signals.generate(df, htf, entry, risk.cfg)
    acc = guard(b.account)
    lv = s["levels"]
    lots = risk.lots_for_risk(acc["equity"], risk.cfg["default_risk_percent"], lv["risk_dist"], info)
    d = info["digits"]
    for k in ("entry", "sl", "tp1", "tp2"):
        lv[k] = round(lv[k], d)
    s.update({"symbol": symbol, "tf": tf, "htf": htf_name, "digits": d, "time": int(time.time()),
              "suggested_lots": lots, "risk_percent": risk.cfg["default_risk_percent"],
              "risk_money": round(risk.money_at(lv["risk_dist"], lots, info), 2),
              "reward_money": round(risk.money_at(abs(lv["tp2"] - lv["entry"]), lots, info), 2),
              "spread": round(t["ask"] - t["bid"], d)})
    return s


@app.get("/api/signal")
def signal(symbol: str, tf: str = "H1"):
    s = build_signal(symbol, tf)
    journal("signal", symbol=symbol, tf=tf, direction=s.get("direction"),
            confidence=s.get("confidence"), tradeable=s.get("tradeable"))
    return s


class ScanReq(BaseModel):
    symbols: list[str]
    tf: str = "H1"


@app.post("/api/scan")
def scan(r: ScanReq):
    out = []
    for sym in r.symbols[:40]:
        try:
            s = build_signal(sym, r.tf)
            s.pop("series", None)
            out.append({"symbol": sym, "direction": s.get("direction"), "confidence": s.get("confidence"),
                        "tradeable": s.get("tradeable"), "strength": s.get("strength"),
                        "reasons": s.get("rejected_reasons")})
        except HTTPException as e:
            out.append({"symbol": sym, "error": e.detail})
    out.sort(key=lambda x: (not x.get("tradeable", False), -(x.get("confidence") or 0)))
    return {"results": out}


# --------------------------------------------------------------- orders
class OrderReq(BaseModel):
    symbol: str
    side: str                    # BUY | SELL
    lots: Optional[float] = None
    risk_percent: Optional[float] = None
    sl: Optional[float] = None
    tp: Optional[float] = None
    comment: str = "nimbus"
    confirm: bool = False
    signal_confidence: Optional[float] = None


def _prepare(r: OrderReq):
    b = B()
    risk: RiskManager = STATE["risk"]
    side = r.side.upper()
    if side not in ("BUY", "SELL"):
        raise HTTPException(400, "side must be BUY or SELL")
    info = guard(b.symbol_info, r.symbol)
    t = guard(b.tick, r.symbol)
    acc = guard(b.account)
    entry = t["ask"] if side == "BUY" else t["bid"]
    lots = r.lots
    if lots is None:
        rp = min(r.risk_percent or risk.cfg["default_risk_percent"], risk.cfg["max_risk_percent"])
        lots = risk.lots_for_risk(acc["equity"], rp, abs(entry - r.sl) if r.sl else 0, info)
    else:
        lots = risk.normalize_lot(lots, info)
    chk = risk.check(acc, guard(b.positions), r.symbol, side, entry, r.sl, r.tp, lots, info)
    return b, risk, info, acc, side, entry, lots, chk


@app.post("/api/order/preview")
def preview(r: OrderReq):
    _, _, info, acc, side, entry, lots, chk = _prepare(r)
    return {"symbol": info["name"], "side": side, "entry": entry, "lots": lots,
            "sl": r.sl, "tp": r.tp, "account_mode": acc["trade_mode"], **chk}


@app.post("/api/order")
def order(r: OrderReq):
    if not r.confirm:
        raise HTTPException(400, "confirm must be true — preview first, then confirm.")
    b, risk, info, acc, side, entry, lots, chk = _prepare(r)
    if not chk["ok"]:
        journal("order_blocked", symbol=r.symbol, side=side, problems=chk["problems"])
        raise HTTPException(422, {"problems": chk["problems"]})
    d = info["digits"]
    res = guard(b.market_order, r.symbol, side, lots,
                round(r.sl, d) if r.sl else None, round(r.tp, d) if r.tp else None, r.comment)
    risk.record_trade(acc)
    journal("order_filled", symbol=r.symbol, side=side, lots=lots, sl=r.sl, tp=r.tp,
            risk_money=chk["risk_money"], rr=chk["rr"], result=res, mode=acc["trade_mode"])
    return {"ok": True, "result": res, "lots": lots, "risk_money": chk["risk_money"], "rr": chk["rr"]}


@app.get("/api/positions")
def positions():
    return {"positions": guard(B().positions)}


class CloseReq(BaseModel):
    volume: Optional[float] = None


@app.post("/api/positions/{ticket}/close")
def close(ticket: int, r: CloseReq = CloseReq()):
    res = guard(B().close_position, ticket, r.volume)
    journal("close", ticket=ticket, volume=r.volume, result=res)
    return res


class ModifyReq(BaseModel):
    sl: Optional[float] = None
    tp: Optional[float] = None
    breakeven: bool = False


@app.post("/api/positions/{ticket}/modify")
def modify(ticket: int, r: ModifyReq):
    b = B()
    sl = r.sl
    if r.breakeven:
        p = next((p for p in guard(b.positions) if p["ticket"] == ticket), None)
        if not p:
            raise HTTPException(404, "position not found")
        in_profit = (p["price"] > p["open_price"]) if p["side"] == "BUY" else (p["price"] < p["open_price"])
        if not in_profit:
            raise HTTPException(400, "Position is not in profit yet — break-even stop would trigger immediately.")
        sl = p["open_price"]
    res = guard(b.modify_position, ticket, sl, r.tp)
    journal("modify", ticket=ticket, sl=sl, tp=r.tp)
    return res


@app.post("/api/close_all")
def close_all():
    b = B()
    done, errs = [], []
    for p in guard(b.positions):
        try:
            done.append(b.close_position(p["ticket"]))
        except BrokerError as e:
            errs.append({"ticket": p["ticket"], "error": str(e)})
    journal("close_all", closed=len(done), errors=errs)
    return {"closed": done, "errors": errs}


@app.get("/api/history")
def history(days: int = 30):
    h = guard(B().history, days)
    wins = [x for x in h if x["profit"] > 0]
    losses = [x for x in h if x["profit"] < 0]
    gp, gl = sum(x["profit"] for x in wins), -sum(x["profit"] for x in losses)
    return {"deals": h[:300], "stats": {
        "trades": len(h), "net": round(gp - gl, 2), "win_rate": round(len(wins) / len(h) * 100, 1) if h else 0,
        "profit_factor": round(gp / gl, 2) if gl else None,
        "avg_win": round(gp / len(wins), 2) if wins else 0,
        "avg_loss": round(-gl / len(losses), 2) if losses else 0}}


@app.get("/api/journal")
def get_journal(limit: int = 100):
    if not os.path.exists(JOURNAL):
        return {"events": []}
    with open(JOURNAL) as f:
        lines = f.readlines()[-limit:]
    return {"events": [json.loads(x) for x in reversed(lines)]}


# ------------------------------------------------------------- settings
@app.get("/api/settings")
def get_settings():
    return {"risk": STATE["risk"].cfg, "watchlist": CFG.get("watchlist", []),
            "symbol_map": CFG.get("symbol_map", {})}


class SettingsReq(BaseModel):
    risk: Optional[dict] = None
    watchlist: Optional[list[str]] = None
    symbol_map: Optional[dict] = None


@app.put("/api/settings")
def put_settings(r: SettingsReq):
    if r.risk is not None:
        clean = {k: type(DEFAULTS[k])(v) if not isinstance(DEFAULTS[k], bool) else bool(v)
                 for k, v in r.risk.items() if k in DEFAULTS}
        CFG["risk"] = {**CFG.get("risk", {}), **clean}
        STATE["risk"].cfg.update(clean)
    if r.watchlist is not None:
        CFG["watchlist"] = r.watchlist
    if r.symbol_map is not None:
        CFG["symbol_map"] = r.symbol_map
        if STATE["broker"]:
            STATE["broker"].symbol_map = r.symbol_map
    save_cfg(CFG)
    journal("settings", risk=r.risk, watchlist=r.watchlist)
    return get_settings()


# -------------------------------------------------------------- analyst
class AskReq(BaseModel):
    symbol: str
    tf: str = "H1"
    question: str = ""
    history: list = []


@app.post("/api/analyst")
def ask(r: AskReq):
    s = build_signal(r.symbol, r.tf)
    return analyst.ask(r.symbol, r.tf, s, r.question, r.history)


# ------------------------------------------------------------ live push
@app.websocket("/ws")
async def ws(sock: WebSocket):
    if sock.query_params.get("token") != CFG["api_token"]:
        await sock.close(code=4401)
        return
    await sock.accept()
    watch: list[str] = []
    try:
        while True:
            try:
                msg = await asyncio.wait_for(sock.receive_text(), timeout=1.0)
                watch = json.loads(msg).get("watch", watch)[:30]
            except asyncio.TimeoutError:
                pass
            b = STATE["broker"]
            if not b:
                await sock.send_json({"connected": False})
                continue
            try:
                acc = b.account()
                quotes = {}
                for s in watch:
                    try:
                        quotes[s] = b.tick(s)
                    except BrokerError:
                        pass
                await sock.send_json({"connected": True, "account": acc,
                                      "positions": b.positions(), "quotes": quotes,
                                      "day": STATE["risk"].day_state(acc)})
            except BrokerError as e:
                await sock.send_json({"connected": True, "error": str(e)})
    except WebSocketDisconnect:
        return


def main():
    import uvicorn
    host = CFG.get("bind_host", "127.0.0.1")
    port = int(CFG.get("port", 8765))
    print("\n  Nimbus Terminal running →  http://%s:%d/?token=%s\n" % (
        "localhost" if host in ("0.0.0.0", "127.0.0.1") else host, port, CFG["api_token"]))
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
