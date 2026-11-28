# Nimbus Terminal — self-hosted MT5 trading platform

A private web terminal that connects to **your own MetaTrader 5 terminal** and lets you
scan, generate confluence signals, size by risk, and execute with SL/TP — with
prop-firm-style risk gates in front of every order. Everything runs on your machine;
your MT5 password never leaves it.

## What's inside

| Area | What it does |
|---|---|
| **Signal engine** (`backend/signals.py`) | Scores 0–100 bull vs bear: trend (price/EMA50/EMA200) 30, higher-timeframe trend 20, MACD 12/26/9 20, RSI 14 15, ADX 14 15. Stop = structural swing ±0.25 ATR when it sits 1–3 ATR away, else 1.5 ATR. TP1 = 1R, TP2 = target R (default 2R). **Rejects** setups below min confidence or with an opposing swing pivot inside 1R. |
| **Risk manager** (`backend/risk.py`) | Kill switch · real-account guard (off by default) · daily loss lock anchored to day-start equity · max positions total/per symbol · max trades/day · max risk % per trade · "would a full stop-out breach today's remaining room?" · SL mandatory · min R:R. Lots are rounded **down** so you never over-risk. Closing is never blocked. |
| **Broker adapters** (`backend/broker.py`) | `MT5Broker` (official `MetaTrader5` package, IOC→FOK→RETURN filling fallback, symbol suffix mapping e.g. `XAUUSD → XAUUSD.ai`) and `PaperBroker` (synthetic market, runs on any OS). |
| **Terminal UI** (`frontend/index.html`) | Live account bar + daily-loss meter, watchlist with one-click scan, candlestick chart with EMA50/200 and signal/position lines, signal card, order ticket → review → **Confirm & Execute**, positions (close, ½ close, break-even), history stats, journal, settings, AI analyst chat. |
| **AI analyst** (`backend/analyst.py`) | Set `ANTHROPIC_API_KEY` to have Claude explain the live setup; otherwise a rule-based read. It explains — it never trades. |
| **Journal** | Every signal, order, block, close and settings change is appended to `logs/journal.jsonl`. |

## Run it

### Windows (live MT5) — e.g. your Windows VM
1. Install MT5 from your broker, log in, and enable **Tools → Options → Expert Advisors → Allow algorithmic trading**.
2. Install Python 3.10+ (tick "Add to PATH").
3. Double-click `run_windows.bat` (creates a venv, installs requirements incl. `MetaTrader5`, starts the server).
4. Open the URL it prints (`http://localhost:8765/?token=…`). Choose **MetaTrader 5** → leave login blank to attach to the logged-in terminal → Connect.

### Mac / Linux (paper mode only)
`./run_mac.sh` → open the printed URL → **Paper**. The `MetaTrader5` package is Windows-only.

## Safety defaults (change in Settings)
- Real-money accounts are **blocked** until you tick `allow_real_trading`.
- Risk 0.5% default / 1% max per trade, 4% daily loss lock, 3 open positions, 6 trades/day, min R:R 1.5.
- Server binds to `127.0.0.1` with a random access token. Don't expose it to the internet; if you must reach it remotely, put it behind Cloudflare Tunnel + Access.
- Test on a demo account first.

## API (all need header `x-token`)
`POST /api/connect` · `GET /api/status` · `GET /api/symbols` · `GET /api/rates` · `GET /api/signal?symbol=&tf=` · `POST /api/scan` · `POST /api/order/preview` · `POST /api/order` (needs `confirm:true`) · `GET /api/positions` · `POST /api/positions/{t}/close|modify` · `POST /api/close_all` · `GET /api/history` · `GET /api/journal` · `GET|PUT /api/settings` · `POST /api/analyst` · `WS /ws?token=` (1s account/positions/quotes push).

*Signals are indicator-based heuristics, not predictions. Trading leveraged products carries a high risk of loss.*
