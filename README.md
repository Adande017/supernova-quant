# Supernova Quant

**Supernova Quant** is a standalone Python (FastAPI + Pandas + NumPy) systematic crypto paper-trading bot, historical backtester, and quantitative machine learning engine with an interactive dark-mode Web Dashboard.

> **Paper Simulator First:** Uses real live public exchange prices (Binance → Bybit → Kraken automatic failover, zero API keys required) with a virtual **\$10,000 USDT** balance and a **Max Daily Drawdown Kill-Switch**. No real funds are at risk.

## Quantitative Foundations & Reference Library
Supernova Quant translates core institutional methodologies from the [Research Library](references/RESEARCH_LIBRARY.md) directly into code:

- **Robert Carver — *Systematic Trading*** ([Reading Notes](https://github.com/leoncuhk/awesome-quant-ai/blob/main/book%2FSystematic%20Trading%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems.md)): Multi-speed volatility-standardized **EWMAC** (`8/32`, `16/64`, `32/128`) forecasts scaled to `[-20, +20]` with Forecast Diversification Multiplier (`FDM`) and **Volatility Targeting**.
- **Marcos M. López de Prado — *Advances in Financial Machine Learning***: **Triple-Barrier Labeling** (Profit-Take, Stop-Loss, Vertical Time barrier), **Meta-Labeling** probabilistic trade filter, and **Purged & Embargoed Walk-Forward Cross-Validation**.
- **David Aronson & Timothy Masters — *Statistically Sound Machine Learning for Algorithmic Trading***: Strict in-fold standardization (zero lookahead bias) + **200-trial Monte Carlo Permutation p-value** significance test.
- **Antti Ilmanen — *Expected Returns*** & **Paul Wilmott — *Quantitative Finance***: Multi-factor blending (Trend Momentum + Mean-Reversion Z-Score + Volatility Regime) and volatility-capped risk sizing.
- **Puneet Kanwar & Anjana Gupta — *Python For Trading On Technical***: Vectorized EMA, Wilder's RSI, Wilder's ATR, Bollinger Z-Score, and backtest analytics.
- **MIT COLT 1988** & **Political Economy and Public Finance**: Strong L2 regularization to prevent overfitting and macro-regime drawdown protection via Kill-Switch.

## Quick Start (Windows PowerShell)

```powershell
cd C:\Users\USER\Documents\supernova-quant
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/** in your browser.

## API Endpoints
- `GET /api/health` — System health & ML model status
- `GET /api/market/tickers` — Live 24h tickers (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`, `XRPUSDT`, `DOGEUSDT`)
- `GET /api/market/candles?symbol=BTCUSDT&interval=15m&limit=140` — OHLCV + EMA/RSI/ATR + live Carver/AFML Meta-Signal
- `POST /api/ml/train` — Train Supernova Quant ML model (Triple-Barrier + Purged CV + Permutation test) & save `models/supernova_model.json`
- `GET /api/ml/status` — Current trained ML model metrics, feature weights, and citations
- `GET /api/references` — Research Library catalog
- `POST /api/backtest` — Historical backtest with fees, slippage, equity curve, Sharpe, and drawdown
- `GET /api/paper/state` / `POST /api/paper/config` / `POST /api/paper/bot/start` / `POST /api/paper/bot/stop` / `POST /api/paper/tick` / `POST /api/paper/order` / `POST /api/paper/reset`
