"""FastAPI Backend for Crypto Trend + Momentum Paper Trading Bot & Backtester."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .fortran_predictor import ask_supernova_ai, fortran_predict
from .market_data import FOREX_SYMBOLS, SUPPORTED_INTERVALS, SUPPORTED_SYMBOLS, fetch_ohlcv, fetch_tickers
from .market_intel import get_market_intel
from .ml_trainer import (
    RESEARCH_CITATIONS,
    load_supernova_model,
    predict_latest_meta_signal,
    train_supernova_model,
)
from .paper_broker import PaperTradingEngine
from .strategy import StrategyConfig, compute_indicators, evaluate_latest_signal, run_backtest

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

engine = PaperTradingEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not engine.state.get("killSwitchTriggered"):
        try:
            await engine.start_bot()
        except Exception:
            pass
    yield
    if engine._task and not engine._task.done():
        engine._task.cancel()


app = FastAPI(
    title="Supernova Quant",
    description="Systematic Crypto Paper Trading Bot, Historical Backtester & AFML/Carver ML Engine",
    version="1.1.0",
    lifespan=lifespan,
)


class BacktestRequest(BaseModel):
    symbol: str = "BTCUSDT"
    interval: str = "15m"
    limit: int = Field(default=320, ge=80, le=1000)
    initial_capital: float = Field(default=10_000.0, ge=100.0, le=1_000_000.0)
    ema_fast: int = Field(default=9, ge=3, le=50)
    ema_slow: int = Field(default=21, ge=8, le=120)
    ema_trend: int = Field(default=50, ge=20, le=250)
    rsi_buy_min: float = Field(default=48.0, ge=25.0, le=65.0)
    rsi_buy_max: float = Field(default=68.0, ge=50.0, le=85.0)
    atr_sl_mult: float = Field(default=1.8, ge=0.5, le=6.0)
    atr_tp_mult: float = Field(default=3.2, ge=1.0, le=10.0)
    trailing_stop: bool = True
    allow_short: bool = True
    risk_per_trade_pct: float = Field(default=2.0, ge=0.25, le=10.0)
    max_position_pct: float = Field(default=25.0, ge=5.0, le=80.0)


class ManualOrderRequest(BaseModel):
    action: str  # "BUY" | "SHORT" | "CLOSE"
    symbol: str = "BTCUSDT"
    usdt_amount: float | None = None


class ResetRequest(BaseModel):
    initial_balance: float = Field(default=10_000.0, ge=100.0, le=1_000_000.0)


class TrainRequest(BaseModel):
    symbol: str = "BTCUSDT"
    interval: str = "15m"
    limit: int = Field(default=500, ge=200, le=1000)
    pt_mult: float = Field(default=2.2, ge=0.8, le=6.0)
    sl_mult: float = Field(default=1.5, ge=0.5, le=5.0)
    horizon: int = Field(default=16, ge=4, le=48)
    l2_reg: float = Field(default=1.5, ge=0.05, le=20.0)
    prob_threshold: float = Field(default=0.54, ge=0.45, le=0.80)


@app.get("/api/health")
async def api_health() -> dict:
    model = load_supernova_model()
    return {
        "ok": True,
        "project": "Supernova Quant",
        "mode": "PAPER_SIMULATOR",
        "symbols": SUPPORTED_SYMBOLS,
        "intervals": SUPPORTED_INTERVALS,
        "botRunning": engine.state["botRunning"],
        "mlModelTrained": model is not None,
    }


@app.get("/api/market/tickers")
async def api_tickers() -> dict:
    tickers = await fetch_tickers()
    return {"ok": True, "tickers": tickers}


@app.get("/api/market/candles")
async def api_candles(
    symbol: str = Query(default="BTCUSDT"),
    interval: str = Query(default="15m"),
    limit: int = Query(default=160, ge=60, le=500),
) -> dict:
    try:
        df, source = await fetch_ohlcv(symbol, interval, limit=limit)
        cfg = engine.strategy_config()
        enriched = compute_indicators(df, cfg)
        signal = evaluate_latest_signal(df, cfg)
        meta = predict_latest_meta_signal(df)
        candles = [
            {
                "timestamp": int(r["timestamp"]),
                "open": round(float(r["open"]), 6),
                "high": round(float(r["high"]), 6),
                "low": round(float(r["low"]), 6),
                "close": round(float(r["close"]), 6),
                "volume": round(float(r["volume"]), 4),
                "emaFast": round(float(r["ema_fast"]), 6),
                "emaSlow": round(float(r["ema_slow"]), 6),
                "emaTrend": round(float(r["ema_trend"]), 6),
                "rsi": round(float(r["rsi"]), 2),
                "atr": round(float(r["atr"]), 6),
                "buySignal": bool(r["buy_signal"]),
                "sellSignal": bool(r["sell_signal"]),
                "shortSignal": bool(r["short_signal"]),
            }
            for _, r in enriched.tail(limit).iterrows()
        ]
        return {
            "ok": True,
            "symbol": symbol.upper(),
            "interval": interval,
            "source": source,
            "signal": signal,
            "meta": meta,
            "candles": candles,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/backtest")
async def api_backtest(req: BacktestRequest) -> dict:
    if req.ema_fast >= req.ema_slow:
        raise HTTPException(status_code=400, detail="EMA Fast must be smaller than EMA Slow.")
    try:
        df, source = await fetch_ohlcv(req.symbol, req.interval, limit=req.limit)
        cfg = StrategyConfig(
            ema_fast=req.ema_fast,
            ema_slow=req.ema_slow,
            ema_trend=req.ema_trend,
            rsi_buy_min=req.rsi_buy_min,
            rsi_buy_max=req.rsi_buy_max,
            atr_sl_mult=req.atr_sl_mult,
            atr_tp_mult=req.atr_tp_mult,
            trailing_stop=req.trailing_stop,
            allow_short=req.allow_short,
            risk_per_trade_pct=req.risk_per_trade_pct,
            max_position_pct=req.max_position_pct,
        )
        result = run_backtest(df, cfg, initial_capital=req.initial_capital)
        return {"ok": True, "symbol": req.symbol.upper(), "interval": req.interval, "source": source, "result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/paper/state")
async def api_paper_state() -> dict:
    return {"ok": True, "state": engine.snapshot()}


@app.post("/api/paper/config")
async def api_paper_config(updates: dict[str, Any]) -> dict:
    try:
        return {"ok": True, "state": await engine.update_config(updates)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/bot/start")
async def api_bot_start() -> dict:
    try:
        return {"ok": True, "state": await engine.start_bot()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/bot/stop")
async def api_bot_stop() -> dict:
    return {"ok": True, "state": await engine.stop_bot()}


@app.post("/api/paper/tick")
async def api_bot_tick() -> dict:
    try:
        return {"ok": True, "state": await engine.tick_once()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/order")
async def api_manual_order(req: ManualOrderRequest) -> dict:
    try:
        res = await engine.manual_order(req.action, req.symbol, usdt_amount=req.usdt_amount)
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/reset")
async def api_reset(req: ResetRequest) -> dict:
    return {"ok": True, "state": await engine.reset_account(req.initial_balance)}


@app.get("/api/ml/status")
async def api_ml_status() -> dict:
    return {"ok": True, "model": load_supernova_model(), "references": RESEARCH_CITATIONS}


@app.post("/api/ml/train")
async def api_ml_train(req: TrainRequest) -> dict:
    try:
        df, source = await fetch_ohlcv(req.symbol, req.interval, limit=req.limit)
        artifact = train_supernova_model(
            df,
            symbol=req.symbol,
            interval=req.interval,
            source=source,
            pt_mult=req.pt_mult,
            sl_mult=req.sl_mult,
            horizon=req.horizon,
            l2_reg=req.l2_reg,
            prob_threshold=req.prob_threshold,
        )
        v = artifact.get("validation", {})
        engine.log_external_event(
            "ML",
            f"Trained Supernova ML on {req.symbol.upper()} ({req.interval}) · "
            f"{artifact.get('samples')} samples · OOS Acc {v.get('oosAccuracyPct')}% · p={v.get('permutationPValue')}",
        )
        return {"ok": True, "model": artifact}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class FortranPredictRequest(BaseModel):
    symbol: str = "BTCUSDT"
    interval: str = "15m"
    limit: int = Field(default=60, ge=10, le=500)
    horizon: int = Field(default=5, ge=1, le=30)
    alpha: float = Field(default=0.45, ge=0.05, le=0.95)
    stake_usdt: float = Field(default=1000.0, ge=10.0, le=1_000_000.0)
    ask_ai: bool = False


@app.post("/api/fortran/predict")
async def api_fortran_predict(req: FortranPredictRequest) -> dict:
    try:
        df, source = await fetch_ohlcv(req.symbol.upper(), req.interval, limit=req.limit)
        closes = [float(x) for x in df["close"].tolist()]
        highs = [float(x) for x in df["high"].tolist()]
        lows = [float(x) for x in df["low"].tolist()]
        result = fortran_predict(
            closes,
            horizon=req.horizon,
            alpha=req.alpha,
            highs=highs,
            lows=lows,
            stake_usdt=req.stake_usdt,
        )
        result["symbol"] = req.symbol.upper()
        result["interval"] = req.interval
        result["source"] = source
        if req.ask_ai:
            try:
                result["aiAnalysis"] = ask_supernova_ai(result["formattedReport"], req.symbol.upper(), req.interval)
            except Exception as ai_exc:
                result["aiAnalysis"] = f"Supernova AI unavailable: {ai_exc}"
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/fortran/scan-all")
async def api_fortran_scan_all(req: FortranPredictRequest) -> dict:
    results: list[dict[str, Any]] = []
    for sym in SUPPORTED_SYMBOLS:
        try:
            df, source = await fetch_ohlcv(sym, req.interval, limit=req.limit)
            closes = [float(x) for x in df["close"].tolist()]
            highs = [float(x) for x in df["high"].tolist()]
            lows = [float(x) for x in df["low"].tolist()]
            r = fortran_predict(
                closes,
                horizon=req.horizon,
                alpha=req.alpha,
                highs=highs,
                lows=lows,
                stake_usdt=req.stake_usdt,
            )
            best_ev = max(r["long"]["expectedProfitUsdt"], r["short"]["expectedProfitUsdt"])
            results.append({
                "symbol": sym,
                "source": source,
                "lastValue": r["lastValue"],
                "winner": r["winner"],
                "r2": r["r2"],
                "pctChange": r["pctChange"],
                "longEvUsdt": r["long"]["expectedProfitUsdt"],
                "shortEvUsdt": r["short"]["expectedProfitUsdt"],
                "longWinPct": r["long"]["winProbPct"],
                "shortWinPct": r["short"]["winProbPct"],
                "bestEvUsdt": best_ev,
            })
        except Exception:
            pass
    results.sort(key=lambda x: x["bestEvUsdt"], reverse=True)
    return {"ok": True, "interval": req.interval, "stakeUsdt": req.stake_usdt, "markets": results}


@app.post("/api/fortran/scan-forex")
async def api_fortran_scan_forex(req: FortranPredictRequest) -> dict:
    results: list[dict[str, Any]] = []
    for sym in FOREX_SYMBOLS:
        try:
            df, source = await fetch_ohlcv(sym, req.interval, limit=req.limit)
            closes = [float(x) for x in df["close"].tolist()]
            highs = [float(x) for x in df["high"].tolist()]
            lows = [float(x) for x in df["low"].tolist()]
            r = fortran_predict(
                closes,
                horizon=req.horizon,
                alpha=req.alpha,
                highs=highs,
                lows=lows,
                stake_usdt=req.stake_usdt,
                round_trip_cost_pct=0.04,
            )
            best_ev = max(r["long"]["expectedProfitUsdt"], r["short"]["expectedProfitUsdt"])
            results.append({
                "symbol": sym,
                "source": source,
                "lastValue": r["lastValue"],
                "winner": r["winner"],
                "r2": r["r2"],
                "pctChange": r["pctChange"],
                "longEvUsdt": r["long"]["expectedProfitUsdt"],
                "shortEvUsdt": r["short"]["expectedProfitUsdt"],
                "longWinPct": r["long"]["winProbPct"],
                "shortWinPct": r["short"]["winProbPct"],
                "bestEvUsdt": best_ev,
            })
        except Exception:
            pass
    results.sort(key=lambda x: x["bestEvUsdt"], reverse=True)
    return {"ok": True, "interval": req.interval, "stakeUsdt": req.stake_usdt, "markets": results}


@app.get("/api/references")
async def api_references() -> dict:
    return {"ok": True, "project": "Supernova Quant", "references": RESEARCH_CITATIONS}


@app.get("/api/intel")
async def api_intel() -> dict:
    intel = await get_market_intel(force_refresh=False)
    return {"ok": True, "intel": intel}


@app.post("/api/intel/refresh")
async def api_intel_refresh() -> dict:
    intel = await get_market_intel(force_refresh=True)
    return {"ok": True, "intel": intel}


@app.get("/api/history/trades")
async def api_history_trades(limit: int = Query(default=1000, ge=10, le=10000)) -> dict:
    return {"ok": True, **engine.permanent_trades(limit=limit)}


@app.get("/api/history/activity")
async def api_history_activity(limit: int = Query(default=1000, ge=10, le=10000)) -> dict:
    return {"ok": True, **engine.permanent_activity(limit=limit)}


@app.get("/api/history/trades.csv")
async def api_history_trades_csv() -> PlainTextResponse:
    return PlainTextResponse(
        content=engine.export_trades_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="supernova_quant_trades_archive.csv"'},
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
