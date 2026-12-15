"""Pandas-based Trend + Momentum Strategy (EMA Crossover + RSI Filter + ATR SL/TP) & Backtester."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
import pandas as pd


@dataclass
class StrategyConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50
    rsi_period: int = 14
    rsi_buy_min: float = 48.0
    rsi_buy_max: float = 68.0
    rsi_exit_overbought: float = 76.0
    allow_short: bool = True
    rsi_short_min: float = 32.0
    rsi_short_max: float = 52.0
    rsi_exit_oversold: float = 24.0
    atr_period: int = 14
    atr_sl_mult: float = 1.8
    atr_tp_mult: float = 3.2
    trailing_stop: bool = True
    risk_per_trade_pct: float = 2.0
    max_position_pct: float = 25.0
    fee_pct: float = 0.10
    slippage_pct: float = 0.03


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=cfg.ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=cfg.ema_slow, adjust=False).mean()
    out["ema_trend"] = out["close"].ewm(span=cfg.ema_trend, adjust=False).mean()

    # Wilder's RSI
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / cfg.rsi_period, min_periods=cfg.rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / cfg.rsi_period, min_periods=cfg.rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Wilder's ATR
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / cfg.atr_period, min_periods=cfg.atr_period, adjust=False).mean().bfill()

    # Crossover flags
    prev_fast = out["ema_fast"].shift(1)
    prev_slow = out["ema_slow"].shift(1)
    bullish_cross = (prev_fast <= prev_slow) & (out["ema_fast"] > out["ema_slow"])
    bullish_continuation = (
        (out["ema_fast"] > out["ema_slow"])
        & (out["close"] > out["ema_trend"])
        & (out["rsi"] >= cfg.rsi_buy_min)
        & (out["rsi"] <= cfg.rsi_buy_max)
        & (out["close"] > out["ema_fast"])
        & (out["close"].shift(1) <= prev_fast)
    )
    bearish_cross = (prev_fast >= prev_slow) & (out["ema_fast"] < out["ema_slow"])
    bearish_continuation = (
        (out["ema_fast"] < out["ema_slow"])
        & (out["close"] < out["ema_trend"])
        & (out["rsi"] >= cfg.rsi_short_min)
        & (out["rsi"] <= cfg.rsi_short_max)
        & (out["close"] < out["ema_fast"])
        & (out["close"].shift(1) >= prev_fast)
    )

    out["buy_signal"] = (
        (bullish_cross | bullish_continuation)
        & (out["close"] > out["ema_trend"])
        & (out["rsi"] >= cfg.rsi_buy_min)
        & (out["rsi"] <= cfg.rsi_buy_max)
    )
    out["sell_signal"] = bearish_cross | (out["rsi"] >= cfg.rsi_exit_overbought)
    out["short_signal"] = (
        (bearish_cross | bearish_continuation)
        & (out["close"] < out["ema_trend"])
        & (out["rsi"] >= cfg.rsi_short_min)
        & (out["rsi"] <= cfg.rsi_short_max)
    )
    out["cover_signal"] = bullish_cross | (out["rsi"] <= cfg.rsi_exit_oversold)
    return out


def evaluate_latest_signal(df: pd.DataFrame, cfg: StrategyConfig) -> dict:
    enriched = compute_indicators(df, cfg)
    last = enriched.iloc[-1]
    prev = enriched.iloc[-2] if len(enriched) >= 2 else last

    close = float(last["close"])
    atr = float(last["atr"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    ema_trend = float(last["ema_trend"])
    rsi = float(last["rsi"])

    action = "HOLD"
    reason = "Waiting for clean EMA + RSI momentum alignment."
    if bool(last["buy_signal"]):
        action = "BUY"
        reason = f"Bullish EMA({cfg.ema_fast}/{cfg.ema_slow}) above EMA({cfg.ema_trend}) with healthy RSI {rsi:.1f}."
    elif cfg.allow_short and bool(last["short_signal"]):
        action = "SHORT"
        reason = f"Bearish EMA({cfg.ema_fast}/{cfg.ema_slow}) below EMA({cfg.ema_trend}) with bearish RSI {rsi:.1f}."
    elif bool(last["sell_signal"]):
        action = "SELL"
        reason = f"Bearish EMA cross or overbought RSI ({rsi:.1f} >= {cfg.rsi_exit_overbought})."
    elif bool(last["cover_signal"]):
        action = "COVER"
        reason = f"Bullish EMA cross or oversold RSI ({rsi:.1f} <= {cfg.rsi_exit_oversold})."
    elif ema_fast > ema_slow and close > ema_trend:
        reason = f"Uptrend active (EMA{cfg.ema_fast} > EMA{cfg.ema_slow}), RSI {rsi:.1f}."
    elif ema_fast < ema_slow and close < ema_trend:
        reason = f"Downtrend active (EMA{cfg.ema_fast} < EMA{cfg.ema_slow}), RSI {rsi:.1f}."
    elif ema_fast < ema_slow:
        reason = f"Cooling (EMA{cfg.ema_fast} < EMA{cfg.ema_slow}), waiting for clean trend."

    stop_loss = max(0.0, close - cfg.atr_sl_mult * atr)
    take_profit = close + cfg.atr_tp_mult * atr
    rr_ratio = round((take_profit - close) / max(1e-9, close - stop_loss), 2)

    return {
        "action": action,
        "reason": reason,
        "price": round(close, 6),
        "prevClose": round(float(prev["close"]), 6),
        "emaFast": round(ema_fast, 6),
        "emaSlow": round(ema_slow, 6),
        "emaTrend": round(ema_trend, 6),
        "rsi": round(rsi, 2),
        "atr": round(atr, 6),
        "suggestedStopLoss": round(stop_loss, 6),
        "suggestedTakeProfit": round(take_profit, 6),
        "riskReward": rr_ratio,
        "timestamp": int(last["timestamp"]),
    }


def run_backtest(
    df: pd.DataFrame,
    cfg: StrategyConfig,
    initial_capital: float = 10_000.0,
) -> dict:
    enriched = compute_indicators(df, cfg)
    cash = float(initial_capital)
    side: str | None = None  # "LONG" | "SHORT"
    qty = 0.0
    entry_price = 0.0
    margin_locked = 0.0
    entry_ts = 0
    stop_loss = 0.0
    take_profit = 0.0
    extreme_price = 0.0
    trades: list[dict] = []
    equity_curve: list[dict] = []

    fee_rate = cfg.fee_pct / 100.0
    slip_rate = cfg.slippage_pct / 100.0
    warmup = max(cfg.ema_trend, cfg.atr_period, cfg.rsi_period) + 2

    for idx in range(warmup, len(enriched)):
        row = enriched.iloc[idx]
        ts = int(row["timestamp"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        atr = float(row["atr"])

        # Manage open position (LONG or SHORT)
        if qty > 0.0 and side == "LONG":
            if high > extreme_price:
                extreme_price = high
                if cfg.trailing_stop:
                    trailed = extreme_price - cfg.atr_sl_mult * atr
                    if trailed > stop_loss:
                        stop_loss = trailed

            exit_price = None
            exit_reason = None
            if low <= stop_loss:
                exit_price = stop_loss * (1.0 - slip_rate)
                exit_reason = "ATR Stop-Loss"
            elif high >= take_profit:
                exit_price = take_profit * (1.0 - slip_rate)
                exit_reason = "ATR Take-Profit"
            elif bool(row["sell_signal"]):
                exit_price = close * (1.0 - slip_rate)
                exit_reason = "Momentum Exit"

            if exit_price is not None:
                gross = qty * exit_price
                fee = gross * fee_rate
                net = gross - fee
                cost_basis = qty * entry_price
                pnl = net - cost_basis
                pnl_pct = (pnl / max(1e-9, cost_basis)) * 100.0
                cash += net
                trades.append(
                    {
                        "side": "LONG",
                        "entryTime": entry_ts,
                        "exitTime": ts,
                        "entryPrice": round(entry_price, 6),
                        "exitPrice": round(exit_price, 6),
                        "qty": round(qty, 6),
                        "pnl": round(pnl, 2),
                        "pnlPct": round(pnl_pct, 2),
                        "reason": exit_reason,
                    }
                )
                qty = 0.0
                side = None
                entry_price = 0.0

        elif qty > 0.0 and side == "SHORT":
            if low < extreme_price:
                extreme_price = low
                if cfg.trailing_stop:
                    trailed = extreme_price + cfg.atr_sl_mult * atr
                    if trailed < stop_loss:
                        stop_loss = trailed

            exit_price = None
            exit_reason = None
            if high >= stop_loss:
                exit_price = stop_loss * (1.0 + slip_rate)
                exit_reason = "Short ATR Stop-Loss"
            elif low <= take_profit:
                exit_price = take_profit * (1.0 + slip_rate)
                exit_reason = "Short ATR Take-Profit"
            elif bool(row["cover_signal"]):
                exit_price = close * (1.0 + slip_rate)
                exit_reason = "Short Cover Signal"

            if exit_price is not None:
                exit_fee = (qty * exit_price) * fee_rate
                raw_pnl = (entry_price - exit_price) * qty
                pnl = raw_pnl - exit_fee
                returned = max(0.0, margin_locked + pnl)
                pnl_pct = (pnl / max(1e-9, margin_locked)) * 100.0
                cash += returned
                trades.append(
                    {
                        "side": "SHORT",
                        "entryTime": entry_ts,
                        "exitTime": ts,
                        "entryPrice": round(entry_price, 6),
                        "exitPrice": round(exit_price, 6),
                        "qty": round(qty, 6),
                        "pnl": round(pnl, 2),
                        "pnlPct": round(pnl_pct, 2),
                        "reason": exit_reason,
                    }
                )
                qty = 0.0
                side = None
                entry_price = 0.0
                margin_locked = 0.0

        # Open new LONG or SHORT position if flat
        elif bool(row["buy_signal"]) and atr > 0:
            fill_price = close * (1.0 + slip_rate)
            sl = max(fill_price * 0.85, fill_price - cfg.atr_sl_mult * atr)
            tp = fill_price + cfg.atr_tp_mult * atr
            risk_per_unit = max(1e-9, fill_price - sl)

            risk_budget = cash * (cfg.risk_per_trade_pct / 100.0)
            max_notional = cash * (cfg.max_position_pct / 100.0)
            target_notional = min(max_notional, (risk_budget / risk_per_unit) * fill_price)
            if target_notional >= 25.0 and cash >= target_notional * (1.0 + fee_rate):
                fee = target_notional * fee_rate
                qty = target_notional / fill_price
                cash -= target_notional + fee
                side = "LONG"
                entry_price = fill_price
                margin_locked = target_notional
                entry_ts = ts
                stop_loss = sl
                take_profit = tp
                extreme_price = fill_price

        elif cfg.allow_short and bool(row["short_signal"]) and atr > 0:
            fill_price = close * (1.0 - slip_rate)
            sl = min(fill_price * 1.15, fill_price + cfg.atr_sl_mult * atr)
            tp = max(fill_price * 0.50, fill_price - cfg.atr_tp_mult * atr)
            risk_per_unit = max(1e-9, sl - fill_price)

            risk_budget = cash * (cfg.risk_per_trade_pct / 100.0)
            max_notional = cash * (cfg.max_position_pct / 100.0)
            target_notional = min(max_notional, (risk_budget / risk_per_unit) * fill_price)
            if target_notional >= 25.0 and cash >= target_notional * (1.0 + fee_rate):
                fee = target_notional * fee_rate
                qty = target_notional / fill_price
                cash -= target_notional + fee
                side = "SHORT"
                entry_price = fill_price
                margin_locked = target_notional
                entry_ts = ts
                stop_loss = sl
                take_profit = tp
                extreme_price = fill_price

        if side == "LONG":
            equity = cash + qty * close
        elif side == "SHORT":
            equity = cash + max(0.0, margin_locked + (entry_price - close) * qty)
        else:
            equity = cash
        equity_curve.append({"timestamp": ts, "equity": round(equity, 2), "close": round(close, 4)})

    # Close any open position at last candle for clean mark-to-market reporting
    final_close = float(enriched.iloc[-1]["close"])
    if side == "LONG":
        final_equity = cash + qty * final_close
    elif side == "SHORT":
        final_equity = cash + max(0.0, margin_locked + (entry_price - final_close) * qty)
    else:
        final_equity = cash
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    # Max drawdown & Sharpe
    peak = initial_capital
    max_dd = 0.0
    eq_series = pd.Series([p["equity"] for p in equity_curve], dtype="float64")
    for val in eq_series:
        if val > peak:
            peak = val
        dd = ((peak - val) / max(1e-9, peak)) * 100.0
        if dd > max_dd:
            max_dd = dd

    returns = eq_series.pct_change().dropna()
    sharpe = 0.0
    if len(returns) > 5 and returns.std() > 0:
        sharpe = float((returns.mean() / returns.std()) * math.sqrt(len(returns)))

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0

    return {
        "initialCapital": round(initial_capital, 2),
        "finalEquity": round(final_equity, 2),
        "netPnl": round(final_equity - initial_capital, 2),
        "totalReturnPct": round(total_return_pct, 2),
        "totalTrades": len(trades),
        "winRatePct": round(win_rate, 2),
        "profitFactor": profit_factor,
        "maxDrawdownPct": round(max_dd, 2),
        "sharpeRatio": round(sharpe, 2),
        "openPositionAtEnd": qty > 0,
        "config": asdict(cfg),
        "trades": trades[-40:],
        "equityCurve": equity_curve,
    }
