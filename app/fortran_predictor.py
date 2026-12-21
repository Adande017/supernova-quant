"""Fortran 90 Prediction Analyzer (OLS + Holt) with Long/Short Profit Calibration + Supernova AI."""

from __future__ import annotations

import json
import math
import urllib.request
from typing import Any

SUPERNOVA_AI_URL = "http://127.0.0.1:8091/v1/chat/completions"


def _compute_atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> float:
    n = len(closes)
    if n < 2:
        return max(1e-8, (highs[-1] - lows[-1]) if highs and lows else 0.0)
    trs: list[float] = []
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    window = trs[-min(period, len(trs)) :]
    return max(1e-8, sum(window) / len(window))


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def fortran_predict(
    series: list[float],
    horizon: int = 5,
    alpha: float = 0.45,
    beta: float = 0.25,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    stake_usdt: float = 1000.0,
    round_trip_cost_pct: float = 0.14,
) -> dict[str, Any]:
    """Fortran 90 (OLS + Holt) forecast + calibrated Long vs Short profit & win-rate model."""
    n = len(series)
    if n < 2:
        raise ValueError("At least 2 price points are required.")
    horizon = max(1, min(30, int(horizon)))
    alpha = max(0.05, min(0.95, float(alpha)))
    beta = max(0.05, min(0.95, float(beta)))
    stake_usdt = max(10.0, float(stake_usdt))

    sx = sum(float(i + 1) for i in range(n))
    sy = sum(series)
    sxx = sum(float(i + 1) ** 2 for i in range(n))
    sxy = sum(float(i + 1) * series[i] for i in range(n))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        slope = 0.0
        intercept = sy / n
    else:
        slope = (n * sxy - sx * sy) / denom
        intercept = (sy - slope * sx) / n

    ymean = sy / n
    ss_res = sum((series[i] - (intercept + slope * (i + 1))) ** 2 for i in range(n))
    ss_tot = sum((series[i] - ymean) ** 2 for i in range(n))
    rmse = math.sqrt(ss_res / n)
    r2 = 1.0 if ss_tot < 1e-12 else 1.0 - (ss_res / ss_tot)

    level = series[0]
    trend = series[1] - series[0]
    for i in range(1, n):
        prev_level = level
        level = alpha * series[i] + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend

    forecasts: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        ols_val = intercept + slope * (n + step)
        holt_val = level + step * trend
        blended = 0.5 * ols_val + 0.5 * holt_val
        forecasts.append({
            "step": step,
            "ols": round(ols_val, 4),
            "holt": round(holt_val, 4),
            "predicted": round(blended, 4),
        })

    last_val = series[-1]
    end_pred = forecasts[-1]["predicted"]
    pct_change = ((end_pred - last_val) / abs(last_val) * 100.0) if abs(last_val) > 1e-12 else 0.0
    direction = "BULLISH" if pct_change > 0.25 else ("BEARISH" if pct_change < -0.25 else "NEUTRAL")

    # Calibrate Long vs Short profit using ATR risk + R^2 confidence + fee/slippage hurdle
    atr = _compute_atr(highs or series, lows or series, series)
    risk_dist = max(atr * 1.5, rmse * 1.2, last_val * 0.002)
    reward_dist = max(abs(end_pred - last_val), atr * 1.8)
    edge_z = ((end_pred - last_val) / max(1e-8, risk_dist)) * (0.45 + 0.55 * max(0.0, min(1.0, r2)))

    long_win_prob = round(_sigmoid(edge_z * 1.4), 4)
    short_win_prob = round(1.0 - long_win_prob, 4)

    long_tp = last_val + reward_dist
    long_sl = max(0.0, last_val - risk_dist)
    short_tp = max(0.0, last_val - reward_dist)
    short_sl = last_val + risk_dist

    tp_pct = (reward_dist / last_val) * 100.0
    sl_pct = (risk_dist / last_val) * 100.0
    net_win_pct = tp_pct - round_trip_cost_pct
    net_loss_pct = -(sl_pct + round_trip_cost_pct)

    long_ev_pct = long_win_prob * net_win_pct + (1.0 - long_win_prob) * net_loss_pct
    short_ev_pct = short_win_prob * net_win_pct + (1.0 - short_win_prob) * net_loss_pct

    long_cal = {
        "side": "LONG",
        "winProbPct": round(long_win_prob * 100.0, 1),
        "entry": round(last_val, 4),
        "takeProfit": round(long_tp, 4),
        "stopLoss": round(long_sl, 4),
        "netWinUsdt": round(stake_usdt * (net_win_pct / 100.0), 2),
        "netLossUsdt": round(stake_usdt * (net_loss_pct / 100.0), 2),
        "expectedProfitPct": round(long_ev_pct, 3),
        "expectedProfitUsdt": round(stake_usdt * (long_ev_pct / 100.0), 2),
    }
    short_cal = {
        "side": "SHORT",
        "winProbPct": round(short_win_prob * 100.0, 1),
        "entry": round(last_val, 4),
        "takeProfit": round(short_tp, 4),
        "stopLoss": round(short_sl, 4),
        "netWinUsdt": round(stake_usdt * (net_win_pct / 100.0), 2),
        "netLossUsdt": round(stake_usdt * (net_loss_pct / 100.0), 2),
        "expectedProfitPct": round(short_ev_pct, 3),
        "expectedProfitUsdt": round(stake_usdt * (short_ev_pct / 100.0), 2),
    }

    if long_ev_pct > short_ev_pct and long_ev_pct > 0.05:
        winner = "LONG"
    elif short_ev_pct > long_ev_pct and short_ev_pct > 0.05:
        winner = "SHORT"
    else:
        winner = "FLAT (NO EDGE)"

    lines = [
        "=== SUPERNOVA QUANT :: FORTRAN 90 LONG/SHORT CALIBRATOR ===",
        f"Points: {n} | Horizon: +{horizon} | Forecast: {direction} ({pct_change:+.2f}%) | R²: {r2:.4f}",
        f"WINNER: {winner}  (Stake: ${stake_usdt:,.2f}, Fee+Slippage: {round_trip_cost_pct:.2f}%)",
        "--- Profit Calibration ---",
        f"LONG  -> WinProb: {long_cal['winProbPct']:5.1f}% | TP: {long_cal['takeProfit']} | SL: {long_cal['stopLoss']} | EV: {long_cal['expectedProfitUsdt']:+.2f} USDT ({long_cal['expectedProfitPct']:+.2f}%)",
        f"SHORT -> WinProb: {short_cal['winProbPct']:5.1f}% | TP: {short_cal['takeProfit']} | SL: {short_cal['stopLoss']} | EV: {short_cal['expectedProfitUsdt']:+.2f} USDT ({short_cal['expectedProfitPct']:+.2f}%)",
        "--- Forecast Horizon ---",
    ]
    for f in forecasts:
        lines.append(f"Step +{f['step']:2d} : {f['predicted']:12.4f}  (OLS={f['ols']:.4f}, Holt={f['holt']:.4f})")

    return {
        "ok": True,
        "algorithm": "Fortran 90 (OLS + Holt + ATR Profit Calibration)",
        "points": n,
        "lastValue": round(last_val, 4),
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "atr": round(atr, 4),
        "direction": direction,
        "pctChange": round(pct_change, 2),
        "winner": winner,
        "stakeUsdt": stake_usdt,
        "long": long_cal,
        "short": short_cal,
        "forecasts": forecasts,
        "formattedReport": "\n".join(lines),
    }


def ask_supernova_ai(report: str, symbol: str, interval: str) -> str:
    payload = {
        "model": "qwen-coder-2m",
        "messages": [
            {
                "role": "system",
                "content": "You are Supernova AI inside Supernova Quant. Recommend LONG, SHORT, or STAY FLAT based on the calibrated expected profit (EV) and risk/reward, in 4 concise bullets.",
            },
            {
                "role": "user",
                "content": f"Symbol: {symbol} ({interval})\n\n{report}",
            },
        ],
        "max_tokens": 350,
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        SUPERNOVA_AI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
