"""Stateful Paper Trading Broker with ATR SL/TP, Trailing Stop, and Daily Loss Kill-Switch."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .fortran_predictor import fortran_predict
from .market_data import FOREX_SYMBOLS, SUPPORTED_SYMBOLS, fetch_ohlcv
from .market_intel import get_market_intel
from .ml_trainer import load_supernova_model, predict_latest_meta_signal, train_supernova_model
from .strategy import StrategyConfig, evaluate_latest_signal

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATE_FILE = DATA_DIR / "paper_state.json"
HISTORY_DIR = DATA_DIR / "history"
TRADES_ARCHIVE = HISTORY_DIR / "trades_archive.jsonl"
ACTIVITY_ARCHIVE = HISTORY_DIR / "activity_archive.jsonl"


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_state() -> dict:
    return {
        "mode": "PAPER_SIMULATOR",
        "initialBalance": 10_000.0,
        "cashUsdt": 10_000.0,
        "dayStartDate": _utc_day(),
        "dayStartEquity": 10_000.0,
        "maxDailyLossPct": 3.0,
        "killSwitchTriggered": False,
        "killSwitchReason": "",
        "botRunning": True,
        "symbol": "BTCUSDT",
        "interval": "15m",
        "pollSeconds": 15,
        "multiPairScan": True,
        "maxOpenPositions": 3,
        "autoRetrainHours": 6.0,
        "cooldownMinutes": 45,
        "cooldownUntil": {},  # symbol -> unix timestamp
        "lastAutoRetrainAt": None,
        "lastIntel": None,
        "strategy": asdict(StrategyConfig()),
        "positions": {},  # symbol -> { id, symbol, qty, entryPrice, stopLoss, takeProfit, highestPrice, openedAt, entryFee }
        "trades": [],
        "logs": [],
        "lastSignal": None,
        "lastScan": [],
        "lastTickAt": None,
        "lastSource": "",
    }


class PaperTradingEngine:
    def __init__(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        self.state = self._load()
        self._backfill_archive()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None

    def _append_jsonl(self, path: Path, record: dict) -> None:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _read_jsonl(self, path: Path, limit: int | None = None) -> list[dict]:
        if not path.exists():
            return []
        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except Exception:
                    continue
        rows.reverse()  # newest first
        return rows[:limit] if limit else rows

    def _backfill_archive(self) -> None:
        existing_trade_ids = {t.get("id") for t in self._read_jsonl(TRADES_ARCHIVE) if t.get("id")}
        for tr in reversed(self.state.get("trades", [])):
            tid = tr.get("id")
            if tid and tid not in existing_trade_ids:
                self._append_jsonl(TRADES_ARCHIVE, tr)
                existing_trade_ids.add(tid)

        existing_log_keys = {
            (e.get("time"), e.get("message")) for e in self._read_jsonl(ACTIVITY_ARCHIVE)
        }
        for lg in reversed(self.state.get("logs", [])):
            key = (lg.get("time"), lg.get("message"))
            if key not in existing_log_keys:
                self._append_jsonl(ACTIVITY_ARCHIVE, lg)
                existing_log_keys.add(key)

    def _load(self) -> dict:
        if STATE_FILE.exists():
            try:
                loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                base = _default_state()
                base.update(loaded)
                base["botRunning"] = False  # Always start safe until user toggles Start
                return base
            except Exception:
                pass
        st = _default_state()
        self._save_sync(st)
        return st

    def _save_sync(self, st: dict) -> None:
        tmp = STATE_FILE.with_suffix(f".{os.getpid()}.{int(time.time()*1000)}.tmp")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        os.replace(tmp, STATE_FILE)

    def _log(self, level: str, message: str) -> None:
        entry = {"time": _now_iso(), "level": level, "message": message}
        self.state["logs"].insert(0, entry)
        self.state["logs"] = self.state["logs"][:200]
        self._append_jsonl(ACTIVITY_ARCHIVE, entry)

    def log_external_event(self, level: str, message: str) -> None:
        self._log(level, message)
        self._save_sync(self.state)

    def permanent_trades(self, limit: int = 500) -> dict:
        all_trades = self._read_jsonl(TRADES_ARCHIVE)
        total = len(all_trades)
        wins = sum(1 for t in all_trades if float(t.get("pnlUsdt", 0)) > 0)
        net_pnl = round(sum(float(t.get("pnlUsdt", 0)) for t in all_trades), 2)
        total_fees = round(sum(float(t.get("feesUsdt", 0)) for t in all_trades), 4)
        win_rate = round((wins / total) * 100.0, 1) if total else 0.0
        return {
            "totalLifetimeTrades": total,
            "lifetimeNetPnlUsdt": net_pnl,
            "lifetimeWinRatePct": win_rate,
            "lifetimeFeesUsdt": total_fees,
            "trades": all_trades[:limit] if limit else all_trades,
        }

    def permanent_activity(self, limit: int = 500) -> dict:
        all_logs = self._read_jsonl(ACTIVITY_ARCHIVE)
        return {
            "totalLifetimeEvents": len(all_logs),
            "events": all_logs[:limit] if limit else all_logs,
        }

    def export_trades_csv(self) -> str:
        all_trades = self._read_jsonl(TRADES_ARCHIVE)
        buf = io.StringIO()
        fields = [
            "id",
            "openedAt",
            "closedAt",
            "symbol",
            "side",
            "qty",
            "entryPrice",
            "exitPrice",
            "pnlUsdt",
            "pnlPct",
            "feesUsdt",
            "reason",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for tr in all_trades:
            row = {**tr, "side": tr.get("side", "LONG")}
            writer.writerow(row)
        return buf.getvalue()

    def strategy_config(self) -> StrategyConfig:
        raw = self.state.get("strategy", {})
        defaults = asdict(StrategyConfig())
        merged = {k: raw.get(k, v) for k, v in defaults.items()}
        return StrategyConfig(**merged)

    def _compute_equity(self, mark_prices: dict[str, float]) -> float:
        eq = float(self.state["cashUsdt"])
        for sym, pos in self.state["positions"].items():
            px = mark_prices.get(sym, float(pos["entryPrice"]))
            qty = float(pos["qty"])
            entry = float(pos["entryPrice"])
            side = pos.get("side", "LONG")
            if side == "SHORT":
                margin = float(pos.get("notionalUsdt", entry * qty))
                eq += max(0.0, margin + (entry - px) * qty)
            else:
                eq += qty * px
        return eq

    def _check_daily_rollover_and_kill_switch(self, mark_prices: dict[str, float]) -> bool:
        today = _utc_day()
        equity = self._compute_equity(mark_prices)
        if self.state.get("dayStartDate") != today:
            self.state["dayStartDate"] = today
            self.state["dayStartEquity"] = round(equity, 2)
            self.state["killSwitchTriggered"] = False
            self.state["killSwitchReason"] = ""

        day_start = max(1.0, float(self.state.get("dayStartEquity", self.state["initialBalance"])))
        dd_pct = ((day_start - equity) / day_start) * 100.0
        max_loss = float(self.state.get("maxDailyLossPct", 3.0))
        if dd_pct >= max_loss and not self.state["killSwitchTriggered"]:
            self.state["killSwitchTriggered"] = True
            self.state["killSwitchReason"] = (
                f"Daily drawdown reached {dd_pct:.2f}% (limit {max_loss:.1f}%). Auto-trading halted."
            )
            self.state["botRunning"] = False
            self._log("WARN", self.state["killSwitchReason"])
            return True
        return bool(self.state["killSwitchTriggered"])

    def _open_long(self, symbol: str, price: float, atr: float, reason: str, custom_usdt: float | None = None) -> dict:
        if symbol in self.state["positions"]:
            raise ValueError(f"Position already open for {symbol}.")
        cfg = self.strategy_config()
        cash = float(self.state["cashUsdt"])
        fill = price * (1.0 + cfg.slippage_pct / 100.0)
        effective_atr = atr if atr > 0 else fill * 0.012
        sl = max(fill * 0.85, fill - cfg.atr_sl_mult * effective_atr)
        tp = fill + cfg.atr_tp_mult * effective_atr

        if custom_usdt is not None:
            notional = min(cash * 0.98, max(25.0, float(custom_usdt)))
        else:
            risk_per_unit = max(1e-9, fill - sl)
            risk_budget = cash * (cfg.risk_per_trade_pct / 100.0)
            max_notional = cash * (cfg.max_position_pct / 100.0)
            notional = min(max_notional, (risk_budget / risk_per_unit) * fill)

        fee = notional * (cfg.fee_pct / 100.0)
        if notional < 25.0 or cash < notional + fee:
            raise ValueError("Insufficient virtual USDT balance for this order.")

        qty = notional / fill
        self.state["cashUsdt"] = round(cash - notional - fee, 4)
        pos = {
            "id": f"POS-{uuid.uuid4().hex[:6].upper()}",
            "symbol": symbol,
            "side": "LONG",
            "qty": round(qty, 8),
            "entryPrice": round(fill, 6),
            "lastPrice": round(fill, 6),
            "stopLoss": round(sl, 6),
            "takeProfit": round(tp, 6),
            "highestPrice": round(fill, 6),
            "entryFee": round(fee, 4),
            "notionalUsdt": round(notional, 2),
            "reason": reason,
            "openedAt": _now_iso(),
        }
        self.state["positions"][symbol] = pos
        self._log("TRADE", f"Opened LONG {symbol} · {pos['qty']:.5f} @ ${fill:,.4f} (SL ${sl:,.4f} / TP ${tp:,.4f})")
        self._save_sync(self.state)
        return pos

    def _open_short(self, symbol: str, price: float, atr: float, reason: str, custom_usdt: float | None = None) -> dict:
        if symbol in self.state["positions"]:
            raise ValueError(f"Position already open for {symbol}.")
        cfg = self.strategy_config()
        cash = float(self.state["cashUsdt"])
        fill = price * (1.0 - cfg.slippage_pct / 100.0)
        effective_atr = atr if atr > 0 else fill * 0.012
        sl = min(fill * 1.15, fill + cfg.atr_sl_mult * effective_atr)
        tp = max(fill * 0.50, fill - cfg.atr_tp_mult * effective_atr)

        if custom_usdt is not None:
            notional = min(cash * 0.98, max(25.0, float(custom_usdt)))
        else:
            risk_per_unit = max(1e-9, sl - fill)
            risk_budget = cash * (cfg.risk_per_trade_pct / 100.0)
            max_notional = cash * (cfg.max_position_pct / 100.0)
            notional = min(max_notional, (risk_budget / risk_per_unit) * fill)

        fee = notional * (cfg.fee_pct / 100.0)
        if notional < 25.0 or cash < notional + fee:
            raise ValueError("Insufficient virtual USDT collateral for this short order.")

        qty = notional / fill
        self.state["cashUsdt"] = round(cash - notional - fee, 4)
        pos = {
            "id": f"POS-{uuid.uuid4().hex[:6].upper()}",
            "symbol": symbol,
            "side": "SHORT",
            "qty": round(qty, 8),
            "entryPrice": round(fill, 6),
            "lastPrice": round(fill, 6),
            "stopLoss": round(sl, 6),
            "takeProfit": round(tp, 6),
            "lowestPrice": round(fill, 6),
            "entryFee": round(fee, 4),
            "notionalUsdt": round(notional, 2),
            "reason": reason,
            "openedAt": _now_iso(),
        }
        self.state["positions"][symbol] = pos
        self._log("TRADE", f"Opened SHORT {symbol} · {pos['qty']:.5f} @ ${fill:,.4f} (SL ${sl:,.4f} / TP ${tp:,.4f})")
        self._save_sync(self.state)
        return pos

    def _close_position(self, symbol: str, price: float, reason: str) -> dict:
        pos = self.state["positions"].get(symbol)
        if not pos:
            raise ValueError(f"No open position for {symbol}.")
        cfg = self.strategy_config()
        side = pos.get("side", "LONG")
        qty = float(pos["qty"])
        entry = float(pos["entryPrice"])
        entry_fee = float(pos.get("entryFee", 0.0))

        if side == "SHORT":
            fill = price * (1.0 + cfg.slippage_pct / 100.0)
            exit_fee = (qty * fill) * (cfg.fee_pct / 100.0)
            margin = float(pos.get("notionalUsdt", entry * qty))
            raw_pnl = (entry - fill) * qty
            pnl = raw_pnl - entry_fee - exit_fee
            returned = max(0.0, margin + raw_pnl - exit_fee)
            pnl_pct = (pnl / max(1e-9, margin)) * 100.0
            self.state["cashUsdt"] = round(float(self.state["cashUsdt"]) + returned, 4)
        else:
            fill = price * (1.0 - cfg.slippage_pct / 100.0)
            gross = qty * fill
            exit_fee = gross * (cfg.fee_pct / 100.0)
            net = gross - exit_fee
            cost_basis = qty * entry + entry_fee
            pnl = net - cost_basis
            pnl_pct = (pnl / max(1e-9, cost_basis)) * 100.0
            self.state["cashUsdt"] = round(float(self.state["cashUsdt"]) + net, 4)

        del self.state["positions"][symbol]

        trade = {
            "id": f"TRD-{uuid.uuid4().hex[:6].upper()}",
            "symbol": symbol,
            "side": side,
            "qty": round(qty, 8),
            "entryPrice": entry,
            "exitPrice": round(fill, 6),
            "pnlUsdt": round(pnl, 2),
            "pnlPct": round(pnl_pct, 2),
            "feesUsdt": round(entry_fee + exit_fee, 4),
            "reason": reason,
            "openedAt": pos["openedAt"],
            "closedAt": _now_iso(),
        }
        self.state["trades"].insert(0, trade)
        self._append_jsonl(TRADES_ARCHIVE, trade)
        if "Stop-Loss" in reason:
            cd_min = int(self.state.get("cooldownMinutes", 45))
            self.state.setdefault("cooldownUntil", {})[symbol] = time.time() + cd_min * 60.0
        self._log("TRADE", f"Closed {side} {symbol} @ ${fill:,.4f} ({reason}) · P&L ${pnl:+.2f} ({pnl_pct:+.2f}%)")
        self._save_sync(self.state)
        return trade

    async def _maybe_auto_retrain(self) -> None:
        hours = float(self.state.get("autoRetrainHours", 6.0))
        if hours <= 0:
            return
        model = load_supernova_model()
        needs_train = model is None
        if model and model.get("trainedAt"):
            try:
                trained_dt = datetime.fromisoformat(model["trainedAt"].replace("Z", "+00:00"))
                age_hours = (datetime.now(timezone.utc) - trained_dt).total_seconds() / 3600.0
                if age_hours >= hours:
                    needs_train = True
            except Exception:
                needs_train = True

        if not needs_train:
            return

        sym = self.state.get("symbol", "BTCUSDT")
        interval = self.state.get("interval", "15m")
        try:
            df, source = await fetch_ohlcv(sym, interval, limit=500)
            artifact = train_supernova_model(df, symbol=sym, interval=interval, source=source)
            v = artifact.get("validation", {})
            self.state["lastAutoRetrainAt"] = artifact.get("trainedAt")
            self._log(
                "ML",
                f"Autonomous ML Auto-Retrain on {sym} ({interval}) · {artifact.get('samples')} samples · "
                f"OOS Acc {v.get('oosAccuracyPct')}% · p={v.get('permutationPValue')}",
            )
        except Exception as exc:
            self._log("WARN", f"Autonomous ML Auto-Retrain skipped: {exc}")

    async def _htf_bias(self, symbol: str, cfg: StrategyConfig) -> str:
        """Check Higher-Timeframe (1h) macro trend to avoid fighting the primary trend."""
        try:
            df_1h, _ = await fetch_ohlcv(symbol, "1h", limit=80)
            sig_1h = evaluate_latest_signal(df_1h, cfg)
            px = float(sig_1h["price"])
            ef = float(sig_1h["emaFast"])
            es = float(sig_1h["emaSlow"])
            et = float(sig_1h["emaTrend"])
            rsi_1h = float(sig_1h["rsi"])
            if px > et and ef > es:
                return "BULLISH"
            if px < et and ef < es:
                return "BEARISH_OVERSOLD" if rsi_1h < 34.0 else "BEARISH"
            return "NEUTRAL"
        except Exception:
            return "NEUTRAL"

    async def tick_once(self) -> dict:
        async with self._lock:
            # 1. Autonomous ML self-retraining (every 6h) & Live News/Macro Intel (cached 5m)
            await self._maybe_auto_retrain()
            intel = await get_market_intel()
            self.state["lastIntel"] = intel

            primary_symbol = self.state["symbol"]
            interval = self.state["interval"]
            cfg = self.strategy_config()
            multi_pair = bool(self.state.get("multiPairScan", True))
            max_open = int(self.state.get("maxOpenPositions", 3))

            symbols_to_scan = (list(SUPPORTED_SYMBOLS) + ["GC=F", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCAD=X"]) if multi_pair else [primary_symbol]
            for open_sym in list(self.state["positions"].keys()):
                if open_sym not in symbols_to_scan:
                    symbols_to_scan.append(open_sym)

            async def _fetch_one(sym: str):
                try:
                    df, source = await fetch_ohlcv(sym, interval, limit=140)
                    return sym, df, source, None
                except Exception as exc:
                    return sym, None, "", exc

            results = await asyncio.gather(*(_fetch_one(s) for s in symbols_to_scan))

            mark_prices: dict[str, float] = {}
            evaluated: list[tuple[str, dict, dict, str]] = []
            scan_summary: list[dict] = []

            for sym, df, source, err in results:
                if err is not None or df is None:
                    continue
                signal = evaluate_latest_signal(df, cfg)
                meta = predict_latest_meta_signal(df)
                f90 = fortran_predict(
                    [float(x) for x in df["close"].tail(60).tolist()],
                    horizon=5,
                    highs=[float(x) for x in df["high"].tail(60).tolist()],
                    lows=[float(x) for x in df["low"].tail(60).tolist()],
                    round_trip_cost_pct=0.04 if sym in FOREX_SYMBOLS else 0.14,
                )
                price = float(signal["price"])
                atr = float(signal["atr"])
                mark_prices[sym] = price
                evaluated.append((sym, signal, {**meta, "f90": f90}, source))

                if sym == primary_symbol:
                    self.state["lastSignal"] = {**signal, "meta": meta}
                    self.state["lastSource"] = source
                elif not self.state.get("lastSource"):
                    self.state["lastSource"] = source

                trend = (
                    "UPTREND"
                    if price > float(signal["emaTrend"]) and float(signal["emaFast"]) > float(signal["emaSlow"])
                    else (
                        "DOWNTREND"
                        if price < float(signal["emaTrend"]) and float(signal["emaFast"]) < float(signal["emaSlow"])
                        else "MIXED"
                    )
                )
                scan_summary.append(
                    {
                        "symbol": sym,
                        "price": price,
                        "trend": trend,
                        "rsi": signal["rsi"],
                        "action": signal["action"],
                        "carverForecast": meta.get("carverForecast"),
                        "mlProbability": meta.get("mlProbability"),
                        "metaApproved": meta.get("metaApproved"),
                    }
                )

                pos = self.state["positions"].get(sym)
                if pos:
                    pos["lastPrice"] = round(price, 6)
                    entry_p = float(pos["entryPrice"])
                    if pos.get("side", "LONG") == "SHORT":
                        low_p = float(pos.get("lowestPrice", entry_p))
                        if price < low_p:
                            pos["lowestPrice"] = round(price, 6)
                            if cfg.trailing_stop and (entry_p - price) >= 0.9 * atr:
                                trailed = min(entry_p * 0.996, price + 1.5 * atr)
                                if trailed < float(pos["stopLoss"]):
                                    pos["stopLoss"] = round(trailed, 6)
                    else:
                        high_p = float(pos.get("highestPrice", entry_p))
                        if price > high_p:
                            pos["highestPrice"] = round(price, 6)
                            if cfg.trailing_stop and (price - entry_p) >= 0.9 * atr:
                                trailed = max(entry_p * 1.004, price - 1.5 * atr)
                                if trailed > float(pos["stopLoss"]):
                                    pos["stopLoss"] = round(trailed, 6)

            self.state["lastScan"] = scan_summary
            self.state["lastTickAt"] = _now_iso()

            halted = self._check_daily_rollover_and_kill_switch(mark_prices)
            now_ts = time.time()
            cooldowns = self.state.get("cooldownUntil", {})

            for sym, signal, meta, _source in evaluated:
                price = float(signal["price"])
                atr = float(signal["atr"])
                pos = self.state["positions"].get(sym)

                if pos:
                    side = pos.get("side", "LONG")
                    entry_p = float(pos["entryPrice"])
                    if side == "SHORT":
                        if price >= float(pos["stopLoss"]):
                            self._close_position(sym, price, "Short ATR Stop-Loss Hit")
                        elif price <= float(pos["takeProfit"]):
                            self._close_position(sym, price, "Short ATR Take-Profit Hit")
                        elif self.state["botRunning"] and price < entry_p * 0.997 and signal["action"] in ("BUY", "COVER"):
                            self._close_position(sym, price, "Short Cover Profit Lock")
                    else:
                        if price <= float(pos["stopLoss"]):
                            self._close_position(sym, price, "ATR Stop-Loss Hit")
                        elif price >= float(pos["takeProfit"]):
                            self._close_position(sym, price, "ATR Take-Profit Hit")
                        elif self.state["botRunning"] and price > entry_p * 1.003 and signal["action"] in ("SELL", "SHORT"):
                            self._close_position(sym, price, "Momentum Profit Lock")
                elif self.state["botRunning"] and not halted and len(self.state["positions"]) < max_open:
                    if float(cooldowns.get(sym, 0)) > now_ts:
                        continue
                    f90 = meta.get("f90", {})
                    is_fx = sym in FOREX_SYMBOLS
                    rsi_val = float(signal["rsi"])
                    eff_action = signal["action"]
                    eff_reason = signal["reason"]
                    if eff_action == "HOLD" and f90:
                        is_up = price > float(signal["emaTrend"]) and float(signal["emaFast"]) > float(signal["emaSlow"])
                        is_dn = price < float(signal["emaTrend"]) and float(signal["emaFast"]) < float(signal["emaSlow"])
                        mc_pre = f90.get("monteCarlo10k", {})
                        if is_up and 42.0 <= rsi_val <= 66.0 and f90.get("long", {}).get("winProbPct", 0) >= 55.0:
                            eff_action = "BUY"
                            eff_reason = f"Fortran Trend+EV LONG (WinProb {f90['long']['winProbPct']}%, R²={f90.get('r2')})"
                        elif cfg.allow_short and is_dn and 34.0 <= rsi_val <= 58.0 and f90.get("short", {}).get("winProbPct", 0) >= 55.0:
                            eff_action = "SHORT"
                            eff_reason = f"Fortran Trend+EV SHORT (WinProb {f90['short']['winProbPct']}%, R²={f90.get('r2')})"
                        elif is_fx and f90.get("r2", 0) >= 0.60:
                            if f90.get("winner") == "LONG" and mc_pre.get("longWinPct", 0) >= 55.0 and mc_pre.get("longEvUsdt", 0) > 0:
                                eff_action = "BUY"
                                eff_reason = f"Forex 10K-MC LONG (MC {mc_pre['longWinPct']}%, EV +${mc_pre['longEvUsdt']})"
                            elif cfg.allow_short and f90.get("winner") == "SHORT" and mc_pre.get("shortWinPct", 0) >= 55.0 and mc_pre.get("shortEvUsdt", 0) > 0:
                                eff_action = "SHORT"
                                eff_reason = f"Forex 10K-MC SHORT (MC {mc_pre['shortWinPct']}%, EV +${mc_pre['shortEvUsdt']})"

                    if eff_action == "BUY":
                        mc = f90.get("monteCarlo10k", {})
                        if f90 and f90.get("long", {}).get("winProbPct", 0) < 55.0:
                            self._log("INFO", f"Fortran EV gate skipped LONG on {sym} (WinProb {f90.get('long', {}).get('winProbPct')}% < 55%).")
                            continue
                        if mc and (mc.get("longWinPct", 0) < 52.0 or mc.get("longEvUsdt", 0) <= 0):
                            self._log("INFO", f"10,000-sim MC gate skipped LONG on {sym} (MC Win {mc.get('longWinPct')}%, EV ${mc.get('longEvUsdt')}).")
                            continue
                        if not is_fx and not intel.get("allowLong", True):
                            self._log("INFO", f"News/Macro Intel blocked LONG on {sym}: {intel.get('guardrailNote')}")
                            continue
                        htf = await self._htf_bias(sym, cfg)
                        if not is_fx and htf in ("BEARISH", "BEARISH_OVERSOLD"):
                            self._log("INFO", f"1h Macro Trend filter blocked LONG on {sym} (1h={htf}).")
                            continue
                        if meta.get("modelTrained") and not meta.get("metaApproved") and signal["action"] == "BUY":
                            self._log("INFO", f"AFML Meta-Filter rejected LONG on {sym}: {meta.get('summary')}")
                        else:
                            try:
                                self._open_long(sym, price, atr, f"{eff_reason} | 1h={htf}")
                            except ValueError as exc:
                                self._log("INFO", f"Skipped LONG on {sym}: {exc}")
                    elif cfg.allow_short and eff_action == "SHORT":
                        mc = f90.get("monteCarlo10k", {})
                        if f90 and f90.get("short", {}).get("winProbPct", 0) < 55.0:
                            self._log("INFO", f"Fortran EV gate skipped SHORT on {sym} (WinProb {f90.get('short', {}).get('winProbPct')}% < 55%).")
                            continue
                        if mc and (mc.get("shortWinPct", 0) < 52.0 or mc.get("shortEvUsdt", 0) <= 0):
                            self._log("INFO", f"10,000-sim MC gate skipped SHORT on {sym} (MC Win {mc.get('shortWinPct')}%, EV ${mc.get('shortEvUsdt')}).")
                            continue
                        if not is_fx and not intel.get("allowShort", True):
                            self._log("INFO", f"News/Macro Intel blocked SHORT on {sym}: {intel.get('guardrailNote')}")
                            continue
                        htf = await self._htf_bias(sym, cfg)
                        if not is_fx and htf in ("BULLISH", "BEARISH_OVERSOLD"):
                            self._log("INFO", f"1h Macro Trend filter blocked SHORT on {sym} (1h={htf} — avoiding squeeze/bottom).")
                            continue
                        if meta.get("modelTrained") and not meta.get("shortMetaApproved") and signal["action"] == "SHORT":
                            self._log("INFO", f"AFML Meta-Filter rejected SHORT on {sym}: {meta.get('summary')}")
                        else:
                            try:
                                self._open_short(sym, price, atr, f"{eff_reason} | 1h={htf}")
                            except ValueError as exc:
                                self._log("INFO", f"Skipped SHORT on {sym}: {exc}")

            self._save_sync(self.state)
            return self.snapshot()

    async def _loop(self) -> None:
        while self.state.get("botRunning"):
            try:
                await self.tick_once()
            except Exception as exc:
                self._log("ERROR", f"Bot tick error: {exc}")
                self._save_sync(self.state)
            await asyncio.sleep(max(5, int(self.state.get("pollSeconds", 15))))

    async def start_bot(self) -> dict:
        async with self._lock:
            if self.state.get("killSwitchTriggered"):
                raise ValueError("Daily loss kill-switch is active. Reset account or raise limit first.")
            self.state["botRunning"] = True
            self._log("INFO", f"Auto Paper Bot STARTED on {self.state['symbol']} ({self.state['interval']}).")
            self._save_sync(self.state)
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._loop())
            return self.snapshot()

    async def stop_bot(self) -> dict:
        async with self._lock:
            self.state["botRunning"] = False
            self._log("INFO", "Auto Paper Bot STOPPED.")
            self._save_sync(self.state)
            return self.snapshot()

    async def manual_order(self, action: str, symbol: str, usdt_amount: float | None = None) -> dict:
        async with self._lock:
            sym = symbol.upper().strip()
            df, source = await fetch_ohlcv(sym, self.state["interval"], limit=80)
            sig = evaluate_latest_signal(df, self.strategy_config())
            price = float(sig["price"])
            atr = float(sig["atr"])
            self.state["lastSource"] = source

            if action.upper() == "BUY":
                pos = self._open_long(sym, price, atr, "Manual Paper Long", custom_usdt=usdt_amount)
                return {"action": "BUY", "position": pos, "state": self.snapshot()}
            if action.upper() == "SHORT":
                pos = self._open_short(sym, price, atr, "Manual Paper Short", custom_usdt=usdt_amount)
                return {"action": "SHORT", "position": pos, "state": self.snapshot()}
            if action.upper() == "CLOSE":
                trade = self._close_position(sym, price, "Manual Paper Close")
                return {"action": "CLOSE", "trade": trade, "state": self.snapshot()}
            raise ValueError("Action must be BUY, SHORT, or CLOSE.")

    async def update_config(self, updates: dict) -> dict:
        async with self._lock:
            if "symbol" in updates:
                self.state["symbol"] = str(updates["symbol"]).upper().strip()
            if "interval" in updates:
                self.state["interval"] = str(updates["interval"]).strip()
            if "pollSeconds" in updates:
                self.state["pollSeconds"] = max(5, min(300, int(updates["pollSeconds"])))
            if "multiPairScan" in updates:
                self.state["multiPairScan"] = bool(updates["multiPairScan"])
            if "maxOpenPositions" in updates:
                self.state["maxOpenPositions"] = max(1, min(6, int(updates["maxOpenPositions"])))
            if "maxDailyLossPct" in updates:
                self.state["maxDailyLossPct"] = max(0.5, min(25.0, float(updates["maxDailyLossPct"])))
                if self.state["killSwitchTriggered"]:
                    self.state["killSwitchTriggered"] = False
                    self.state["killSwitchReason"] = ""

            strat = self.state.get("strategy", asdict(StrategyConfig()))
            src_strat = updates.get("strategy") if isinstance(updates.get("strategy"), dict) else updates
            for key, lo, hi, cast in (
                ("ema_fast", 3, 50, int),
                ("ema_slow", 8, 120, int),
                ("ema_trend", 20, 250, int),
                ("rsi_buy_min", 25.0, 65.0, float),
                ("rsi_buy_max", 50.0, 85.0, float),
                ("atr_sl_mult", 0.5, 6.0, float),
                ("atr_tp_mult", 1.0, 10.0, float),
                ("risk_per_trade_pct", 0.25, 10.0, float),
                ("max_position_pct", 5.0, 80.0, float),
            ):
                val = src_strat.get(key, updates.get(key))
                if val is not None:
                    strat[key] = max(lo, min(hi, cast(val)))
            if "trailing_stop" in src_strat or "trailing_stop" in updates:
                strat["trailing_stop"] = bool(src_strat.get("trailing_stop", updates.get("trailing_stop")))
            if "allow_short" in src_strat or "allow_short" in updates:
                strat["allow_short"] = bool(src_strat.get("allow_short", updates.get("allow_short")))
            self.state["strategy"] = strat
            self._log("INFO", f"Updated bot settings ({self.state['symbol']} {self.state['interval']}).")
            self._save_sync(self.state)
            return self.snapshot()

    async def reset_account(self, initial_balance: float = 10_000.0) -> dict:
        async with self._lock:
            bal = max(100.0, min(1_000_000.0, float(initial_balance)))
            keep_sym = self.state["symbol"]
            keep_int = self.state["interval"]
            keep_strat = self.state["strategy"]
            self.state = _default_state()
            self.state["initialBalance"] = bal
            self.state["cashUsdt"] = bal
            self.state["dayStartEquity"] = bal
            self.state["symbol"] = keep_sym
            self.state["interval"] = keep_int
            self.state["strategy"] = keep_strat
            self._log("RESET", f"Paper trading wallet reset to ${bal:,.2f} USDT (all lifetime history preserved in archive).")
            self._save_sync(self.state)
            return self.snapshot()

    def snapshot(self) -> dict:
        mark_prices = {
            sym: float(pos.get("lastPrice", pos["entryPrice"]))
            for sym, pos in self.state["positions"].items()
        }
        equity = self._compute_equity(mark_prices)
        init_bal = float(self.state["initialBalance"])
        total_pnl = equity - init_bal
        total_pnl_pct = (total_pnl / max(1.0, init_bal)) * 100.0

        day_start = float(self.state.get("dayStartEquity", init_bal))
        daily_pnl = equity - day_start
        daily_pnl_pct = (daily_pnl / max(1.0, day_start)) * 100.0

        positions_list = []
        for sym, pos in self.state["positions"].items():
            last_px = float(pos.get("lastPrice", pos["entryPrice"]))
            qty = float(pos["qty"])
            entry = float(pos["entryPrice"])
            side = pos.get("side", "LONG")
            if side == "SHORT":
                upnl = (entry - last_px) * qty
                upnl_pct = ((entry - last_px) / max(1e-9, entry)) * 100.0
                mkt_val = max(0.0, float(pos.get("notionalUsdt", entry * qty)) + upnl)
            else:
                upnl = (last_px - entry) * qty
                upnl_pct = ((last_px - entry) / max(1e-9, entry)) * 100.0
                mkt_val = qty * last_px
            positions_list.append(
                {
                    **pos,
                    "side": side,
                    "unrealizedPnl": round(upnl, 2),
                    "unrealizedPnlPct": round(upnl_pct, 2),
                    "marketValue": round(mkt_val, 2),
                }
            )

        trades = self.state["trades"]
        wins = sum(1 for t in trades if t["pnlUsdt"] > 0)
        win_rate = round((wins / len(trades)) * 100.0, 1) if trades else 0.0

        return {
            "mode": self.state["mode"],
            "botRunning": self.state["botRunning"],
            "symbol": self.state["symbol"],
            "interval": self.state["interval"],
            "pollSeconds": self.state["pollSeconds"],
            "multiPairScan": bool(self.state.get("multiPairScan", True)),
            "maxOpenPositions": int(self.state.get("maxOpenPositions", 3)),
            "initialBalance": round(init_bal, 2),
            "cashUsdt": round(float(self.state["cashUsdt"]), 2),
            "equityUsdt": round(equity, 2),
            "totalPnlUsdt": round(total_pnl, 2),
            "totalPnlPct": round(total_pnl_pct, 2),
            "dailyPnlUsdt": round(daily_pnl, 2),
            "dailyPnlPct": round(daily_pnl_pct, 2),
            "maxDailyLossPct": self.state["maxDailyLossPct"],
            "killSwitchTriggered": self.state["killSwitchTriggered"],
            "killSwitchReason": self.state["killSwitchReason"],
            "winRatePct": win_rate,
            "totalClosedTrades": len(trades),
            "strategy": self.state["strategy"],
            "positions": positions_list,
            "trades": self._read_jsonl(TRADES_ARCHIVE, limit=200),
            "logs": self._read_jsonl(ACTIVITY_ARCHIVE, limit=200),
            "lifetimeTradeCount": len(self._read_jsonl(TRADES_ARCHIVE)),
            "lifetimeEventCount": len(self._read_jsonl(ACTIVITY_ARCHIVE)),
            "lastSignal": self.state["lastSignal"],
            "lastScan": self.state.get("lastScan", []),
            "lastIntel": self.state.get("lastIntel"),
            "autoRetrainHours": float(self.state.get("autoRetrainHours", 6.0)),
            "lastAutoRetrainAt": self.state.get("lastAutoRetrainAt"),
            "lastTickAt": self.state["lastTickAt"],
            "lastSource": self.state["lastSource"],
        }
