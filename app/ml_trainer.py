"""Supernova Quant ML Trainer & Systematic Forecast Engine.

Directly implements core quantitative methodologies from the Supernova Quant research library:
  1. Robert Carver (Systematic Trading): Multi-speed EWMAC forecasts scaled to [-20, +20] & Volatility Targeting.
  2. Marcos Lopez de Prado (Advances in Financial Machine Learning): Triple-Barrier labeling,
     Meta-Labeling probability filter, and Purged + Embargoed Walk-Forward Cross-Validation.
  3. David Aronson & Timothy Masters (Statistically Sound ML): Zero-leakage fold standardization
     and Monte Carlo Permutation p-value significance testing.
  4. Antti Ilmanen (Expected Returns) & Paul Wilmott (Quantitative Finance): Multi-factor blending
     (Trend + Momentum + Mean-Reversion + Volatility Regime) and volatility-capped risk sizing.
  5. COLT 1988 (Computational Learning Theory): L2-regularized low-capacity linear meta-learner
     to maximize out-of-sample generalization on noisy financial time series.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILE = MODEL_DIR / "supernova_model.json"

FEATURE_NAMES = [
    "ewmac_fast_8_32",
    "ewmac_med_16_64",
    "ewmac_slow_32_128",
    "rsi_14_norm",
    "bollinger_z_20",
    "ret_1_vol_norm",
    "ret_5_vol_norm",
    "vol_regime_ratio",
    "volume_z_20",
    "trend_dist_atr",
]

RESEARCH_CITATIONS = [
    {
        "title": "Systematic Trading (Robert Carver)",
        "url": "https://github.com/leoncuhk/awesome-quant-ai/blob/main/book%2FSystematic%20Trading%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems.md",
        "applied": "Multi-speed EWMAC(8/32, 16/64, 32/128) scaled forecasts [-20, +20], FDM blending, Volatility Targeting",
    },
    {
        "title": "Advances in Financial Machine Learning (Marcos Lopez de Prado)",
        "applied": "Triple-Barrier Labeling (PT/SL/Vertical), Meta-Labeling confidence filter, Purged & Embargoed Walk-Forward CV",
    },
    {
        "title": "Statistically Sound ML for Algorithmic Trading (Aronson & Masters)",
        "applied": "Strict in-fold scaling + 200-trial Monte Carlo Permutation p-value significance test",
    },
    {
        "title": "Expected Returns (Antti Ilmanen)",
        "applied": "Multi-factor signal blending (Trend Momentum + Mean-Reversion Z-Score + Volatility Regime)",
    },
    {
        "title": "Paul Wilmott on Quantitative Finance (Vol 1-3)",
        "applied": "Realized volatility estimation & volatility-capped fractional risk sizing",
    },
    {
        "title": "Python For Trading On Technical (Kanwar & Gupta)",
        "applied": "Vectorized EMA, Wilder RSI, Wilder ATR, Bollinger Band & Volume feature pipeline",
    },
    {
        "title": "COLT 1988 (MIT Computational Learning Theory)",
        "applied": "Strong L2 regularization & low-VC-dimension feature space to prevent overfitting",
    },
    {
        "title": "Political Economy and Public Finance",
        "applied": "Macro shock & liquidity regime protection via Volatility Regime filter & Daily Kill-Switch",
    },
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def compute_quant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Carver EWMAC forecasts and 10 stationary ML features with zero lookahead."""
    out = df.copy()
    close = out["close"].astype("float64")
    high = out["high"].astype("float64")
    low = out["low"].astype("float64")
    vol = out["volume"].astype("float64")

    # Log returns & realized volatility
    log_ret = np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    price_vol = close.diff().ewm(span=36, adjust=False).std().replace(0.0, np.nan).bfill().fillna(close * 0.01)
    ret_vol_short = log_ret.rolling(10, min_periods=5).std().replace(0.0, np.nan).bfill().fillna(0.005)
    ret_vol_long = log_ret.rolling(40, min_periods=10).std().replace(0.0, np.nan).bfill().fillna(0.005)

    # Carver EWMAC raw -> volatility standardized -> scaled to avg |10| -> capped [-20, +20]
    def _ewmac(fast: int, slow: int, scalar: float) -> pd.Series:
        raw = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
        norm = (raw / price_vol.replace(0.0, np.nan)).fillna(0.0) * scalar
        return norm.clip(-20.0, 20.0)

    ewmac_f = _ewmac(8, 32, 10.6)
    ewmac_m = _ewmac(16, 64, 7.5)
    ewmac_s = _ewmac(32, 128, 5.3)

    # Blended Carver forecast with Forecast Diversification Multiplier (FDM = 1.15)
    out["carver_forecast"] = ((0.40 * ewmac_f + 0.35 * ewmac_m + 0.25 * ewmac_s) * 1.15).clip(-20.0, 20.0)

    # Wilder's RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Wilder's ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().replace(0.0, np.nan).bfill()

    # Bollinger Z-Score(20)
    sma20 = close.rolling(20, min_periods=5).mean()
    std20 = close.rolling(20, min_periods=5).std().replace(0.0, np.nan).bfill().fillna(atr)
    bb_z = ((close - sma20) / std20).clip(-3.5, 3.5).fillna(0.0)

    # Log-Volume Z-Score(20)
    log_vol = np.log1p(vol.clip(lower=0.0))
    vol_mean = log_vol.rolling(20, min_periods=5).mean()
    vol_std = log_vol.rolling(20, min_periods=5).std().replace(0.0, np.nan).bfill().fillna(1.0)
    vol_z = ((log_vol - vol_mean) / vol_std).clip(-3.5, 3.5).fillna(0.0)

    # Trend EMA(50) distance in ATR units
    ema50 = close.ewm(span=50, adjust=False).mean()
    trend_dist = ((close - ema50) / atr).clip(-5.0, 5.0).fillna(0.0)

    out["atr_14"] = atr
    out["ewmac_fast_8_32"] = ewmac_f / 20.0
    out["ewmac_med_16_64"] = ewmac_m / 20.0
    out["ewmac_slow_32_128"] = ewmac_s / 20.0
    out["rsi_14_norm"] = (rsi - 50.0) / 50.0
    out["bollinger_z_20"] = bb_z / 3.0
    out["ret_1_vol_norm"] = (log_ret / ret_vol_short).clip(-4.0, 4.0).fillna(0.0) / 4.0
    out["ret_5_vol_norm"] = (np.log(close / close.shift(5)).fillna(0.0) / (ret_vol_short * math.sqrt(5))).clip(-4.0, 4.0) / 4.0
    out["vol_regime_ratio"] = ((ret_vol_short / ret_vol_long) - 1.0).clip(-2.0, 2.0).fillna(0.0)
    out["volume_z_20"] = vol_z / 3.0
    out["trend_dist_atr"] = trend_dist / 5.0
    return out


def triple_barrier_labels(
    df: pd.DataFrame,
    pt_mult: float = 2.2,
    sl_mult: float = 1.5,
    horizon: int = 16,
    fee_buffer: float = 0.0025,
) -> tuple[np.ndarray, np.ndarray]:
    """Marcos Lopez de Prado Triple-Barrier Method.

    Returns:
        labels: 1 if upper profit-take barrier hit first (or net positive timeout), 0 otherwise.
        fwd_returns: realized barrier return for each bar (used for permutation significance testing).
    """
    n = len(df)
    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    atrs = df["atr_14"].to_numpy(dtype=np.float64)

    labels = np.full(n, -1, dtype=np.int64)
    fwd_ret = np.zeros(n, dtype=np.float64)

    for i in range(n - horizon):
        entry = closes[i]
        atr = atrs[i]
        if entry <= 0 or atr <= 0 or np.isnan(atr):
            continue
        upper = entry + pt_mult * atr
        lower = entry - sl_mult * atr

        hit = 0
        realized = (closes[i + horizon] - entry) / entry - fee_buffer
        for j in range(i + 1, i + horizon + 1):
            if lows[j] <= lower:
                hit = -1
                realized = (lower - entry) / entry - fee_buffer
                break
            if highs[j] >= upper:
                hit = 1
                realized = (upper - entry) / entry - fee_buffer
                break

        if hit == 1 or (hit == 0 and realized > 0.0):
            labels[i] = 1
        else:
            labels[i] = 0
        fwd_ret[i] = realized

    return labels, fwd_ret


def _fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.2,
    lr: float = 0.12,
    epochs: int = 350,
) -> tuple[np.ndarray, float]:
    """Train a class-balanced L2-regularized Logistic Regression classifier via pure NumPy."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    pos = max(1.0, float(np.sum(y == 1)))
    neg = max(1.0, float(np.sum(y == 0)))
    sample_w = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))

    for _ in range(epochs):
        preds = _sigmoid(X @ w + b)
        err = (preds - y) * sample_w
        grad_w = (X.T @ err) / n + (l2_reg / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, float(b)


def _compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Rank-based ROC-AUC (no external ML package needed)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_prob) + 1, dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_supernova_model(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    source: str,
    pt_mult: float = 2.2,
    sl_mult: float = 1.5,
    horizon: int = 16,
    l2_reg: float = 1.5,
    n_folds: int = 4,
    prob_threshold: float = 0.54,
) -> dict[str, Any]:
    """Run Purged & Embargoed Walk-Forward CV + Permutation Significance Test and persist model."""
    if len(df) < 180:
        raise ValueError("Need at least 180 historical candles to train Supernova Quant ML model.")

    feat_df = compute_quant_features(df)
    labels, fwd_ret = triple_barrier_labels(feat_df, pt_mult=pt_mult, sl_mult=sl_mult, horizon=horizon)

    warmup = 60
    valid_mask = np.zeros(len(feat_df), dtype=bool)
    valid_mask[warmup : len(feat_df) - horizon] = True
    valid_mask &= labels >= 0

    X_all = feat_df.loc[valid_mask, FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_all = labels[valid_mask]
    r_all = fwd_ret[valid_mask]

    n_samples = len(y_all)
    if n_samples < 80:
        raise ValueError(f"Only {n_samples} labeled samples available; need at least 80.")

    # Purged & Embargoed Walk-Forward Cross-Validation (AFML Ch. 7)
    embargo = horizon + 4
    fold_size = n_samples // (n_folds + 1)
    oos_probs: list[float] = []
    oos_true: list[int] = []
    oos_rets: list[float] = []

    for k in range(1, n_folds + 1):
        val_start = k * fold_size
        val_end = min(n_samples, (k + 1) * fold_size)
        train_end = val_start - embargo
        if train_end < 40 or (val_end - val_start) < 10:
            continue

        X_tr, y_tr = X_all[:train_end], y_all[:train_end]
        X_va, y_va = X_all[val_start:val_end], y_all[val_start:val_end]
        r_va = r_all[val_start:val_end]

        # Strict in-fold standardization (Aronson & Masters zero-leakage rule)
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)

        w_fold, b_fold = _fit_logistic_l2((X_tr - mu) / sd, y_tr, l2_reg=l2_reg)
        probs = _sigmoid(((X_va - mu) / sd) @ w_fold + b_fold)

        oos_probs.extend(probs.tolist())
        oos_true.extend(y_va.tolist())
        oos_rets.extend(r_va.tolist())

    oos_p = np.array(oos_probs, dtype=np.float64)
    oos_y = np.array(oos_true, dtype=np.int64)
    oos_r = np.array(oos_rets, dtype=np.float64)

    oos_pred = (oos_p >= prob_threshold).astype(np.int64)
    oos_acc = float(np.mean(oos_pred == oos_y)) * 100.0 if len(oos_y) else 0.0
    oos_auc = _compute_auc(oos_y, oos_p)
    taken = oos_pred == 1
    taken_count = int(np.sum(taken))
    oos_precision = float(np.mean(oos_y[taken] == 1)) * 100.0 if taken_count > 0 else 0.0
    oos_mean_ret = float(np.mean(oos_r[taken])) if taken_count > 0 else 0.0
    oos_cum_ret_pct = float(np.sum(oos_r[taken])) * 100.0 if taken_count > 0 else 0.0

    # Monte Carlo Permutation Significance Test (Aronson & Masters)
    rng = np.random.default_rng(42)
    n_perm = 200
    if taken_count > 0:
        beat = 0
        for _ in range(n_perm):
            perm_idx = rng.choice(len(oos_r), size=taken_count, replace=False)
            if float(np.mean(oos_r[perm_idx])) >= oos_mean_ret:
                beat += 1
        p_value = (beat + 1) / (n_perm + 1)
    else:
        p_value = 1.0

    # Fit final production model on all available labeled data
    mu_full = X_all.mean(axis=0)
    sd_full = X_all.std(axis=0)
    sd_full = np.where(sd_full < 1e-8, 1.0, sd_full)
    w_full, b_full = _fit_logistic_l2((X_all - mu_full) / sd_full, y_all, l2_reg=l2_reg)

    importances = sorted(
        [
            {"feature": name, "weight": round(float(weight), 4), "absWeight": round(abs(float(weight)), 4)}
            for name, weight in zip(FEATURE_NAMES, w_full)
        ],
        key=lambda x: x["absWeight"],
        reverse=True,
    )

    artifact = {
        "project": "Supernova Quant",
        "version": "1.0.0",
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol.upper(),
        "interval": interval,
        "source": source,
        "samples": int(n_samples),
        "positiveRatePct": round(float(np.mean(y_all == 1)) * 100.0, 2),
        "params": {
            "ptMult": pt_mult,
            "slMult": sl_mult,
            "horizon": horizon,
            "l2Reg": l2_reg,
            "embargoBars": embargo,
            "probThreshold": prob_threshold,
        },
        "validation": {
            "method": "Purged & Embargoed Walk-Forward CV (AFML Ch. 7)",
            "oosSamples": int(len(oos_y)),
            "oosSignalsTaken": taken_count,
            "oosAccuracyPct": round(oos_acc, 2),
            "oosPrecisionPct": round(oos_precision, 2),
            "oosAuc": round(oos_auc, 3),
            "oosCumReturnPct": round(oos_cum_ret_pct, 2),
            "permutationPValue": round(float(p_value), 4),
            "statisticallySignificant": bool(p_value < 0.10 and oos_cum_ret_pct > 0),
        },
        "featureNames": FEATURE_NAMES,
        "scalerMean": [round(float(v), 6) for v in mu_full],
        "scalerStd": [round(float(v), 6) for v in sd_full],
        "weights": [round(float(v), 6) for v in w_full],
        "bias": round(float(b_full), 6),
        "featureImportance": importances,
        "references": RESEARCH_CITATIONS,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def load_supernova_model() -> dict[str, Any] | None:
    if not MODEL_FILE.exists():
        return None
    try:
        return json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def predict_latest_meta_signal(df: pd.DataFrame, model: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score the latest candle using Carver Combined Forecast + trained Supernova ML Meta-Labeler."""
    feat_df = compute_quant_features(df)
    last = feat_df.iloc[-1]
    carver_forecast = round(float(last["carver_forecast"]), 2)

    m = model if model is not None else load_supernova_model()
    if not m:
        return {
            "modelTrained": False,
            "carverForecast": carver_forecast,
            "mlProbability": None,
            "metaApproved": True,
            "volTargetScalar": 1.0,
            "summary": f"Carver Forecast: {carver_forecast:+.1f}/20 (ML Meta-Model not yet trained)",
        }

    x = np.array([float(last[name]) for name in m["featureNames"]], dtype=np.float64)
    mu = np.array(m["scalerMean"], dtype=np.float64)
    sd = np.array(m["scalerStd"], dtype=np.float64)
    w = np.array(m["weights"], dtype=np.float64)
    b = float(m["bias"])

    prob = float(_sigmoid(np.array([float(((x - mu) / sd) @ w + b)]))[0])
    threshold = float(m.get("params", {}).get("probThreshold", 0.54))
    approved = prob >= threshold and carver_forecast > 0
    short_prob = 1.0 - prob
    short_approved = short_prob >= threshold and carver_forecast < 0

    # Carver Volatility-Target scalar (0.5x to 1.5x based on volatility regime)
    vol_regime = float(last["vol_regime_ratio"])
    vol_scalar = round(float(np.clip(1.0 / (1.0 + max(-0.4, vol_regime)), 0.5, 1.5)), 2)

    return {
        "modelTrained": True,
        "trainedAt": m.get("trainedAt"),
        "trainedSymbol": m.get("symbol"),
        "carverForecast": carver_forecast,
        "mlProbability": round(prob * 100.0, 1),
        "shortProbability": round(short_prob * 100.0, 1),
        "probThreshold": round(threshold * 100.0, 1),
        "metaApproved": approved,
        "shortMetaApproved": short_approved,
        "volTargetScalar": vol_scalar,
        "summary": (
            f"Carver Forecast: {carver_forecast:+.1f}/20 · "
            f"AFML Long: {prob*100:.1f}% / Short: {short_prob*100:.1f}% (min {threshold*100:.0f}%) · "
            f"Vol-Target: {vol_scalar:.2f}x"
        ),
    }
