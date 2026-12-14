# Supernova Quant — Research Library & Quantitative Foundations

This document catalogs the quantitative finance, systematic trading, machine learning, and economics references integrated into **Supernova Quant**, along with how each reference directly informs the trading engine (`app/strategy.py`, `app/ml_trainer.py`, `app/paper_broker.py`).

> **Note on Copyrighted Local Books:** Full `.pdf` and `.epub` textbooks are stored locally on the author's workstation in `references/local-library/` (excluded from Git via `.gitignore`) to respect copyright and repository size limits. All algorithmic implementations, reading references, and trained model artifacts are tracked in this repository.

---

## Online Reference
1. **Robert Carver — *Systematic Trading: A Unique New Method for Designing Trading and Investing Systems* (Reading Notes)**
   - Link: https://github.com/leoncuhk/awesome-quant-ai/blob/main/book%2FSystematic%20Trading%20A%20unique%20new%20method%20for%20designing%20trading%20and%20investing%20systems.md
   - **Implemented in Supernova Quant:**
     - Multi-speed volatility-standardized **EWMAC** forecasts (`8/32`, `16/64`, `32/128`), scaled to average `|forecast| = 10` and capped at `[-20, +20]`.
     - **Forecast Diversification Multiplier (FDM)** blending across trend speeds.
     - **Volatility Targeting** (inverse realized-volatility position scaling) and **Drawdown Kill-Switch** discipline.

---

## Local Quantitative Library (`references/local-library/`)

2. **Marcos M. López de Prado — *Advances in Financial Machine Learning*** (`epub`)
   - **Implemented in Supernova Quant:**
     - **Triple-Barrier Labeling** (`app/ml_trainer.py`): Upper Profit-Take barrier (`pt_mult × ATR`), Lower Stop-Loss barrier (`sl_mult × ATR`), and Vertical Time barrier (`horizon` bars).
     - **Meta-Labeling**: L2-regularized probabilistic meta-classifier predicting `P(profitable trade | market state)` to filter primary trend/momentum entries.
     - **Purged & Embargoed Walk-Forward Cross-Validation**: Enforces a purge/embargo gap between training and validation folds so overlapping barrier labels cannot leak across splits.

3. **David Aronson & Timothy Masters — *Statistically Sound Machine Learning for Algorithmic Trading of Financial Instruments*** (`pdf`)
   - **Implemented in Supernova Quant:**
     - Strictly out-of-sample walk-forward evaluation with scalers fit **only** on each training fold (zero lookahead / data-snooping leakage).
     - **Monte Carlo Permutation Test** (`200` shuffles) computing an empirical **p-value** to test whether out-of-sample predictions beat random chance.

4. **Antti Ilmanen — *Expected Returns: An Investor's Guide to Harvesting Market Rewards*** (`pdf`)
   - **Implemented in Supernova Quant:**
     - Multi-factor alpha blending combining **Trend Momentum** (multi-horizon EWMAC), **Mean-Reversion** (Bollinger Z-Score), and **Volatility Regime** filters.

5. **Paul Wilmott — *Paul Wilmott on Quantitative Finance, Vol 1–3 (2nd Ed)*** (`pdf`)
   - **Implemented in Supernova Quant:**
     - Realized volatility estimation, ATR-based risk budgeting, and **Fractional Kelly / Volatility-Capped Sizing** to prevent ruin during fat-tailed crypto regimes.

6. **Puneet Kanwar & Anjana Gupta — *Python For Trading On Technical: A Step Towards Systematic Trading*** (`epub`)
   - **Implemented in Supernova Quant:**
     - Vectorized Pandas/NumPy technical indicator pipeline (EMA crossovers, Wilder's RSI, Wilder's ATR, Bollinger Bands, Volume Z-Score) and automated backtest metrics (Win Rate, Profit Factor, Sharpe Ratio, Max Drawdown).

7. **MIT — *Proceedings of the 1988 Workshop on Computational Learning Theory (COLT 1988)*** (`pdf`)
   - **Implemented in Supernova Quant:**
     - PAC-learning / generalization discipline: controlling model capacity via strong **L2 regularization** (`lambda`) and low-dimensional, economically meaningful features to combat overfitting on noisy financial time series.

8. ***Political Economy and Public Finance: The Role of Political Economy in the Theory and Practice of Public Economics*** (`pdf`)
   - **Implemented in Supernova Quant:**
     - Macro-regime awareness & capital preservation: recognizing that monetary policy, fiscal shocks, and liquidity regimes cause sudden structural breaks in crypto markets—motivating the mandatory **Max Daily Drawdown Kill-Switch** and volatility regime feature.
