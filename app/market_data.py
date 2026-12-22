"""Resilient multi-exchange public crypto OHLCV & ticker fetcher (zero API keys required)."""

from __future__ import annotations

import httpx
import pandas as pd

SUPPORTED_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
]

FOREX_SYMBOLS = [
    "EURUSD=X",
    "GBPUSD=X",
    "USDJPY=X",
    "AUDUSD=X",
    "USDCAD=X",
    "USDCHF=X",
    "USDNPR=X",
    "GC=F",
]

ALL_SYMBOLS = SUPPORTED_SYMBOLS + FOREX_SYMBOLS

SUPPORTED_INTERVALS = ["1m", "5m", "15m", "1h", "4h", "1d"]

BYBIT_INTERVAL_MAP = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

KRAKEN_PAIR_MAP = {
    "BTCUSDT": "XBTUSDT",
    "ETHUSDT": "ETHUSDT",
    "SOLUSDT": "SOLUSDT",
    "XRPUSDT": "XRPUSDT",
    "DOGEUSDT": "XDGUSDT",
    "BNBUSDT": "BNBUSDT",
}

KRAKEN_INTERVAL_MAP = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def _to_dataframe(rows: list[dict], source: str) -> tuple[pd.DataFrame, str]:
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Empty OHLCV dataset returned.")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("int64")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp").reset_index(drop=True)
    return df, source


async def _fetch_binance(client: httpx.AsyncClient, symbol: str, interval: str, limit: int) -> tuple[pd.DataFrame, str]:
    for host in ("https://api.binance.com", "https://data-api.binance.vision"):
        try:
            res = await client.get(
                f"{host}/api/v3/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
            )
            if res.status_code != 200:
                continue
            raw = res.json()
            if not isinstance(raw, list) or not raw:
                continue
            rows = [
                {
                    "timestamp": int(k[0]),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
                for k in raw
            ]
            return _to_dataframe(rows, "Binance")
        except Exception:
            continue
    raise RuntimeError("Binance public endpoints unavailable")


async def _fetch_bybit(client: httpx.AsyncClient, symbol: str, interval: str, limit: int) -> tuple[pd.DataFrame, str]:
    res = await client.get(
        "https://api.bybit.com/v5/market/kline",
        params={
            "category": "spot",
            "symbol": symbol,
            "interval": BYBIT_INTERVAL_MAP.get(interval, "15"),
            "limit": min(limit, 1000),
        },
    )
    res.raise_for_status()
    payload = res.json()
    raw = payload.get("result", {}).get("list", [])
    if not raw:
        raise RuntimeError("Bybit returned empty klines")
    rows = [
        {
            "timestamp": int(k[0]),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        }
        for k in raw
    ]
    return _to_dataframe(rows, "Bybit")


async def _fetch_kraken(client: httpx.AsyncClient, symbol: str, interval: str, limit: int) -> tuple[pd.DataFrame, str]:
    pair = KRAKEN_PAIR_MAP.get(symbol, symbol)
    res = await client.get(
        "https://api.kraken.com/0/public/OHLC",
        params={"pair": pair, "interval": KRAKEN_INTERVAL_MAP.get(interval, 15)},
    )
    res.raise_for_status()
    payload = res.json()
    result = payload.get("result", {})
    series_key = next((k for k in result.keys() if k != "last"), None)
    if not series_key:
        raise RuntimeError("Kraken returned no pair series")
    raw = result[series_key][-limit:]
    rows = [
        {
            "timestamp": int(k[0]) * 1000,
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[6]),
        }
        for k in raw
    ]
    return _to_dataframe(rows, "Kraken")


async def _fetch_yahoo_forex(client: httpx.AsyncClient, symbol: str, interval: str, limit: int) -> tuple[pd.DataFrame, str]:
    yf_interval_map = {
        "1m": ("1m", "5d"),
        "5m": ("5m", "5d"),
        "15m": ("15m", "1mo"),
        "1h": ("1h", "3mo"),
        "4h": ("1h", "3mo"),
        "1d": ("1d", "2y"),
    }
    yf_iv, yf_range = yf_interval_map.get(interval, ("1h", "1mo"))
    res = await client.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"range": yf_range, "interval": yf_iv},
    )
    res.raise_for_status()
    result = res.json()["chart"]["result"][0]
    ts = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    rows = []
    for t, o, h, l, c, v in zip(
        ts,
        quote.get("open") or [],
        quote.get("high") or [],
        quote.get("low") or [],
        quote.get("close") or [],
        quote.get("volume") or [0] * len(ts),
    ):
        if o is None or h is None or l is None or c is None:
            continue
        rows.append({
            "timestamp": int(t) * 1000,
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": float(v or 0.0),
        })
    return _to_dataframe(rows[-limit:], "Yahoo-Forex")


async def fetch_ohlcv(symbol: str = "BTCUSDT", interval: str = "15m", limit: int = 240) -> tuple[pd.DataFrame, str]:
    clean_symbol = symbol.upper().strip()
    if clean_symbol not in ALL_SYMBOLS:
        raise ValueError(f"Unsupported symbol '{clean_symbol}'. Choose from {', '.join(ALL_SYMBOLS)}.")
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from {', '.join(SUPPORTED_INTERVALS)}.")
    bounded_limit = max(60, min(int(limit), 1000))

    if clean_symbol in FOREX_SYMBOLS:
        async with httpx.AsyncClient(timeout=12.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            return await _fetch_yahoo_forex(client, clean_symbol, interval, bounded_limit)

    async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "CryptoTrendBot/1.0"}) as client:
        errors: list[str] = []
        for fetcher in (_fetch_binance, _fetch_bybit, _fetch_kraken):
            try:
                return await fetcher(client, clean_symbol, interval, bounded_limit)
            except Exception as exc:
                errors.append(str(exc))
        raise RuntimeError(f"All public crypto exchanges failed: {'; '.join(errors)}")


async def fetch_tickers() -> list[dict]:
    """Return latest 24h price & percent change for all supported symbols."""
    async with httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "CryptoTrendBot/1.0"}) as client:
        for host in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                symbols_param = "[" + ",".join(f'"{s}"' for s in SUPPORTED_SYMBOLS) + "]"
                res = await client.get(f"{host}/api/v3/ticker/24hr", params={"symbols": symbols_param})
                if res.status_code == 200:
                    data = res.json()
                    if isinstance(data, list) and data:
                        return [
                            {
                                "symbol": item["symbol"],
                                "price": float(item["lastPrice"]),
                                "changePct24h": round(float(item["priceChangePercent"]), 2),
                                "high24h": float(item["highPrice"]),
                                "low24h": float(item["lowPrice"]),
                                "volume24h": round(float(item["quoteVolume"]), 0),
                                "source": "Binance",
                            }
                            for item in data
                        ]
            except Exception:
                continue

        # Fallback: Bybit spot tickers
        try:
            res = await client.get("https://api.bybit.com/v5/market/tickers", params={"category": "spot"})
            if res.status_code == 200:
                items = res.json().get("result", {}).get("list", [])
                wanted = {s: None for s in SUPPORTED_SYMBOLS}
                for item in items:
                    sym = item.get("symbol")
                    if sym in wanted:
                        wanted[sym] = {
                            "symbol": sym,
                            "price": float(item["lastPrice"]),
                            "changePct24h": round(float(item.get("price24hPcnt", 0)) * 100, 2),
                            "high24h": float(item.get("highPrice24h", 0)),
                            "low24h": float(item.get("lowPrice24h", 0)),
                            "volume24h": round(float(item.get("turnover24h", 0)), 0),
                            "source": "Bybit",
                        }
                out = [v for v in wanted.values() if v is not None]
                if out:
                    return out
        except Exception:
            pass

    return []
