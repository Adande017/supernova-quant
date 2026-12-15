"""Multi-Source Live Market Intelligence Engine for Supernova Quant.

Aggregates real-time public market intelligence (zero API keys required):
  1. Google News RSS (Crypto & Macro headlines)
  2. Yahoo Finance RSS (BTC/ETH/SOL headlines)
  3. Alternative.me Crypto Fear & Greed Index (0-100 sentiment regime)
  4. Binance Futures Funding Rate (Short-squeeze / overcrowded long detector)
  5. Wikipedia Current Events / Macro Summary (major geopolitical/economic context)

Produces a cached Composite Sentiment Score [-100, +100] and directional guardrails
(`allowLong`, `allowShort`, `regime`) to prevent trading against major news shocks
or shorting into overcrowded short squeezes.
"""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

BULLISH_TERMS = {
    "surge": 2.0, "soar": 2.0, "rally": 1.8, "breakout": 1.8, "bullish": 1.8,
    "record high": 2.2, "all-time high": 2.2, "etf inflow": 2.2, "inflows": 1.6,
    "rate cut": 2.0, "dovish": 1.6, "approval": 1.8, "approved": 1.8, "adoption": 1.5,
    "rebound": 1.4, "recovery": 1.4, "jumps": 1.5, "gains": 1.2, "rise": 1.0,
    "rises": 1.0, "upbeat": 1.2, "accumulation": 1.5, "institutional": 1.3,
    "short squeeze": 1.8, "upgrade": 1.2, "partnership": 1.2, "stimulus": 1.6,
}

BEARISH_TERMS = {
    "crash": -2.4, "plunge": -2.2, "collapse": -2.4, "hack": -2.5, "hacked": -2.5,
    "exploit": -2.2, "bankrupt": -2.5, "bankruptcy": -2.5, "sec lawsuit": -2.2,
    "lawsuit": -1.6, "ban": -2.0, "banned": -2.0, "sell-off": -2.0, "selloff": -2.0,
    "bearish": -1.8, "dump": -1.8, "tumbles": -1.6, "slump": -1.6, "falls": -1.2,
    "drops": -1.2, "outflows": -1.6, "rate hike": -2.0, "hawkish": -1.6,
    "inflation shock": -2.0, "recession": -1.8, "liquidation": -1.5, "fear": -1.2,
    "warning": -1.1, "crackdown": -2.0, "fraud": -2.2, "sanctions": -1.5,
}

HEADERS = {"User-Agent": "SupernovaQuant/1.2 (+https://github.com/Adande017/supernova-quant)"}

_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
CACHE_TTL_SECONDS = 300.0  # Refresh every 5 minutes


def _score_headline(title: str) -> float:
    low = title.lower()
    score = 0.0
    for term, w in BULLISH_TERMS.items():
        if term in low:
            score += w
    for term, w in BEARISH_TERMS.items():
        if term in low:
            score += w
    return max(-3.0, min(3.0, score))


def _parse_rss(xml_text: str, source_name: str, limit: int = 8) -> list[dict]:
    items: list[dict] = []
    try:
        root = ET.fromstring(xml_text)
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if not title:
                continue
            sc = _score_headline(title)
            items.append(
                {
                    "source": source_name,
                    "title": title,
                    "link": link,
                    "published": pub,
                    "sentiment": round(sc, 2),
                }
            )
    except Exception:
        pass
    return items


async def _fetch_google_news(client: httpx.AsyncClient) -> list[dict]:
    url = "https://news.google.com/rss/search?q=(bitcoin+OR+crypto+OR+ethereum+OR+fed+rate)+when:1d&hl=en-US&gl=US&ceid=US:en"
    try:
        r = await client.get(url, headers=HEADERS, timeout=8.0)
        if r.status_code == 200:
            return _parse_rss(r.text, "Google News", limit=8)
    except Exception:
        pass
    return []


async def _fetch_yahoo_news(client: httpx.AsyncClient) -> list[dict]:
    url = "https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD,ETH-USD,SOL-USD&region=US&lang=en-US"
    try:
        r = await client.get(url, headers=HEADERS, timeout=8.0)
        if r.status_code == 200:
            return _parse_rss(r.text, "Yahoo Finance", limit=8)
    except Exception:
        pass
    return []


async def _fetch_fear_and_greed(client: httpx.AsyncClient) -> dict:
    try:
        r = await client.get("https://api.alternative.me/fng/?limit=2", headers=HEADERS, timeout=8.0)
        if r.status_code == 200:
            data = r.json().get("data", [])
            if data:
                latest = data[0]
                return {
                    "value": int(latest.get("value", 50)),
                    "classification": str(latest.get("value_classification", "Neutral")),
                    "source": "Alternative.me",
                }
    except Exception:
        pass
    return {"value": 50, "classification": "Neutral (Fallback)", "source": "Fallback"}


async def _fetch_funding_rates(client: httpx.AsyncClient) -> dict[str, float]:
    rates: dict[str, float] = {}
    wanted = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"}
    try:
        r = await client.get("https://fapi.binance.com/fapi/v1/premiumIndex", headers=HEADERS, timeout=8.0)
        if r.status_code == 200:
            for row in r.json():
                sym = row.get("symbol")
                if sym in wanted:
                    rates[sym] = round(float(row.get("lastFundingRate", 0.0)) * 100.0, 4)
    except Exception:
        pass
    return rates


async def _fetch_wikipedia_macro(client: httpx.AsyncClient) -> list[dict]:
    """Fetch Wikipedia 'In the News' headlines for major macro/geopolitical shock awareness."""
    now = datetime.now(timezone.utc)
    url = f"https://en.wikipedia.org/api/rest_v1/feed/featured/{now.year}/{now.month:02d}/{now.day:02d}"
    items: list[dict] = []
    try:
        r = await client.get(url, headers=HEADERS, timeout=8.0)
        if r.status_code == 200:
            news = r.json().get("news", [])
            for entry in news[:5]:
                story = re.sub(r"<[^>]+>", "", str(entry.get("story", ""))).strip()
                if not story:
                    continue
                sc = _score_headline(story)
                items.append(
                    {
                        "source": "Wikipedia",
                        "title": story[:180],
                        "link": "https://en.wikipedia.org/wiki/Portal:Current_events",
                        "published": now.strftime("%Y-%m-%d"),
                        "sentiment": round(sc, 2),
                    }
                )
    except Exception:
        pass
    return items


async def get_market_intel(force_refresh: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force_refresh and _CACHE["data"] is not None and (now - _CACHE["ts"]) < CACHE_TTL_SECONDS:
        return _CACHE["data"]

    async with httpx.AsyncClient(follow_redirects=True) as client:
        g_news, y_news, fng, funding, wiki = await asyncio.gather(
            _fetch_google_news(client),
            _fetch_yahoo_news(client),
            _fetch_fear_and_greed(client),
            _fetch_funding_rates(client),
            _fetch_wikipedia_macro(client),
        )

    all_headlines = g_news + y_news + wiki
    scored = [h["sentiment"] for h in all_headlines if h["sentiment"] != 0]
    avg_news = (sum(scored) / len(scored)) if scored else 0.0
    news_score = max(-50.0, min(50.0, avg_news * 22.0))

    fng_val = int(fng.get("value", 50))
    # Map Fear & Greed (0..100) to [-35..+35]
    fng_score = ((fng_val - 50.0) / 50.0) * 35.0

    # Average funding rate across major pairs (%)
    avg_funding = (sum(funding.values()) / len(funding)) if funding else 0.0
    # Extreme negative funding (< -0.02%) signals overcrowded shorts -> short-squeeze risk!
    short_squeeze_risk = (fng_val <= 22) or (avg_funding <= -0.025)
    euphoria_risk = (fng_val >= 82) or (avg_funding >= 0.06)

    composite = round(max(-100.0, min(100.0, news_score + fng_score)), 1)

    if short_squeeze_risk:
        regime = "SHORT_SQUEEZE_RISK"
    elif euphoria_risk:
        regime = "EUPHORIA_RISK"
    elif composite >= 18:
        regime = "BULLISH"
    elif composite <= -18:
        regime = "BEARISH"
    else:
        regime = "NEUTRAL"

    # Guardrails:
    # - Never SHORT into Extreme Fear / Short-Squeeze Risk or strongly bullish news!
    # - Never LONG into extreme bearish crash headlines (news_score <= -28) or Euphoria Risk!
    allow_short = (not short_squeeze_risk) and (news_score < 18.0)
    allow_long = (not euphoria_risk) and (news_score > -28.0)

    sources_active = []
    if g_news:
        sources_active.append(f"Google News ({len(g_news)})")
    if y_news:
        sources_active.append(f"Yahoo Finance ({len(y_news)})")
    if wiki:
        sources_active.append(f"Wikipedia ({len(wiki)})")
    if fng.get("source") != "Fallback":
        sources_active.append(f"Fear&Greed ({fng_val})")
    if funding:
        sources_active.append(f"Binance Funding ({len(funding)})")

    data = {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "sourcesActive": sources_active,
        "compositeScore": composite,
        "newsScore": round(news_score, 1),
        "fearGreed": fng,
        "fundingRatesPct": funding,
        "avgFundingPct": round(avg_funding, 4),
        "regime": regime,
        "allowLong": allow_long,
        "allowShort": allow_short,
        "guardrailNote": (
            "Shorting paused: Extreme Fear / Short-Squeeze risk detected."
            if not allow_short
            else (
                "Long entries paused: Severe bearish news or Euphoria risk."
                if not allow_long
                else f"Both sides open ({regime}, score {composite:+.1f})."
            )
        ),
        "headlines": all_headlines[:16],
    }
    _CACHE["ts"] = now
    _CACHE["data"] = data
    return data
