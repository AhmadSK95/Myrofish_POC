"""Market data layer. Pulls live price + recent news for any ticker."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import yfinance as yf


@dataclass
class MarketSnapshot:
    ticker: str
    name: str
    price: float
    prev_close: float
    pct_change: float
    volume: int
    market_cap: float | None
    pe_ratio: float | None
    fifty_two_week_high: float | None
    fifty_two_week_low: float | None
    headlines: list[dict]
    fetched_at: str

    def as_prompt_block(self) -> str:
        change_arrow = "▲" if self.pct_change >= 0 else "▼"
        lines = [
            f"TICKER: {self.ticker} ({self.name})",
            f"PRICE: ${self.price:.2f} {change_arrow} {self.pct_change:+.2f}% today",
            f"PREV CLOSE: ${self.prev_close:.2f}",
            f"VOLUME: {self.volume:,}",
        ]
        if self.market_cap:
            lines.append(f"MARKET CAP: ${self.market_cap/1e9:.1f}B")
        if self.pe_ratio:
            lines.append(f"P/E: {self.pe_ratio:.1f}")
        if self.fifty_two_week_high and self.fifty_two_week_low:
            lines.append(
                f"52W RANGE: ${self.fifty_two_week_low:.2f} – ${self.fifty_two_week_high:.2f}"
            )
        lines.append("")
        lines.append("RECENT HEADLINES:")
        if self.headlines:
            for h in self.headlines[:6]:
                lines.append(f"  • {h['title']} ({h.get('publisher', '?')})")
        else:
            lines.append("  (no recent headlines available)")
        return "\n".join(lines)


def fetch_snapshot(ticker: str) -> MarketSnapshot:
    """Fetch live data for a ticker. Raises ValueError if not found."""
    t = yf.Ticker(ticker)
    info = t.info or {}
    if not info or info.get("regularMarketPrice") is None:
        # Fallback to fast_info
        fast = t.fast_info
        price = getattr(fast, "last_price", None)
        if price is None:
            raise ValueError(f"Ticker '{ticker}' not found or has no price data.")
        prev = getattr(fast, "previous_close", price)
        vol = getattr(fast, "last_volume", 0) or 0
        name = ticker
        mcap = getattr(fast, "market_cap", None)
        pe = None
        hi = getattr(fast, "year_high", None)
        lo = getattr(fast, "year_low", None)
    else:
        price = float(info.get("regularMarketPrice"))
        prev = float(info.get("regularMarketPreviousClose", price))
        vol = int(info.get("regularMarketVolume", 0) or 0)
        name = info.get("shortName") or info.get("longName") or ticker
        mcap = info.get("marketCap")
        pe = info.get("trailingPE")
        hi = info.get("fiftyTwoWeekHigh")
        lo = info.get("fiftyTwoWeekLow")

    pct = ((price - prev) / prev * 100.0) if prev else 0.0

    raw_news = []
    try:
        raw_news = t.news or []
    except Exception:
        raw_news = []

    headlines: list[dict] = []
    for item in raw_news[:10]:
        content = item.get("content") or item
        title = content.get("title") if isinstance(content, dict) else None
        if not title:
            title = item.get("title")
        if not title:
            continue
        publisher = None
        if isinstance(content, dict):
            provider = content.get("provider") or {}
            if isinstance(provider, dict):
                publisher = provider.get("displayName")
        publisher = publisher or item.get("publisher") or "?"
        headlines.append({"title": title, "publisher": publisher})

    return MarketSnapshot(
        ticker=ticker.upper(),
        name=name,
        price=float(price),
        prev_close=float(prev),
        pct_change=float(pct),
        volume=int(vol),
        market_cap=float(mcap) if mcap else None,
        pe_ratio=float(pe) if pe else None,
        fifty_two_week_high=float(hi) if hi else None,
        fifty_two_week_low=float(lo) if lo else None,
        headlines=headlines,
        fetched_at=datetime.now(timezone.utc).isoformat(),
    )
