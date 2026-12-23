"""
Daily data pull (free price data via Yahoo Finance / yfinance).

Pulls enough trailing history (default ~14 months) to compute all the
features in features.py (12M returns, 52-week hi/lo, 63-day trend, etc.)
for every ticker in the universe, plus the market benchmark and sector
ETFs needed for relative-return features.

Everything downstream only consumes the long-format DataFrame returned by
`fetch_price_history`, so the vendor can be swapped without touching
anything else.

Two safeguards live here because the store is append-only and a bad day
can never be quietly fixed later:

* `clean_price_history` drops incomplete bars (Yahoo sometimes returns the
  newest row with a missing close), so they can never reach the features.
* `drop_unfinished_session` ignores a bar dated today until the New York
  session has closed, so an early or mid-day run cannot store a partial day.
* `check_price_history` decides which date the data is actually complete
  for, and refuses to continue when the benchmark, a sector ETF, or more
  than a handful of tickers have no bar on that date.
"""

from __future__ import annotations

from datetime import datetime, time as clock
import logging
import time
from zoneinfo import ZoneInfo

import pandas as pd

from config import (
    MARKET_BENCHMARK,
    MAX_MISSING_TICKERS,
    SECTOR_ETFS,
    all_fetch_symbols,
    all_tickers,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("data_fetch")

LOOKBACK_PERIOD = "14mo"  # comfortably covers a trailing 252-trading-day window
BACKFILL_PERIOD = "3y"    # used when filling old gaps, so 12M features exist
MARKET_TZ = ZoneInfo("America/New_York")
SESSION_FINAL_AT = clock(16, 5)  # regular close plus a few minutes for the closing print
PRICE_COLUMNS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]


class DataQualityError(RuntimeError):
    """The fetched prices are not complete enough to store a day from."""


def clean_price_history(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates and drop bars that have no usable close."""
    out = prices.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.normalize()
    close = pd.to_numeric(out["Close"], errors="coerce")
    bad = close.isna() | (close <= 0)
    if bad.any():
        worst = out.loc[bad, "Date"].value_counts().sort_index().tail(3)
        log.warning(
            "Dropped %d bar(s) with no usable close; most recent: %s",
            int(bad.sum()),
            {d.strftime("%Y-%m-%d"): int(n) for d, n in worst.items()},
        )
    out = out.loc[~bad]
    out = out.drop_duplicates(subset=["Ticker", "Date"], keep="last")
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def drop_unfinished_session(prices: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Remove bars dated today (New York) when the session cannot be final yet.

    A run before or during market hours would otherwise store a pre-market or
    half-finished bar as that day's close -- permanently, since the store is
    append-only.
    """
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    if now.time() >= SESSION_FINAL_AT:
        return prices
    today = pd.Timestamp(now.date())
    unfinished = prices["Date"] >= today
    if unfinished.any():
        log.warning(
            "Ignoring %d bar(s) dated %s: it is %s in New York and the session is not final.",
            int(unfinished.sum()), today.date(), now.strftime("%H:%M"),
        )
    return prices.loc[~unfinished].reset_index(drop=True)


def trading_dates(prices: pd.DataFrame) -> list[pd.Timestamp]:
    """Trading calendar implied by the benchmark's own complete bars."""
    bench = prices.loc[prices["Ticker"] == MARKET_BENCHMARK, "Date"]
    return sorted(pd.to_datetime(bench).dt.normalize().unique())


def check_price_history(
    prices: pd.DataFrame, as_of=None
) -> tuple[pd.Timestamp, list[str]]:
    """
    Decide which date `prices` is complete for and who is missing on it.

    Returns (as_of, missing_tickers). `as_of` defaults to the benchmark's
    newest complete bar. Raises DataQualityError when the benchmark or any
    sector ETF has no bar on that date, or when more than
    MAX_MISSING_TICKERS universe tickers have none.
    """
    calendar = trading_dates(prices)
    if not calendar:
        raise DataQualityError(f"No complete {MARKET_BENCHMARK} bars were fetched.")
    as_of = calendar[-1] if as_of is None else pd.Timestamp(as_of).normalize()
    if as_of not in calendar:
        raise DataQualityError(
            f"{as_of.date()} is not a trading date in the fetched {MARKET_BENCHMARK} history."
        )

    newest = pd.to_datetime(prices["Date"]).max()
    if newest > calendar[-1]:
        log.warning(
            "Some symbols have a %s bar but %s does not yet; treating %s as the latest "
            "complete date. The newer date will be picked up by a later run.",
            newest.date(), MARKET_BENCHMARK, calendar[-1].date(),
        )

    have = set(prices.loc[prices["Date"] == as_of, "Ticker"])
    missing_refs = sorted(set(SECTOR_ETFS.values()) - have)
    if missing_refs:
        raise DataQualityError(
            f"Sector ETF(s) have no complete bar for {as_of.date()}: {missing_refs}"
        )
    missing = sorted(set(all_tickers()) - have)
    if len(missing) > MAX_MISSING_TICKERS:
        raise DataQualityError(
            f"{len(missing)} universe tickers have no complete bar for {as_of.date()} "
            f"(limit {MAX_MISSING_TICKERS}): {missing}"
        )
    return as_of, missing


def fetch_price_history(symbols: list[str] | None = None, period: str = LOOKBACK_PERIOD) -> pd.DataFrame:
    """
    Pull daily OHLCV history for the given symbols (default: full universe
    + benchmark + sector ETFs).

    Returns a long-format DataFrame:
        columns = [Date, Ticker, Open, High, Low, Close, Volume]
    sorted by Ticker, Date, with incomplete bars removed. Close is the
    adjusted close (auto_adjust=True), which is what we want for return
    calculations across splits/dividends.
    """
    import yfinance as yf  # imported here so offline tests never need it

    symbols = symbols or all_fetch_symbols()
    log.info("Fetching %d symbols over period=%s", len(symbols), period)

    frames = []
    failed = []
    # yfinance can batch-download, but per-symbol calls are more robust to
    # one bad ticker poisoning the whole batch -- acceptable tradeoff for a
    # universe this size run once a day.
    for sym in symbols:
        for attempt in range(3):
            try:
                df = yf.Ticker(sym).history(period=period, auto_adjust=True)
                if df is None or df.empty:
                    raise ValueError("empty history")
                df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
                df["Ticker"] = sym
                # yfinance returns tz-aware timestamps; normalize to plain date
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
                frames.append(df)
                break
            except Exception as e:
                if attempt == 2:
                    log.warning("Failed to fetch %s after 3 attempts: %s", sym, e)
                    failed.append(sym)
                else:
                    time.sleep(1 + attempt)

    if failed:
        log.warning("Symbols with no data this run: %s", failed)

    if not frames:
        raise DataQualityError("No price data fetched for any symbol -- check network/connectivity.")

    out = pd.concat(frames, ignore_index=True)[PRICE_COLUMNS]
    return drop_unfinished_session(clean_price_history(out))


if __name__ == "__main__":
    df = fetch_price_history()
    latest, missing = check_price_history(df)
    print(df.tail())
    print(f"\nFetched {df['Ticker'].nunique()} tickers; complete through {latest.date()}; missing: {missing}")
