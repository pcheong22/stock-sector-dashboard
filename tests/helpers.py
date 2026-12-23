"""Synthetic inputs shared by the offline tests (no network needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import all_fetch_symbols


def synthetic_prices(end: str = "2026-03-31", periods: int = 300, symbols=None, seed: int = 7) -> pd.DataFrame:
    """Random-walk daily closes for every fetch symbol, in data_fetch's long format."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=periods)
    frames = []
    for symbol in symbols or all_fetch_symbols():
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
        frames.append(pd.DataFrame({
            "Date": dates, "Ticker": symbol, "Open": close, "High": close * 1.01,
            "Low": close * 0.99, "Close": close, "Volume": 1_000_000,
        }))
    return pd.concat(frames, ignore_index=True)
