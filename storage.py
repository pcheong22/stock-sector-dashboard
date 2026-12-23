"""
Append-only historical storage layer.

This database -- not the model, not the dashboard UI -- is the project's
most valuable long-term asset (per the handoff doc). Every daily run adds
new rows; nothing is ever overwritten or deleted by normal operation.

Schema (per ticker per day), matching the handoff doc exactly:
    Date, Ticker, Sector, GlobalScore, SectorScore, Price,
    <engineered feature columns...>, ModelVersion, CorporateActionNote

Stored as a single partitioned Parquet dataset (partitioned by Date) for
efficient append + later analytical queries. A flat CSV mirror of the
full history is also maintained for easy manual inspection -- drop the
CSV mirror later if the dataset gets large; the Parquet store is the
source of truth.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from features import FEATURE_COLUMNS

log = logging.getLogger("storage")

# Override via the STOCK_DASH_DATA_DIR env var to point this at, e.g., a
# mounted Google Drive folder in Colab so history survives across sessions.
DATA_DIR = Path(os.environ.get("STOCK_DASH_DATA_DIR", Path(__file__).parent / "data"))
PARQUET_DIR = DATA_DIR / "history_parquet"
CSV_MIRROR = DATA_DIR / "history.csv"

SCHEMA_COLUMNS = (
    ["Date", "Ticker", "Sector", "GlobalScore", "SectorScore", "Price"]
    + FEATURE_COLUMNS
    + ["ModelVersion", "CorporateActionNote"]
)


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "CorporateActionNote" not in df.columns:
        df["CorporateActionNote"] = pd.NA  # nullable text field, per handoff doc
    df["CorporateActionNote"] = df["CorporateActionNote"].astype("string")
    missing = [c for c in SCHEMA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot store rows missing required schema columns: {missing}")
    return df[SCHEMA_COLUMNS]


def append_daily_run(scored: pd.DataFrame) -> int:
    """
    Append one day's scored output to the historical store.

    Refuses to silently double-write: if rows for this Date already exist,
    raises -- re-running a day's pipeline should be a deliberate, explicit
    overwrite (use `overwrite_date` below), not an accidental append that
    duplicates history.

    Returns the number of rows written.
    """
    df = _ensure_schema(scored)
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing_dates = set()
    if PARQUET_DIR.exists():
        existing = read_history(columns=["Date"])
        existing_dates = set(existing["Date"].unique()) if not existing.empty else set()

    incoming_dates = set(df["Date"].unique())
    clash = incoming_dates & existing_dates
    if clash:
        raise ValueError(
            f"Refusing to append: data already exists for {sorted(str(d.date()) for d in clash)}. "
            f"Use overwrite_date() if you intentionally want to redo a day."
        )

    df.to_parquet(PARQUET_DIR, partition_cols=["Date"], index=False)
    _append_csv_mirror(df)
    log.info("Appended %d rows for date(s): %s", len(df), sorted(str(d.date()) for d in incoming_dates))
    return len(df)


def overwrite_date(scored: pd.DataFrame, date) -> int:
    """Deliberately replace an existing day's rows (e.g. correcting a bad run)."""
    date = pd.to_datetime(date).normalize()
    df = _ensure_schema(scored)
    df["Date"] = date

    if PARQUET_DIR.exists():
        existing = read_history()
        existing = existing[existing["Date"] != date]
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Full rewrite of the partitioned dataset -- fine at Phase-1 data volumes.
    import shutil
    if PARQUET_DIR.exists():
        shutil.rmtree(PARQUET_DIR)
    combined.to_parquet(PARQUET_DIR, partition_cols=["Date"], index=False)
    _write_csv_mirror(combined)
    log.info("Overwrote %d rows for date %s", len(df), date.date())
    return len(df)


def _write_csv_mirror(df: pd.DataFrame) -> None:
    """Write the mirror in one canonical form: ISO dates, sorted by Date/Ticker."""
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], format="mixed").dt.normalize()
    out = out.drop_duplicates(subset=["Date", "Ticker"], keep="last")
    out = out.sort_values(["Date", "Ticker"])[SCHEMA_COLUMNS]
    temp = CSV_MIRROR.with_suffix(".csv.tmp")
    out.to_csv(temp, index=False, date_format="%Y-%m-%d")
    os.replace(temp, CSV_MIRROR)


def _append_csv_mirror(df: pd.DataFrame) -> None:
    if CSV_MIRROR.exists():
        existing = pd.read_csv(CSV_MIRROR)
        df = pd.concat([existing, df.astype(object)], ignore_index=True)
    _write_csv_mirror(df)


def _dataset_schema():
    """One schema for every partition.

    CorporateActionNote is all-null on most days, and Parquet stores an
    all-null column as type "null". Without an explicit schema, a later day
    that does carry a note cannot be read back alongside the earlier ones.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    schema = ds.dataset(PARQUET_DIR, format="parquet", partitioning="hive").schema
    index = schema.get_field_index("CorporateActionNote")
    if index >= 0:
        schema = schema.set(index, pa.field("CorporateActionNote", pa.string()))
    return schema


def read_history(columns: list[str] | None = None, tickers: list[str] | None = None,
                  start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read back the historical store, optionally filtered."""
    if not PARQUET_DIR.exists():
        return pd.DataFrame(columns=columns or SCHEMA_COLUMNS)

    requested_columns = list(columns) if columns is not None else None
    read_columns = list(requested_columns) if requested_columns is not None else None
    if (start or end) and read_columns is not None and "Date" not in read_columns:
        read_columns.append("Date")

    # Date is a partition column and pyarrow exposes it as a string/category.
    # Filtering it against a Timestamp inside read_parquet raises, so normalize
    # it first and apply date bounds below. Non-partition ticker filters are safe.
    filters = []
    if tickers:
        filters.append(("Ticker", "in", tickers))

    df = pd.read_parquet(
        PARQUET_DIR,
        columns=read_columns,
        filters=filters or None,
        schema=_dataset_schema(),
    )
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], format="mixed").dt.normalize()
        if start:
            df = df[df["Date"] >= pd.to_datetime(start).normalize()]
        if end:
            df = df[df["Date"] <= pd.to_datetime(end).normalize()]

    if requested_columns is not None:
        df = df[requested_columns]
    else:
        df = df[SCHEMA_COLUMNS]
    sort_cols = [c for c in ["Date", "Ticker"] if c in df.columns]
    return df.sort_values(sort_cols).reset_index(drop=True)


def stored_dates() -> list[pd.Timestamp]:
    """Every date that already has rows in the store, oldest first."""
    hist = read_history(columns=["Date"])
    return sorted(hist["Date"].unique()) if not hist.empty else []


def latest_date() -> pd.Timestamp | None:
    dates = stored_dates()
    return dates[-1] if dates else None


def flag_corporate_action(date, ticker: str, note: str) -> None:
    """
    Inline-flag a structural event (spin-off, reverse split, etc.) for an
    existing stored row -- exists specifically so this doesn't require
    after-the-fact detective work months later, per the HON lesson from
    the AION project.
    """
    date = pd.to_datetime(date).normalize()
    hist = read_history()
    mask = (hist["Date"] == date) & (hist["Ticker"] == ticker)
    if not mask.any():
        raise ValueError(f"No stored row found for {ticker} on {date.date()} to flag.")
    hist.loc[mask, "CorporateActionNote"] = note
    overwrite_date(hist[hist["Date"] == date], date)


if __name__ == "__main__":
    print("Schema columns:", SCHEMA_COLUMNS)
    print("Current latest stored date:", latest_date())
