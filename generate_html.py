"""
Generates the static dashboard in docs/ from the stored data.

    docs/index.html            the page, with the latest date, the sector
                               trend series and the paper portfolio embedded
    docs/data/YYYY-MM-DD.json  one small file per stored date, fetched by the
                               page only when that date is selected

Keeping older dates out of index.html keeps the page small and means a daily
commit adds one small file instead of rewriting a multi-megabyte one.

The page itself lives in templates/dashboard.html; this script only fills in
its data placeholders.
"""
from __future__ import annotations
import argparse
from datetime import date, datetime, timedelta
import json
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from config import SECTOR_ETFS, SECTOR_TICKERS, all_tickers
from momentum_model import aggregate_sector_breadth
import paper_trading
import storage

TEMPLATE = Path(__file__).parent / "templates" / "dashboard.html"

SECTORS = sorted(SECTOR_TICKERS)
REPO = "pcheong22/stock-sector-dashboard"

GLOBAL_COLS = [
    "Ticker", "Sector", "GlobalScore", "RankChange", "SectorScore", "Price",
    "ret_1M", "ret_3M", "ret_6M", "ret_12M", "rsi_14",
]
DRILL_COLS = [
    "Ticker", "GlobalScore", "SectorScore", "Price",
    "ret_1M", "ret_3M", "ret_6M", "ret_12M",
    "dist_from_52w_high", "dist_from_52w_low", "realized_vol_21d",
    "trend_r2_63d", "rsi_14", "rel_ret_3M_vs_market",
    "rel_ret_3M_vs_sector",
]
REQUIRED_HISTORY_COLS = {"Date", *GLOBAL_COLS, *DRILL_COLS} - {"RankChange"}


def normalize_json_value(value):
    """Recursively convert supported values to strict JSON-compatible types.

    Missing and non-finite numeric values become ``None``. Unsupported values
    are intentionally left for ``json.dumps`` to reject rather than being
    silently stringified.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {key: normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [normalize_json_value(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return normalize_json_value(value.item())
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (pd.Timedelta, timedelta)):
        return value.isoformat()
    return value


def load_history() -> pd.DataFrame:
    """Load and validate the CSV used to build the static dashboard."""
    csv = storage.CSV_MIRROR
    if not Path(csv).exists():
        raise RuntimeError("No history.csv found -- run run_daily.py first.")

    hist = pd.read_csv(csv)
    if hist.empty:
        raise ValueError("history.csv contains no rows.")

    missing = sorted(REQUIRED_HISTORY_COLS - set(hist.columns))
    if missing:
        raise ValueError(f"history.csv is missing required columns: {missing}")

    parsed_dates = pd.to_datetime(hist["Date"], format="mixed", errors="coerce")
    invalid_dates = hist.index[parsed_dates.isna()].tolist()
    if invalid_dates:
        raise ValueError(
            f"history.csv contains invalid Date values at row(s): "
            f"{[row + 2 for row in invalid_dates]}"
        )
    hist["Date"] = parsed_dates.dt.normalize()

    duplicate_mask = hist.duplicated(subset=["Date", "Ticker"], keep=False)
    if duplicate_mask.any():
        duplicates = (
            hist.loc[duplicate_mask, ["Date", "Ticker"]]
            .drop_duplicates()
            .head(5)
        )
        labels = [
            f"{row.Date.date()}/{row.Ticker}"
            for row in duplicates.itertuples(index=False)
        ]
        raise ValueError(
            "history.csv contains duplicate Date/Ticker rows: "
            + ", ".join(labels)
        )
    return hist


GLOBAL_ROUNDING = {
    "GlobalScore": 1, "SectorScore": 1, "Price": 2,
    "ret_1M": 4, "ret_3M": 4, "ret_6M": 4, "ret_12M": 4, "rsi_14": 1,
}


def _day_view(day: pd.DataFrame, prior_day: pd.DataFrame | None, date_str: str,
              prior_str: str | None) -> tuple[dict, pd.DataFrame]:
    """Everything the page shows for one date, plus that date's sector table."""
    ranked = day.sort_values(["GlobalScore", "Ticker"], ascending=[False, True]).copy()
    ranked["_rank"] = range(1, len(ranked) + 1)
    sectors = aggregate_sector_breadth(day)
    sectors["_rank"] = range(1, len(sectors) + 1)
    sector_table = sectors.drop(columns="_rank")

    if prior_day is not None:
        prior_ranked = prior_day.sort_values(["GlobalScore", "Ticker"], ascending=[False, True])
        prior_rank = dict(zip(prior_ranked["Ticker"], range(1, len(prior_ranked) + 1)))
        # Positive = moved up the table. Tickers absent on the prior date stay null.
        ranked["RankChange"] = [
            prior_rank[t] - r if t in prior_rank else None
            for t, r in zip(ranked["Ticker"], ranked["_rank"])
        ]
        prior_sectors = aggregate_sector_breadth(prior_day)
        prior_sectors["_PR"] = range(1, len(prior_sectors) + 1)
        prior_sectors = prior_sectors.rename(columns={"AvgGlobalScore": "_PA", "BreadthPct": "_PB"})
        merged = sectors.merge(prior_sectors[["Sector", "_PA", "_PB", "_PR"]], on="Sector", how="left")
        sector_table = sector_table.assign(
            RankChange=(merged["_PR"] - merged["_rank"]).to_numpy(),
            ScoreChange=(merged["AvgGlobalScore"] - merged["_PA"]).round(1).to_numpy(),
            BreadthChange=(merged["BreadthPct"] - merged["_PB"]).round(1).to_numpy(),
        )
    else:
        ranked["RankChange"] = None

    drill = {
        sector: grp.sort_values("SectorScore", ascending=False)[DRILL_COLS].round(4).values.tolist()
        for sector, grp in day.groupby("Sector")
    }
    notes = day["CorporateActionNote"].dropna() if "CorporateActionNote" in day else pd.Series(dtype=object)
    view = {
        "date": date_str,
        "prior": prior_str,
        "note": notes.mode().iloc[0] if len(notes) else None,
        "global_cols": GLOBAL_COLS,
        "global_rows": ranked[GLOBAL_COLS].round(GLOBAL_ROUNDING).astype(object).values.tolist(),
        "sector_cols": list(sector_table.columns),
        "sector_rows": sector_table.round(
            {"AvgGlobalScore": 1, "MedianGlobalScore": 1, "BreadthPct": 1}
        ).astype(object).values.tolist(),
        "drill_cols": DRILL_COLS,
        "drill": drill,
    }
    return view, sectors


def build_site_data() -> tuple[dict, dict[str, dict]]:
    """Return (payload embedded in index.html, per-date views keyed by date)."""
    hist = load_history()
    hist["_date"] = hist["Date"].dt.strftime("%Y-%m-%d")
    by_date = {date_str: frame.drop(columns="_date") for date_str, frame in hist.groupby("_date")}
    ascending = sorted(by_date)

    days: dict[str, dict] = {}
    trend_scores: dict[str, list] = {sector: [] for sector in SECTORS}
    trend_ranks: dict[str, list] = {sector: [] for sector in SECTORS}
    for index, date_str in enumerate(ascending):
        prior_str = ascending[index - 1] if index else None
        view, sectors = _day_view(
            by_date[date_str], by_date[prior_str] if prior_str else None, date_str, prior_str
        )
        days[date_str] = view
        score = dict(zip(sectors["Sector"], sectors["AvgGlobalScore"].round(2)))
        rank = dict(zip(sectors["Sector"], sectors["_rank"]))
        for sector in SECTORS:
            trend_scores[sector].append(score.get(sector))
            trend_ranks[sector].append(rank.get(sector))

    latest = ascending[-1]
    payload = {
        "dates": ascending[::-1],
        "latest": latest,
        "universe_size": len(all_tickers()),
        # Configured tickers with no row on the latest date (skipped: no bar that day).
        "missing_tickers": sorted(set(all_tickers()) - set(by_date[latest]["Ticker"])),
        "data": {latest: days[latest]},
        "trends": {"dates": ascending, "scores": trend_scores, "ranks": trend_ranks},
        "paper": paper_trading.dashboard_payload(storage.DATA_DIR),
    }
    return normalize_json_value(payload), {d: normalize_json_value(v) for d, v in days.items()}


def to_json(value) -> str:
    """Strict, compact JSON (NaN/Infinity are rejected, not emitted)."""
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def embed_json(value) -> str:
    """JSON that is safe inside a <script type="application/json"> element."""
    return to_json(value).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(payload: dict) -> str:
    replacements = {
        "__DB_JSON__": embed_json(payload),
        "__REPO_JSON__": embed_json(REPO),
        "__ETFS_JSON__": embed_json(SECTOR_ETFS),
        "__SECTOR_OPTIONS__": "\n".join(f'<option value="{s}">{s}</option>' for s in SECTORS),
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    for token, value in replacements.items():
        if token not in html:
            raise ValueError(f"templates/dashboard.html is missing the {token} placeholder.")
        html = html.replace(token, value)
    return html


def write_site(out_dir: Path, payload: dict, days: dict[str, dict]) -> Path:
    """Write index.html and data/<date>.json; drop per-date files no longer stored."""
    out_dir = Path(out_dir)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for date_str, view in days.items():
        (data_dir / f"{date_str}.json").write_text(to_json(view) + "\n", encoding="utf-8")
    for stale in data_dir.glob("*.json"):
        if stale.stem not in days:
            stale.unlink()
    index = out_dir / "index.html"
    index.write_text(render_html(payload), encoding="utf-8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(Path(__file__).parent / "docs"), help="Output directory (default: docs/).")
    args = parser.parse_args()
    site_payload, site_days = build_site_data()
    out = write_site(Path(args.out), site_payload, site_days)
    per_date = sum(f.stat().st_size for f in (Path(args.out) / "data").glob("*.json"))
    print(f"Written {out} ({out.stat().st_size:,} bytes) and {len(site_days)} per-date files ({per_date:,} bytes)")
