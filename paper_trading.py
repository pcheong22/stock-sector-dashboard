"""Prospective, non-live paper portfolio for the sector dashboard.

This module deliberately has no broker integration. It records hypothetical
signals, next-close executions, costs, and daily marked-to-market equity for:

* an equal-weight Top-5 sector ETF portfolio;
* a fixed-notional Top-5 minus Bottom-5 portfolio;
* a buy-and-hold SPY comparator; and
* an equal-weight comparator holding every sector ETF.

The rules are frozen at a 10-trading-day signal cadence and 10 bps one-way
costs. State is append-only CSV plus a small JSON checkpoint in ``data/``.

Accounting notes
----------------
* Each day's return is measured from the previous processed date's close to
  the run date's close, both read from the *same* price fetch. That keeps the
  two prices on one adjustment basis, so dividends are counted and nothing is
  compounded twice. (State version 1 measured every day against the price at
  the last rebalance and then compounded that daily, which overstated every
  move. ``rebuild`` replays the recorded signals with correct prices, and a
  version-1 checkpoint is migrated that way automatically.)
* The 10-day cadence counts real trading days from the benchmark's calendar,
  so a missed run cannot stretch a holding period.
* The equal-weight comparator averages the daily returns of all the sector
  ETFs, exactly as the Top-5 line averages its five. Holding sectors equally
  already differs a lot from SPY, so Top 5 against this line shows what the
  ranking adds. Like SPY it starts at the first execution and pays no costs.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
from typing import Iterable

import pandas as pd

from config import MARKET_BENCHMARK, SECTOR_ETFS
from momentum_model import aggregate_sector_breadth

HORIZON_TRADING_DAYS = 10
TOP_N = 5
COST_BPS = 10
COST_RATE = COST_BPS / 10_000
STATE_VERSION = 2
MIGRATABLE_STATE_VERSIONS = {1}

log = logging.getLogger("paper_trading")

STATE_FILE = "paper_trading_state.json"
SIGNALS_FILE = "paper_trading_signals.csv"
ORDERS_FILE = "paper_trading_orders.csv"
LEDGER_FILE = "paper_trading_ledger.csv"

SIGNAL_COLUMNS = [
    "SignalDate", "EntryRule", "HorizonTradingDays", "TopSectors",
    "BottomSectors", "ScoreMetric", "ModelVersion", "Status", "ExecutedDate",
]
ORDER_COLUMNS = [
    "ExecutionDate", "SignalDate", "HorizonTradingDays", "CostBps",
    "TopTurnover", "BottomTurnover", "TopSectors", "BottomSectors",
    "Top5Cost", "LongShortCost", "LiveOrder",
]
LEDGER_COLUMNS = [
    "Date", "Top5Equity", "LongShortEquity", "SPYEquity",
    "Top5DailyReturn", "LongShortDailyReturn", "SPYDailyReturn",
    "TopSectors", "BottomSectors", "PendingSignalDate", "Event",
    "EqualWeightEquity", "EqualWeightDailyReturn",
]
# Added in December 2026. Ledgers written before then lack them; they read as
# blank until fill_equal_weight() computes them.
ADDED_LEDGER_COLUMNS = {"EqualWeightEquity", "EqualWeightDailyReturn"}


def _paths(data_dir: Path) -> dict[str, Path]:
    return {
        "state": data_dir / STATE_FILE,
        "signals": data_dir / SIGNALS_FILE,
        "orders": data_dir / ORDERS_FILE,
        "ledger": data_dir / LEDGER_FILE,
    }


def _default_state() -> dict:
    return {
        "version": STATE_VERSION,
        "last_processed_date": None,
        "last_signal_date": None,
        "trading_days_since_signal": 0,
        "pending_signal": None,
        "active_top": [],
        "active_bottom": [],
        "last_prices": {},
        "top5_equity": 1.0,
        "long_short_equity": 1.0,
        "spy_equity": 1.0,
        "equal_weight_equity": 1.0,
    }


def _load_state(path: Path) -> dict:
    if not path.exists():
        return _default_state()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("version") not in {STATE_VERSION} | MIGRATABLE_STATE_VERSIONS:
        raise ValueError(
            f"Unsupported paper-trading state version {state.get('version')}; "
            f"expected {STATE_VERSION}."
        )
    state.setdefault("equal_weight_equity", None)  # None = not computed yet
    return state


def load_state(data_dir: Path) -> dict:
    """The current checkpoint (a fresh default when none exists yet)."""
    return _load_state(_paths(Path(data_dir))["state"])


def checkpoint_date(data_dir: Path) -> str | None:
    """Last date the ledger has processed, as YYYY-MM-DD."""
    return load_state(data_dir)["last_processed_date"]


def needs_migration(data_dir: Path) -> bool:
    """True when the checkpoint predates the current accounting and must be rebuilt."""
    return load_state(data_dir)["version"] in MIGRATABLE_STATE_VERSIONS


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ADDED_LEDGER_COLUMNS.intersection(columns).difference(frame.columns):
        frame[column] = ""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return frame[columns]


def _write_csv(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame[columns].to_csv(temp, index=False, quoting=csv.QUOTE_MINIMAL)
    os.replace(temp, path)


def _append_unique(path: Path, columns: list[str], row: dict, keys: list[str]) -> None:
    frame = _read_csv(path, columns)
    if not frame.empty:
        duplicate = pd.Series(True, index=frame.index)
        for key in keys:
            duplicate &= frame[key].astype(str) == str(row[key])
        if duplicate.any():
            return
    new_row = pd.DataFrame([[row.get(c, "") for c in columns]], columns=columns)
    frame = new_row if frame.empty else pd.concat([frame, new_row], ignore_index=True)
    _write_csv(path, frame, columns)


def _date_string(value) -> str:
    return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")


def _rank_sectors(scored: pd.DataFrame) -> tuple[list[str], list[str]]:
    ranked = aggregate_sector_breadth(scored).sort_values(
        ["AvgGlobalScore", "Sector"], ascending=[False, True]
    )
    if len(ranked) < TOP_N * 2:
        raise ValueError(f"Need at least {TOP_N * 2} sectors; received {len(ranked)}.")
    top = ranked.head(TOP_N)["Sector"].tolist()
    bottom = ranked.tail(TOP_N)["Sector"].tolist()
    if set(top) & set(bottom):
        raise ValueError("Top and bottom paper portfolios overlap.")
    return top, bottom


def _model_version(scored: pd.DataFrame) -> str:
    versions = scored.get("ModelVersion", pd.Series(["unknown"])).dropna().astype(str).unique()
    return versions[0] if len(versions) == 1 else "mixed"


def _signal(date: str, scored: pd.DataFrame) -> dict:
    top, bottom = _rank_sectors(scored)
    return {
        "signal_date": date,
        "top": top,
        "bottom": bottom,
        "model_version": _model_version(scored),
    }


def _signal_row(signal: dict) -> dict:
    return {
        "SignalDate": signal["signal_date"],
        "EntryRule": "Next trading-day close",
        "HorizonTradingDays": HORIZON_TRADING_DAYS,
        "TopSectors": " | ".join(signal["top"]),
        "BottomSectors": " | ".join(signal["bottom"]),
        "ScoreMetric": "Average constituent GlobalScore",
        "ModelVersion": signal["model_version"],
        "Status": "Pending",
        "ExecutedDate": "",
    }


def _mark_signal_executed(path: Path, signal_date: str, execution_date: str) -> None:
    frame = _read_csv(path, SIGNAL_COLUMNS)
    mask = frame["SignalDate"] == signal_date
    if mask.sum() != 1:
        raise ValueError(f"Expected one pending signal for {signal_date}; found {int(mask.sum())}.")
    frame.loc[mask, "Status"] = "Executed"
    frame.loc[mask, "ExecutedDate"] = execution_date
    _write_csv(path, frame, SIGNAL_COLUMNS)


def _close_table(price_history: pd.DataFrame | None) -> pd.DataFrame | None:
    """Date x symbol table of valid closes for the benchmark and sector ETFs."""
    if price_history is None:
        return None
    required = {"Date", "Ticker", "Close"}
    missing = sorted(required - set(price_history.columns))
    if missing:
        raise ValueError(f"Price history is missing columns: {missing}")
    symbols = set(SECTOR_ETFS.values()) | {MARKET_BENCHMARK}
    prices = price_history.loc[price_history["Ticker"].isin(symbols), ["Date", "Ticker", "Close"]].copy()
    prices["Date"] = pd.to_datetime(prices["Date"], format="mixed").dt.normalize()
    prices = prices[prices["Close"].notna() & (prices["Close"] > 0)]
    prices = prices.drop_duplicates(["Date", "Ticker"], keep="last")
    return prices.pivot(index="Date", columns="Ticker", values="Close").sort_index()


def _closes_on(table: pd.DataFrame | None, date: str | None) -> dict[str, float]:
    if table is None or date is None or pd.Timestamp(date) not in table.index:
        return {}
    row = table.loc[pd.Timestamp(date)].dropna()
    return {ticker: float(value) for ticker, value in row.items()}


def _complete_days(table: pd.DataFrame | None) -> pd.DatetimeIndex:
    """Dates on which the benchmark and every sector ETF have a close."""
    symbols = [MARKET_BENCHMARK, *SECTOR_ETFS.values()]
    if table is None or not set(symbols) <= set(table.columns):
        return pd.DatetimeIndex([])
    return table.index[table[symbols].notna().all(axis=1)]


def _trading_days_between(table: pd.DataFrame | None, previous: str, current: str,
                          known_dates: Iterable = ()) -> int:
    """Trading days in (previous, current]; 1 when it cannot be known.

    The calendar is the benchmark's bars plus `known_dates` -- trading dates the
    dashboard has stored. The price source occasionally stops serving a past
    day; that day still happened and must count toward the signal cadence.
    """
    if table is None or MARKET_BENCHMARK not in table.columns:
        return 1
    calendar = table.index[table[MARKET_BENCHMARK].notna()]
    extra = pd.DatetimeIndex([pd.Timestamp(d).normalize() for d in known_dates])
    calendar = calendar.union(extra)
    if pd.Timestamp(previous) not in calendar:
        return 1
    elapsed = int(((calendar > pd.Timestamp(previous)) & (calendar <= pd.Timestamp(current))).sum())
    return max(elapsed, 1)


def _required_symbols(sectors: Iterable[str]) -> list[str]:
    return [SECTOR_ETFS[sector] for sector in sectors]


def _validate_closes(closes: dict[str, float], sectors: Iterable[str]) -> None:
    symbols = set(_required_symbols(sectors)) | {MARKET_BENCHMARK}
    missing = sorted(symbol for symbol in symbols if symbol not in closes or closes[symbol] <= 0)
    if missing:
        raise ValueError(f"Missing valid next-close prices for: {missing}")


def _mean_return(sectors: list[str], old: dict[str, float], new: dict[str, float]) -> float:
    returns = []
    for symbol in _required_symbols(sectors):
        if symbol not in old or old[symbol] <= 0 or symbol not in new or new[symbol] <= 0:
            raise ValueError(f"Cannot mark paper position for {symbol}: missing valid close.")
        returns.append(new[symbol] / old[symbol] - 1)
    return sum(returns) / len(returns)


def _turnover(previous: list[str], current: list[str]) -> float:
    if not previous:
        return 1.0
    overlap = len(set(previous) & set(current))
    return 1 - overlap / TOP_N


def _ledger_row(state: dict, run_date: str, returns: tuple[float, float, float, float],
                events: list[str]) -> dict:
    top_daily, long_short_daily, spy_daily, equal_weight_daily = returns
    has_equal_weight = state["equal_weight_equity"] is not None
    return {
        "Date": run_date,
        "Top5Equity": state["top5_equity"],
        "LongShortEquity": state["long_short_equity"],
        "SPYEquity": state["spy_equity"],
        "Top5DailyReturn": top_daily,
        "LongShortDailyReturn": long_short_daily,
        "SPYDailyReturn": spy_daily,
        "TopSectors": " | ".join(state["active_top"]),
        "BottomSectors": " | ".join(state["active_bottom"]),
        "PendingSignalDate": state["pending_signal"]["signal_date"] if state["pending_signal"] else "",
        "Event": "; ".join(events) if events else "No change",
        "EqualWeightEquity": state["equal_weight_equity"] if has_equal_weight else "",
        "EqualWeightDailyReturn": equal_weight_daily if has_equal_weight else "",
    }


def _advance(state: dict, run_date: str, table: pd.DataFrame | None, new_signal,
             can_execute: bool = True, backfilled: bool = False, known_dates: Iterable = ()) -> dict:
    """Move `state` forward to `run_date` in place and describe what happened.

    `new_signal(due)` returns the signal to open on this date, or None. The
    caller persists the returned ledger row / order / signal.
    """
    previous = state["last_processed_date"]
    closes = _closes_on(table, run_date)
    events: list[str] = []
    top_daily = long_short_daily = spy_daily = equal_weight_daily = 0.0
    order = None
    executed_signal = None

    elapsed = 1
    if previous is not None:
        elapsed = _trading_days_between(table, previous, run_date, known_dates)
        state["trading_days_since_signal"] += elapsed

    if state["active_top"]:
        if not closes:
            raise ValueError("Price history is required to mark active paper positions.")
        _validate_closes(closes, state["active_top"] + state["active_bottom"])
        # Prefer the previous close from this same fetch (one adjustment basis);
        # the checkpointed prices are only a fallback.
        reference = {**state["last_prices"], **_closes_on(table, previous)}
        top_daily = _mean_return(state["active_top"], reference, closes)
        bottom_daily = _mean_return(state["active_bottom"], reference, closes)
        long_short_daily = top_daily - bottom_daily
        old_spy = reference.get(MARKET_BENCHMARK)
        if not old_spy or old_spy <= 0:
            raise ValueError(f"Cannot mark {MARKET_BENCHMARK}: missing previous close.")
        spy_daily = closes[MARKET_BENCHMARK] / old_spy - 1
        state["top5_equity"] *= 1 + top_daily
        state["long_short_equity"] *= 1 + long_short_daily
        state["spy_equity"] *= 1 + spy_daily
        if state["equal_weight_equity"] is not None:
            equal_weight_daily = _mean_return(list(SECTOR_ETFS), reference, closes)
            state["equal_weight_equity"] *= 1 + equal_weight_daily
        events.append("Marked to market")
    if elapsed > 1:
        events.append(f"Covers {elapsed} trading days")

    pending = state["pending_signal"]
    if pending and run_date > pending["signal_date"]:
        if not can_execute or not closes:
            raise ValueError("Next-close prices are required to execute the pending signal.")
        _validate_closes(closes, pending["top"] + pending["bottom"])
        top_turnover = _turnover(state["active_top"], pending["top"])
        bottom_turnover = _turnover(state["active_bottom"], pending["bottom"])
        top_cost = COST_RATE * top_turnover
        long_short_cost = COST_RATE * (top_turnover + bottom_turnover)
        state["top5_equity"] *= 1 - top_cost
        state["long_short_equity"] *= 1 - long_short_cost
        state["active_top"] = pending["top"]
        state["active_bottom"] = pending["bottom"]
        order = {
            "ExecutionDate": run_date,
            "SignalDate": pending["signal_date"],
            "HorizonTradingDays": HORIZON_TRADING_DAYS,
            "CostBps": COST_BPS,
            "TopTurnover": top_turnover,
            "BottomTurnover": bottom_turnover,
            "TopSectors": " | ".join(pending["top"]),
            "BottomSectors": " | ".join(pending["bottom"]),
            "Top5Cost": top_cost,
            "LongShortCost": long_short_cost,
            "LiveOrder": "NO — PAPER ONLY",
        }
        executed_signal = pending["signal_date"]
        state["pending_signal"] = None
        events.append("Paper rebalance executed")

    signal_due = state["last_signal_date"] is None or (
        state["trading_days_since_signal"] >= HORIZON_TRADING_DAYS
        and state["pending_signal"] is None
    )
    created = new_signal(signal_due)
    if created:
        state["pending_signal"] = created
        state["last_signal_date"] = run_date
        state["trading_days_since_signal"] = 0
        events.append("Signal created for next close")

    if backfilled:
        events.append("Backfilled")
    if closes:
        state["last_prices"] = {symbol: closes[symbol] for symbol in sorted(closes)}
    state["last_processed_date"] = run_date
    return {
        "ledger": _ledger_row(state, run_date, (top_daily, long_short_daily, spy_daily, equal_weight_daily), events),
        "order": order,
        "executed_signal": executed_signal,
        "created_signal": created,
    }


def initialize_from_history(history: pd.DataFrame, data_dir: Path) -> dict:
    """Create the first pending signal from the latest stored dashboard date.

    No position is opened here because the frozen rule requires execution at
    the *next* trading-day close.
    """
    if history.empty:
        raise ValueError("Cannot initialize paper trading without dashboard history.")
    dates = pd.to_datetime(history["Date"], format="mixed").dt.normalize()
    latest = dates.max()
    day = history.loc[dates == latest].copy()
    return update(day, price_history=None, data_dir=data_dir, initialize_only=True)


def update(
    scored: pd.DataFrame,
    price_history: pd.DataFrame | None,
    data_dir: Path,
    initialize_only: bool = False,
    backfilled: bool = False,
    known_dates: Iterable = (),
) -> dict:
    """Advance the paper ledger by one newly stored dashboard date.

    `known_dates` are trading dates known from elsewhere (the dashboard store);
    see `_trading_days_between`.
    """
    if scored.empty:
        raise ValueError("Cannot update paper trading with an empty scored frame.")
    run_dates = pd.to_datetime(scored["Date"], format="mixed").dt.normalize().unique()
    if len(run_dates) != 1:
        raise ValueError("Paper trading expects exactly one scored date per update.")
    run_date = _date_string(run_dates[0])
    data_dir = Path(data_dir)
    paths = _paths(data_dir)
    state = _load_state(paths["state"])

    if state["version"] in MIGRATABLE_STATE_VERSIONS and state["last_processed_date"]:
        if price_history is None:
            raise ValueError("Price history is required to migrate the paper ledger.")
        log.warning(
            "Paper ledger checkpoint is version %s; rebuilding it from the recorded signals.",
            state["version"],
        )
        state = rebuild(price_history, data_dir, known_dates=known_dates)
    state["version"] = STATE_VERSION

    if state["last_processed_date"]:
        if run_date < state["last_processed_date"]:
            raise ValueError("Paper ledger cannot process a date older than its checkpoint.")
        if run_date == state["last_processed_date"]:
            return state

    table = _close_table(price_history)
    result = _advance(
        state, run_date, table,
        new_signal=lambda due: _signal(run_date, scored) if due else None,
        can_execute=not initialize_only,
        backfilled=backfilled,
        known_dates=known_dates,
    )

    if result["order"]:
        _append_unique(paths["orders"], ORDER_COLUMNS, result["order"], keys=["ExecutionDate", "SignalDate"])
        _mark_signal_executed(paths["signals"], result["executed_signal"], run_date)
    if result["created_signal"]:
        _append_unique(paths["signals"], SIGNAL_COLUMNS, _signal_row(result["created_signal"]), keys=["SignalDate"])
    _append_unique(paths["ledger"], LEDGER_COLUMNS, result["ledger"], keys=["Date"])
    _atomic_write_json(paths["state"], state)
    return state


def unrecorded_dates(price_history: pd.DataFrame, data_dir: Path) -> list[str]:
    """Trading dates inside the ledger's span with complete prices but no ledger row.

    Non-empty when the price source has started serving a day it previously
    left out; a rebuild then gives that day its own row.
    """
    paths = _paths(Path(data_dir))
    if not paths["ledger"].exists():
        return []
    recorded = set(_read_csv(paths["ledger"], LEDGER_COLUMNS)["Date"])
    if not recorded:
        return []
    calendar = [_date_string(d) for d in _complete_days(_close_table(price_history))]
    return [d for d in calendar if min(recorded) < d < max(recorded) and d not in recorded]


def fill_equal_weight(price_history: pd.DataFrame, data_dir: Path) -> bool:
    """Add the equal-weight comparator to a ledger that predates it.

    Only the two equal-weight columns and that checkpoint value are written;
    every recorded figure stays as it is. Returns True when the comparator was
    filled in, False when there was nothing to do or the prices do not cover
    the first execution and the newest ledger row (a later run tries again).
    """
    paths = _paths(Path(data_dir))
    state = _load_state(paths["state"])
    if (state["equal_weight_equity"] is not None or state["version"] != STATE_VERSION
            or not paths["ledger"].exists()):
        return False
    ledger = _read_csv(paths["ledger"], LEDGER_COLUMNS)
    executions = _read_csv(paths["orders"], ORDER_COLUMNS)["ExecutionDate"]
    start = executions.min() if len(executions) else None
    table = _close_table(price_history)
    priced = {_date_string(d) for d in _complete_days(table)}
    if start is not None and not {start, ledger["Date"].iloc[-1]} <= priced:
        log.warning("Cannot add the equal-weight comparator yet: prices do not cover %s to %s.",
                    start, ledger["Date"].iloc[-1])
        return False

    equity, previous = 1.0, None
    equities, returns = [], []
    for date in ledger["Date"]:
        daily = 0.0
        if start is not None and date >= start:
            if date not in priced:  # the next priced row covers this day too
                equities.append("")
                returns.append("")
                continue
            closes = _closes_on(table, date)
            if previous is not None:
                daily = _mean_return(list(SECTOR_ETFS), previous, closes)
                equity *= 1 + daily
            previous = closes
        equities.append(equity)
        returns.append(daily)
    ledger["EqualWeightEquity"] = equities
    ledger["EqualWeightDailyReturn"] = returns
    state["equal_weight_equity"] = equity
    _write_csv(paths["ledger"], ledger, LEDGER_COLUMNS)
    _atomic_write_json(paths["state"], state)
    log.info("Added the equal-weight comparator to %d ledger rows: %.4f.", len(ledger), equity)
    return True


def rebuild(price_history: pd.DataFrame, data_dir: Path, through: str | None = None,
            known_dates: Iterable = ()) -> dict:
    """Replay the recorded signals against `price_history` and rewrite the ledger.

    The signals file is the fixed input: which sectors were chosen on which
    date is kept exactly as it was recorded at the time. Only the accounting
    (daily returns, costs, equity) is recomputed, for every completely priced
    trading day from the first signal through `through` (default: the checkpoint's
    last processed date). Rewrites the ledger, orders and checkpoint, and
    refreshes each signal's status.
    """
    data_dir = Path(data_dir)
    paths = _paths(data_dir)
    signals = _read_csv(paths["signals"], SIGNAL_COLUMNS)
    if signals.empty:
        raise ValueError("Cannot rebuild the paper ledger: no recorded signals.")
    if signals["SignalDate"].duplicated().any():
        raise ValueError("Cannot rebuild the paper ledger: duplicate signal dates.")
    recorded = {
        row.SignalDate: {
            "signal_date": row.SignalDate,
            "top": row.TopSectors.split(" | "),
            "bottom": row.BottomSectors.split(" | "),
            "model_version": row.ModelVersion,
        }
        for row in signals.itertuples(index=False)
    }
    first = min(recorded)
    if through is None:
        through = _load_state(paths["state"])["last_processed_date"]

    table = _close_table(price_history)
    if table is None or MARKET_BENCHMARK not in table.columns:
        raise ValueError("Cannot rebuild the paper ledger without benchmark prices.")
    # A day some sector ETF has no close for cannot be marked; like a day the
    # source leaves out entirely, it is folded into the next one.
    calendar = [_date_string(d) for d in _complete_days(table)]
    if through is None and calendar:
        through = calendar[-1]
    if not calendar or through > calendar[-1]:
        raise ValueError(
            f"Cannot rebuild the paper ledger through {through}: complete prices end at "
            f"{calendar[-1] if calendar else 'nothing'}. Run again once that day's bars are final."
        )
    dates = [d for d in calendar if first <= d <= through]
    absent = sorted(set(recorded) - set(dates))
    if not dates or dates[0] != first or absent:
        raise ValueError(
            f"Price history does not cover every recorded signal date ({first} to {through}); "
            f"not covered: {absent or [first]}"
        )

    state = _default_state()
    ledger_rows, order_rows, executed = [], [], {}
    for run_date in dates:
        result = _advance(state, run_date, table, new_signal=lambda due, d=run_date: recorded.get(d),
                          known_dates=known_dates)
        ledger_rows.append(result["ledger"])
        if result["order"]:
            order_rows.append(result["order"])
            executed[result["executed_signal"]] = run_date

    signals["Status"] = signals["SignalDate"].map(lambda d: "Executed" if d in executed else "Pending")
    signals["ExecutedDate"] = signals["SignalDate"].map(lambda d: executed.get(d, ""))
    _write_csv(paths["signals"], signals, SIGNAL_COLUMNS)
    _write_csv(paths["orders"], pd.DataFrame(order_rows, columns=ORDER_COLUMNS), ORDER_COLUMNS)
    _write_csv(paths["ledger"], pd.DataFrame(ledger_rows, columns=LEDGER_COLUMNS), LEDGER_COLUMNS)
    _atomic_write_json(paths["state"], state)
    log.info(
        "Rebuilt paper ledger: %d trading days, %d rebalances, %s to %s; "
        "Top 5 %.4f, long-short %.4f, SPY %.4f, equal weight %.4f.",
        len(ledger_rows), len(order_rows), dates[0], dates[-1],
        state["top5_equity"], state["long_short_equity"], state["spy_equity"],
        state["equal_weight_equity"],
    )
    return state


def dashboard_payload(data_dir: Path) -> dict:
    """Return a strict-JSON-ready summary for static and Streamlit dashboards."""
    data_dir = Path(data_dir)
    paths = _paths(data_dir)
    if not paths["state"].exists():
        return {
            "status": "Not initialized",
            "disclaimer": "Paper research only. No broker connection and no live orders.",
            "rules": f"Top/Bottom {TOP_N}; {HORIZON_TRADING_DAYS}-day signals; next-close entry; {COST_BPS} bps one-way.",
            "pending": None,
            "latest": None,
            "equity": {"dates": [], "top5": [], "long_short": [], "spy": [], "equal_weight": []},
            "rebalances": [],
            "needs_rebuild": False,
            "ledger_cols": [],
            "ledger_rows": [],
        }
    state = _load_state(paths["state"])
    ledger = _read_csv(paths["ledger"], LEDGER_COLUMNS)
    equal_weight = [float(v) if v != "" else None for v in ledger["EqualWeightEquity"]]
    rows = []
    for row in ledger.iloc[::-1].itertuples(index=False):
        rows.append([
            row.Date,
            float(row.Top5Equity),
            float(row.LongShortEquity),
            float(row.SPYEquity),
            float(row.EqualWeightEquity) if row.EqualWeightEquity != "" else None,
            row.Event,
        ])
    pending = state["pending_signal"]
    orders = _read_csv(paths["orders"], ORDER_COLUMNS)
    return {
        "equity": {
            "dates": ledger["Date"].tolist(),
            "top5": ledger["Top5Equity"].astype(float).tolist(),
            "long_short": ledger["LongShortEquity"].astype(float).tolist(),
            "spy": ledger["SPYEquity"].astype(float).tolist(),
            "equal_weight": equal_weight,
        },
        "rebalances": orders["ExecutionDate"].tolist(),
        "needs_rebuild": state["version"] in MIGRATABLE_STATE_VERSIONS,
        "status": "Pending first execution" if not state["active_top"] else "Active",
        "disclaimer": "Paper research only. No broker connection and no live orders.",
        "rules": f"Top/Bottom {TOP_N}; {HORIZON_TRADING_DAYS}-day signals; next-close entry; {COST_BPS} bps one-way.",
        "pending": None if pending is None else {
            "signal_date": pending["signal_date"],
            "top": pending["top"],
            "bottom": pending["bottom"],
        },
        "latest": {
            "date": state["last_processed_date"],
            "top5_equity": state["top5_equity"],
            "long_short_equity": state["long_short_equity"],
            "spy_equity": state["spy_equity"],
            "equal_weight_equity": state["equal_weight_equity"],
            "top": state["active_top"],
            "bottom": state["active_bottom"],
        },
        "ledger_cols": ["Date", "Top 5 Equity", "Long-Short Equity", "SPY Equity",
                        "Equal-Weight Equity", "Event"],
        "ledger_rows": rows,
    }
