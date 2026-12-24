"""
Daily pipeline: fetch -> validate -> features -> score -> store -> paper portfolio.

This is the script meant to run once per trading day (cron / Task
Scheduler / GitHub Action -- whatever fits). Each step delegates to its own
module so any piece (data source, feature set, model) can be swapped
independently.

It is safe to run more than once a day and after a missed day:

* nothing is stored until the fetched prices pass
  data_fetch.check_price_history;
* a date that is already stored is left alone (unless --overwrite);
* any trading date the store is missing is filled in on the next run, as
  long as the fetched history reaches far enough back to compute its
  12-month features (about two months with the default lookback);
* a missed date whose prices are still incomplete is skipped with a warning
  and tried again on the next run -- it never holds up newer days.

Usage:
    python run_daily.py
    python run_daily.py --overwrite            # redo the latest date deliberately
    python run_daily.py --as-of 2026-09-21     # (re)build one specific date
    python run_daily.py --backfill-missing     # fetch 3y and fill every old gap
    python run_daily.py --rebuild-paper-ledger # replay recorded signals
"""

from __future__ import annotations

import argparse
import logging
import os

import pandas as pd

import data_fetch
import paper_trading
import storage
from config import MARKET_BENCHMARK
from features import TRADING_DAYS, build_features
from momentum_model import MomentumModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("run_daily")

BACKFILL_NOTE = "Backfilled on {today} from prices as restated that day (not captured live)"


def _annotate(level: str, message: str) -> None:
    """Surface a message in the GitHub Actions run summary as well as the log."""
    getattr(log, "warning" if level == "warning" else "info")(message)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}", flush=True)


def _dates_to_fill(calendar: list[pd.Timestamp], stored: list[pd.Timestamp],
                   latest: pd.Timestamp) -> list[pd.Timestamp]:
    """Trading dates the store lacks and the fetched history can fully rebuild."""
    if not stored:
        return [latest]
    have = set(stored)
    need = TRADING_DAYS["12M"] + 1  # bars required for a 12-month return
    return [
        day for index, day in enumerate(calendar)
        if stored[0] < day <= latest and day not in have and index + 1 >= need
    ]


def _score(prices: pd.DataFrame, day: pd.Timestamp, model: MomentumModel) -> pd.DataFrame:
    feats = build_features(prices, as_of=day)
    if feats.empty:
        raise data_fetch.DataQualityError(f"No ticker has a bar for {day.date()}.")
    return model.score(feats)


def _incomplete_reason(prices: pd.DataFrame, day: pd.Timestamp) -> str | None:
    """Why `day` cannot be scored from `prices`, or None when it can."""
    try:
        data_fetch.check_price_history(prices, as_of=day)
    except data_fetch.DataQualityError as exc:
        return str(exc)
    return None


def run(overwrite: bool = False, as_of: str | None = None, backfill_missing: bool = False,
        rebuild_paper_ledger: bool = False) -> None:
    period = data_fetch.BACKFILL_PERIOD if backfill_missing else data_fetch.LOOKBACK_PERIOD
    log.info("Step 1/5: fetching price history...")
    prices = data_fetch.fetch_price_history(period=period)

    log.info("Step 2/5: validating fetched prices...")
    latest, missing = data_fetch.check_price_history(prices, as_of=as_of)
    if missing:
        _annotate("warning", f"No bar on {latest.date()} for {missing}; skipped, not scored. "
                             f"If this repeats, replace them in config.py.")
    calendar = [d for d in data_fetch.trading_dates(prices) if d <= latest]
    stored = storage.stored_dates()
    targets = [latest] if as_of else _dates_to_fill(calendar, stored, latest)
    if not as_of and latest not in targets and (overwrite or latest not in set(stored)):
        targets.append(latest)

    log.info("Step 3/5: building features and scoring %d date(s)...", len(targets))
    model = MomentumModel()
    today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    scored_by_day: dict[pd.Timestamp, pd.DataFrame] = {}
    skipped: set[pd.Timestamp] = set()
    for day in sorted(targets):
        is_backfill = day < latest or bool(as_of and stored and day < stored[-1])
        # `latest` itself was validated in step 2 and stops the run when it fails.
        reason = _incomplete_reason(prices, day) if day < latest else None
        if reason:
            skipped.add(day)
            _annotate("warning", f"Missed trading date {day.date()} is still incomplete and was skipped; "
                                 f"later runs try it again. {reason}")
            continue
        scored = _score(prices, day, model)
        if is_backfill:
            scored["CorporateActionNote"] = BACKFILL_NOTE.format(today=today)
        if day in set(stored) and (overwrite or as_of):
            n = storage.overwrite_date(scored, day)
            log.info("Replaced %d rows for %s.", n, day.date())
        elif day in set(stored):
            log.info("Nothing new to store: %s already exists.", day.date())
        else:
            n = storage.append_daily_run(scored)
            log.info("Stored %d rows for %s%s.", n, day.date(), " (backfill)" if is_backfill else "")
            if is_backfill:
                _annotate("notice", f"Backfilled missing trading date {day.date()}.")
        scored_by_day[day] = scored
    if not scored_by_day:
        log.info("Step 4/5: nothing new to store; %s is already the latest stored date.", latest.date())
    else:
        log.info("Step 4/5: stored through %s.", max(scored_by_day).date())

    log.info("Step 5/5: updating the paper-only portfolio ledger...")
    latest_label = latest.strftime("%Y-%m-%d")
    checkpoint = paper_trading.checkpoint_date(storage.DATA_DIR)
    migrate = paper_trading.needs_migration(storage.DATA_DIR) and checkpoint and checkpoint <= latest_label
    # Trading dates the store knows about. The price source sometimes stops
    # serving a past day; the ledger still has to count it.
    known = storage.stored_dates()
    dropped = [d for d in known if calendar and calendar[0] <= d <= latest and d not in set(calendar)]
    if dropped:
        _annotate("warning", "The price source returned no bar for stored date(s) "
                             f"{[str(d.date()) for d in dropped]}. Scores near them are computed without "
                             "that bar, and the paper ledger folds each into the next day's row until "
                             "the prices come back.")
    recovered = []
    if checkpoint and checkpoint <= latest_label and not as_of:
        recovered = paper_trading.unrecorded_dates(prices, storage.DATA_DIR)
    if rebuild_paper_ledger or migrate or recovered:
        if migrate and not rebuild_paper_ledger:
            _annotate("notice", "Paper ledger used the old accounting; rebuilding it from the recorded signals.")
        elif recovered and not rebuild_paper_ledger:
            _annotate("notice", f"Prices are now available for {recovered}; rebuilding the paper ledger "
                                "so each has its own row.")
        try:
            paper_trading.rebuild(prices, storage.DATA_DIR, known_dates=known)
        except ValueError as exc:
            # rebuild() validates before it writes, so the ledger is untouched.
            if rebuild_paper_ledger or migrate:
                raise
            _annotate("warning", f"Could not rebuild the paper ledger for {recovered}: {exc}")
    if checkpoint and checkpoint <= latest_label and not as_of:
        paper_trading.fill_equal_weight(prices, storage.DATA_DIR)
    # Walk the ledger through every trading date it has not seen, in order --
    # independent of what was stored above. A day with incomplete prices is
    # folded into the next row, and gets its own once the prices are complete.
    if checkpoint is None:
        pending = [latest]
    else:
        pending = [d for d in calendar if d.strftime("%Y-%m-%d") > checkpoint]
    for day in pending:
        if day in skipped or (day < latest and day not in scored_by_day and _incomplete_reason(prices, day)):
            continue
        scored = scored_by_day.get(day)
        if scored is None:
            scored = _score(prices, day, model)
        paper_trading.update(scored, prices, storage.DATA_DIR, backfilled=day < latest, known_dates=known)
    state = paper_trading.load_state(storage.DATA_DIR)
    log.info(
        "Paper tracker: %s; Top 5 %.4f, long-short %.4f, %s %.4f.",
        state["last_processed_date"],
        state["top5_equity"],
        state["long_short_equity"],
        MARKET_BENCHMARK,
        state["spy_equity"],
    )
    gaps = [d for d in calendar if stored and stored[0] < d and d not in skipped
            and d not in set(storage.stored_dates())]
    if gaps:
        _annotate("warning", f"{len(gaps)} trading date(s) are still missing from the store "
                             f"(first {gaps[0].date()}); run with --backfill-missing to fill them.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="Replace the latest date if it already exists.")
    parser.add_argument("--as-of", metavar="YYYY-MM-DD", help="Build (or replace) one specific trading date.")
    parser.add_argument("--backfill-missing", action="store_true",
                        help="Fetch a longer history and fill every missing trading date since the first stored one.")
    parser.add_argument("--rebuild-paper-ledger", action="store_true",
                        help="Replay the recorded paper signals and rewrite the ledger.")
    args = parser.parse_args()
    run(overwrite=args.overwrite, as_of=args.as_of, backfill_missing=args.backfill_missing,
        rebuild_paper_ledger=args.rebuild_paper_ledger)
