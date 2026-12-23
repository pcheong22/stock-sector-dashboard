"""Offline tests for the fetch checks, as-of features and the daily runner."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import data_fetch
import paper_trading
import run_daily
import storage
from config import MARKET_BENCHMARK, SECTOR_ETFS, all_tickers
from features import build_features
from tests.helpers import synthetic_prices


class PriceCheckTests(unittest.TestCase):
    def setUp(self):
        self.prices = synthetic_prices()
        self.latest = self.prices["Date"].max()

    def test_incomplete_newest_bar_is_dropped_and_previous_date_is_used(self):
        raw = self.prices.copy()
        raw.loc[raw["Date"] == self.latest, "Close"] = np.nan
        cleaned = data_fetch.clean_price_history(raw)
        as_of, missing = data_fetch.check_price_history(cleaned)
        self.assertLess(as_of, self.latest)
        self.assertEqual(missing, [])
        self.assertFalse(cleaned["Close"].isna().any())

    def test_todays_bar_is_ignored_until_the_new_york_session_is_final(self):
        day = self.latest.to_pydatetime()
        at = lambda hour, minute: datetime(day.year, day.month, day.day, hour, minute, tzinfo=data_fetch.MARKET_TZ)
        before_open = data_fetch.drop_unfinished_session(self.prices, now=at(7, 15))
        mid_session = data_fetch.drop_unfinished_session(self.prices, now=at(13, 0))
        after_close = data_fetch.drop_unfinished_session(self.prices, now=at(16, 30))
        self.assertLess(before_open["Date"].max(), self.latest)
        self.assertLess(mid_session["Date"].max(), self.latest)
        self.assertEqual(after_close["Date"].max(), self.latest)
        self.assertEqual(len(after_close), len(self.prices))

    def test_missing_sector_etf_fails_before_anything_is_stored(self):
        etf = next(iter(SECTOR_ETFS.values()))
        broken = self.prices[~((self.prices["Ticker"] == etf) & (self.prices["Date"] == self.latest))]
        with self.assertRaisesRegex(data_fetch.DataQualityError, etf):
            data_fetch.check_price_history(broken)

    def test_a_few_stale_tickers_are_reported_but_many_fail(self):
        tickers = all_tickers()
        stale = lambda names: self.prices[
            ~(self.prices["Ticker"].isin(names) & (self.prices["Date"] > self.latest - pd.Timedelta(days=30)))
        ]
        _, missing = data_fetch.check_price_history(stale(tickers[:2]))
        self.assertEqual(missing, sorted(tickers[:2]))
        with self.assertRaisesRegex(data_fetch.DataQualityError, "universe tickers"):
            data_fetch.check_price_history(stale(tickers[:8]))

    def test_features_skip_stale_tickers_and_respect_as_of(self):
        ticker = all_tickers()[0]
        prices = self.prices[
            ~((self.prices["Ticker"] == ticker) & (self.prices["Date"] > self.latest - pd.Timedelta(days=30)))
        ]
        feats = build_features(prices)
        self.assertNotIn(ticker, set(feats["Ticker"]))
        self.assertEqual(len(feats), len(all_tickers()) - 1)

        earlier = sorted(self.prices["Date"].unique())[-6]
        as_of = build_features(self.prices, as_of=earlier)
        truncated = build_features(self.prices[self.prices["Date"] <= earlier])
        self.assertTrue((as_of["Date"] == earlier).all())
        pd.testing.assert_frame_equal(as_of, truncated)


class DailyRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp.name)
        self.patch = mock.patch.multiple(
            storage,
            DATA_DIR=self.data_dir,
            PARQUET_DIR=self.data_dir / "history_parquet",
            CSV_MIRROR=self.data_dir / "history.csv",
        )
        self.patch.start()
        self.prices = synthetic_prices()
        self.days = sorted(self.prices["Date"].unique())

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def run_through(self, day, **kwargs):
        visible = self.prices[self.prices["Date"] <= day]
        with mock.patch.object(data_fetch, "fetch_price_history", return_value=visible):
            run_daily.run(**kwargs)

    def test_missed_days_are_filled_in_order_and_reruns_change_nothing(self):
        self.run_through(self.days[-6])
        self.run_through(self.days[-5])
        self.run_through(self.days[-1])  # three runs were missed in between

        self.assertEqual(storage.stored_dates(), self.days[-6:])
        history = storage.read_history()
        notes = history.groupby("Date")["CorporateActionNote"].first()
        self.assertTrue(notes.loc[self.days[-4:-1]].str.startswith("Backfilled").all())
        self.assertTrue(notes.loc[[self.days[-6], self.days[-5], self.days[-1]]].isna().all())

        ledger = pd.read_csv(self.data_dir / paper_trading.LEDGER_FILE)
        self.assertEqual(ledger["Date"].tolist(), [d.strftime("%Y-%m-%d") for d in self.days[-6:]])
        self.assertEqual(ledger["Event"].str.contains("Backfilled").sum(), 3)

        before = {p.name: p.read_bytes() for p in self.data_dir.glob("*.*")}
        self.run_through(self.days[-1])
        after = {p.name: p.read_bytes() for p in self.data_dir.glob("*.*")}
        self.assertEqual(before, after)

    def test_ledger_catches_up_on_days_that_are_already_stored(self):
        for day in self.days[-5:]:
            self.run_through(day)
        ledger_path = self.data_dir / paper_trading.LEDGER_FILE
        equity = ["Date", "Top5Equity", "LongShortEquity", "SPYEquity"]
        expected = pd.read_csv(ledger_path)[equity]
        # Rewind the ledger two days while the store keeps every date.
        rewind_to = self.days[-3].strftime("%Y-%m-%d")
        paper_trading.rebuild(self.prices, self.data_dir, through=rewind_to)
        self.assertEqual(paper_trading.checkpoint_date(self.data_dir), rewind_to)

        self.run_through(self.days[-1])

        pd.testing.assert_frame_equal(pd.read_csv(ledger_path)[equity], expected, rtol=1e-12, atol=1e-12)

    def test_rebuild_refuses_to_drop_days_the_prices_do_not_cover_yet(self):
        for day in self.days[-3:]:
            self.run_through(day)
        before = (self.data_dir / paper_trading.LEDGER_FILE).read_bytes()
        not_final_yet = self.prices[self.prices["Date"] < self.days[-1]]
        with self.assertRaisesRegex(ValueError, "complete prices end at"):
            paper_trading.rebuild(not_final_yet, self.data_dir)
        self.assertEqual((self.data_dir / paper_trading.LEDGER_FILE).read_bytes(), before)

    def test_csv_mirror_uses_one_date_format_and_matches_parquet(self):
        self.run_through(self.days[-2])
        self.run_through(self.days[-1])
        raw = pd.read_csv(self.data_dir / "history.csv", dtype=str)
        self.assertTrue(raw["Date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all())
        mirror = pd.read_csv(self.data_dir / "history.csv", parse_dates=["Date"])
        pd.testing.assert_frame_equal(
            storage.read_history(), mirror[storage.SCHEMA_COLUMNS],
            check_dtype=False, rtol=1e-12, atol=1e-12,
        )

    def test_bad_fetch_stores_nothing(self):
        self.run_through(self.days[-2])
        broken = self.prices[
            ~((self.prices["Ticker"] == MARKET_BENCHMARK) & (self.prices["Date"] == self.days[-1]))
            & ~((self.prices["Ticker"] == "XLK") & (self.prices["Date"] >= self.days[-2]))
        ]
        with mock.patch.object(data_fetch, "fetch_price_history", return_value=broken):
            with self.assertRaises(data_fetch.DataQualityError):
                run_daily.run()
        self.assertEqual(storage.stored_dates(), [self.days[-2]])

    def test_as_of_rebuilds_one_past_date_without_touching_the_ledger(self):
        self.run_through(self.days[-3])
        self.run_through(self.days[-1], as_of=self.days[-4].strftime("%Y-%m-%d"))
        self.assertEqual(storage.stored_dates(), [self.days[-4], self.days[-3]])
        self.assertEqual(paper_trading.checkpoint_date(self.data_dir), self.days[-3].strftime("%Y-%m-%d"))


if __name__ == "__main__":
    unittest.main()
