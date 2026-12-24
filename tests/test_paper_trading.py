import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

import paper_trading
from config import MARKET_BENCHMARK, SECTOR_ETFS


SECTORS = list(SECTOR_ETFS)


def scored_for(date: str) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Date": pd.Timestamp(date),
            "Ticker": f"TEST{index:02d}",
            "Sector": sector,
            "GlobalScore": 100 - index * 5,
            "ModelVersion": "test_v1",
        }
        for index, sector in enumerate(SECTORS)
    ])


def prices_for(date: str, overrides: dict[str, float] | None = None) -> pd.DataFrame:
    values = {symbol: 100.0 for symbol in set(SECTOR_ETFS.values()) | {MARKET_BENCHMARK}}
    values.update(overrides or {})
    return pd.DataFrame([
        {"Date": pd.Timestamp(date), "Ticker": symbol, "Close": close}
        for symbol, close in values.items()
    ])


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_initialization_creates_pending_signal_without_live_order(self):
        state = paper_trading.initialize_from_history(
            scored_for("2026-08-03"), self.data_dir
        )

        self.assertIsNotNone(state["pending_signal"])
        self.assertEqual(state["active_top"], [])
        self.assertEqual(state["top5_equity"], 1.0)
        self.assertFalse((self.data_dir / paper_trading.ORDERS_FILE).exists())
        signals = pd.read_csv(self.data_dir / paper_trading.SIGNALS_FILE)
        self.assertEqual(signals.loc[0, "Status"], "Pending")
        self.assertEqual(signals.loc[0, "EntryRule"], "Next trading-day close")

    def test_next_close_execution_costs_and_daily_mark_to_market(self):
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        state = paper_trading.update(
            scored_for("2026-08-04"), prices_for("2026-08-04"), self.data_dir
        )

        self.assertAlmostEqual(state["top5_equity"], 0.999, places=12)
        self.assertAlmostEqual(state["long_short_equity"], 0.998, places=12)
        orders = pd.read_csv(self.data_dir / paper_trading.ORDERS_FILE)
        self.assertEqual(orders.loc[0, "LiveOrder"], "NO — PAPER ONLY")
        self.assertAlmostEqual(orders.loc[0, "TopTurnover"], 1.0)
        self.assertAlmostEqual(orders.loc[0, "BottomTurnover"], 1.0)

        top_symbols = [SECTOR_ETFS[sector] for sector in state["active_top"]]
        bottom_symbols = [SECTOR_ETFS[sector] for sector in state["active_bottom"]]
        overrides = {symbol: 101.0 for symbol in top_symbols}
        overrides.update({symbol: 99.0 for symbol in bottom_symbols})
        overrides[MARKET_BENCHMARK] = 100.5
        state = paper_trading.update(
            scored_for("2026-08-05"), prices_for("2026-08-05", overrides), self.data_dir
        )

        self.assertAlmostEqual(state["top5_equity"], 0.999 * 1.01, places=12)
        self.assertAlmostEqual(state["long_short_equity"], 0.998 * 1.02, places=12)
        self.assertAlmostEqual(state["spy_equity"], 1.005, places=12)

    def test_same_date_is_idempotent_and_signal_cadence_is_ten_days(self):
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        state = None
        dates = pd.bdate_range("2026-08-04", periods=10)
        for date in dates:
            label = date.strftime("%Y-%m-%d")
            state = paper_trading.update(scored_for(label), prices_for(label), self.data_dir)

        self.assertIsNotNone(state["pending_signal"])
        self.assertEqual(state["pending_signal"]["signal_date"], dates[-1].strftime("%Y-%m-%d"))
        ledger_before = pd.read_csv(self.data_dir / paper_trading.LEDGER_FILE)
        same = paper_trading.update(
            scored_for(dates[-1].strftime("%Y-%m-%d")),
            prices_for(dates[-1].strftime("%Y-%m-%d")),
            self.data_dir,
        )
        ledger_after = pd.read_csv(self.data_dir / paper_trading.LEDGER_FILE)
        self.assertEqual(len(ledger_before), len(ledger_after))
        self.assertEqual(same, state)

    def test_a_single_move_is_counted_once_not_compounded_daily(self):
        """Regression: returns were measured against the last rebalance price every day."""
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        paper_trading.update(scored_for("2026-08-04"), prices_for("2026-08-04"), self.data_dir)
        state = None
        for date in pd.bdate_range("2026-08-05", periods=5):
            label = date.strftime("%Y-%m-%d")
            state = paper_trading.update(
                scored_for(label), prices_for(label, {MARKET_BENCHMARK: 101.0}), self.data_dir
            )
        self.assertAlmostEqual(state["spy_equity"], 1.01, places=12)
        ledger = pd.read_csv(self.data_dir / paper_trading.LEDGER_FILE)
        self.assertAlmostEqual(ledger["SPYDailyReturn"].iloc[-5], 0.01, places=12)
        self.assertTrue((ledger["SPYDailyReturn"].iloc[-4:].abs() < 1e-12).all())

    def test_returns_use_one_price_basis_from_the_same_fetch(self):
        """A dividend restates older adjusted closes; the checkpointed price must not be used."""
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        paper_trading.update(scored_for("2026-08-04"), prices_for("2026-08-04"), self.data_dir)
        # Next day's fetch: every earlier close restated 1% lower, today flat on that basis.
        fetch = pd.concat([
            prices_for("2026-08-04", {s: 99.0 for s in set(SECTOR_ETFS.values()) | {MARKET_BENCHMARK}}),
            prices_for("2026-08-05", {s: 99.0 for s in set(SECTOR_ETFS.values()) | {MARKET_BENCHMARK}}),
        ])
        state = paper_trading.update(scored_for("2026-08-05"), fetch, self.data_dir)
        self.assertAlmostEqual(state["spy_equity"], 1.0, places=12)
        self.assertAlmostEqual(state["top5_equity"], 0.999, places=12)

    def test_cadence_counts_trading_days_even_when_runs_are_missed(self):
        days = pd.bdate_range("2026-08-03", periods=12)
        fetch = pd.concat([prices_for(d.strftime("%Y-%m-%d")) for d in days])
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        state = None
        for date in list(days[1:4]) + [days[10]]:  # six runs missed before the last one
            label = date.strftime("%Y-%m-%d")
            state = paper_trading.update(scored_for(label), fetch, self.data_dir)
        self.assertEqual(state["last_signal_date"], days[10].strftime("%Y-%m-%d"))
        self.assertEqual(state["trading_days_since_signal"], 0)

    def _replay(self, data_dir, days, fetch):
        paper_trading.initialize_from_history(scored_for(days[0].strftime("%Y-%m-%d")), data_dir)
        state = None
        for date in days[1:]:
            label = date.strftime("%Y-%m-%d")
            state = paper_trading.update(scored_for(label), fetch, data_dir)
        return state

    def _moving_fetch(self, days):
        frames = []
        for index, date in enumerate(days):
            overrides = {
                symbol: 100.0 * (1 + 0.002 * ((index * (rank + 3)) % 7 - 3) + 0.001 * index)
                for rank, symbol in enumerate(sorted(set(SECTOR_ETFS.values()) | {MARKET_BENCHMARK}))
            }
            frames.append(prices_for(date.strftime("%Y-%m-%d"), overrides))
        return pd.concat(frames)

    def test_rebuild_reproduces_a_clean_replay(self):
        days = pd.bdate_range("2026-08-03", periods=25)
        fetch = self._moving_fetch(days)
        expected = self._replay(self.data_dir, days, fetch)
        files = [paper_trading.LEDGER_FILE, paper_trading.ORDERS_FILE,
                 paper_trading.SIGNALS_FILE, paper_trading.STATE_FILE]
        before = {name: (self.data_dir / name).read_text(encoding="utf-8") for name in files}

        rebuilt = paper_trading.rebuild(fetch, self.data_dir)

        self.assertEqual(rebuilt, expected)
        for name in files:
            with self.subTest(file=name):
                self.assertEqual((self.data_dir / name).read_text(encoding="utf-8"), before[name])
        self.assertEqual(len(pd.read_csv(self.data_dir / paper_trading.ORDERS_FILE)), 3)

    def test_version_1_checkpoint_is_migrated_by_rebuilding(self):
        days = pd.bdate_range("2026-08-03", periods=15)
        fetch = self._moving_fetch(days)
        expected = self._replay(self.data_dir, days[:-1], fetch)
        # Corrupt the accounting the way version 1 did and mark the checkpoint as old.
        state_path = self.data_dir / paper_trading.STATE_FILE
        old = json.loads(state_path.read_text(encoding="utf-8"))
        old.update(version=1, top5_equity=9.0, long_short_equity=9.0, spy_equity=9.0)
        state_path.write_text(json.dumps(old), encoding="utf-8")
        ledger_path = self.data_dir / paper_trading.LEDGER_FILE
        ledger = pd.read_csv(ledger_path)
        ledger["SPYEquity"] = 9.0
        ledger.to_csv(ledger_path, index=False)
        self.assertTrue(paper_trading.dashboard_payload(self.data_dir)["needs_rebuild"])

        last = days[-1].strftime("%Y-%m-%d")
        state = paper_trading.update(scored_for(last), fetch, self.data_dir)

        self.assertEqual(state["version"], paper_trading.STATE_VERSION)
        self.assertEqual(state["last_processed_date"], last)
        ledger = pd.read_csv(ledger_path)
        self.assertEqual(len(ledger), len(days))
        self.assertAlmostEqual(ledger["SPYEquity"].iloc[-2], expected["spy_equity"], places=12)
        self.assertLess(ledger["SPYEquity"].max(), 2.0)
        self.assertFalse(paper_trading.dashboard_payload(self.data_dir)["needs_rebuild"])

    def test_equal_weight_comparator_averages_every_sector_etf(self):
        paper_trading.initialize_from_history(scored_for("2026-08-03"), self.data_dir)
        state = paper_trading.update(scored_for("2026-08-04"), prices_for("2026-08-04"), self.data_dir)
        self.assertEqual(state["equal_weight_equity"], 1.0)  # starts with SPY, no entry cost
        # Only the middle sector moves: it is in neither the top nor the bottom five.
        middle = (set(SECTORS) - set(state["active_top"]) - set(state["active_bottom"])).pop()
        state = paper_trading.update(
            scored_for("2026-08-05"), prices_for("2026-08-05", {SECTOR_ETFS[middle]: 111.0}), self.data_dir
        )
        self.assertAlmostEqual(state["equal_weight_equity"], 1.01, places=12)
        self.assertAlmostEqual(state["top5_equity"], 0.999, places=12)
        self.assertEqual(state["spy_equity"], 1.0)

    def _strip_equal_weight(self):
        """Make the files look as they did before the comparator existed."""
        ledger_path = self.data_dir / paper_trading.LEDGER_FILE
        added = ["EqualWeightEquity", "EqualWeightDailyReturn"]
        pd.read_csv(ledger_path, dtype=str, keep_default_na=False).drop(columns=added).to_csv(ledger_path, index=False)
        state_path = self.data_dir / paper_trading.STATE_FILE
        state = json.loads(state_path.read_text(encoding="utf-8"))
        del state["equal_weight_equity"]
        state_path.write_text(json.dumps(state), encoding="utf-8")

    def test_equal_weight_is_added_to_an_older_ledger_without_changing_it(self):
        days = pd.bdate_range("2026-08-03", periods=15)
        fetch = self._moving_fetch(days)
        expected = self._replay(self.data_dir, days, fetch)
        read = lambda: pd.read_csv(self.data_dir / paper_trading.LEDGER_FILE, dtype=str, keep_default_na=False)
        complete = read()
        self._strip_equal_weight()

        payload = paper_trading.dashboard_payload(self.data_dir)
        self.assertIsNone(payload["latest"]["equal_weight_equity"])
        self.assertEqual(payload["equity"]["equal_weight"], [None] * len(days))
        self.assertFalse(payload["needs_rebuild"])

        # Prices that miss the newest row cannot fill it; nothing is written.
        self.assertFalse(paper_trading.fill_equal_weight(fetch[fetch["Date"] < days[-1]], self.data_dir))
        self.assertNotIn("EqualWeightEquity", read().columns)

        self.assertTrue(paper_trading.fill_equal_weight(fetch, self.data_dir))
        filled = read()
        old = [c for c in complete.columns if not c.startswith("EqualWeight")]
        pd.testing.assert_frame_equal(filled[old], complete[old])
        for column in ["EqualWeightEquity", "EqualWeightDailyReturn"]:
            pd.testing.assert_series_equal(
                filled[column].astype(float), complete[column].astype(float), rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(paper_trading.load_state(self.data_dir)["equal_weight_equity"],
                               expected["equal_weight_equity"], places=12)
        self.assertFalse(paper_trading.fill_equal_weight(fetch, self.data_dir))

    def test_equal_weight_leaves_a_row_blank_when_its_prices_are_gone(self):
        days = pd.bdate_range("2026-08-03", periods=8)
        fetch = self._moving_fetch(days)
        self._replay(self.data_dir, days, fetch)
        self._strip_equal_weight()
        self.assertTrue(paper_trading.fill_equal_weight(fetch[fetch["Date"] != days[4]], self.data_dir))
        values = paper_trading.dashboard_payload(self.data_dir)["equity"]["equal_weight"]
        self.assertEqual([v is None for v in values], [i == 4 for i in range(8)])


if __name__ == "__main__":
    unittest.main()
