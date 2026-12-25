import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import generate_html
import storage

REPO_HISTORY = Path(__file__).resolve().parents[1] / "data" / "history.csv"


def strict_loads(raw):
    return json.loads(
        raw,
        parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
    )


class NormalizeJsonValueTests(unittest.TestCase):
    def test_recursively_normalizes_non_finite_and_numpy_pandas_scalars(self):
        value = {
            "nested": [
                float("nan"),
                (float("inf"), float("-inf")),
                np.array([np.float32(1.25), np.float64(np.nan)]),
            ],
            "integer": np.int64(7),
            "boolean": np.bool_(True),
            "missing": pd.NA,
            "not_a_time": pd.NaT,
        }

        normalized = generate_html.normalize_json_value(value)

        self.assertEqual(
            normalized,
            {
                "nested": [None, [None, None], [1.25, None]],
                "integer": 7,
                "boolean": True,
                "missing": None,
                "not_a_time": None,
            },
        )
        self.assertEqual(
            json.loads(json.dumps(normalized, allow_nan=False)),
            normalized,
        )

    def test_unsupported_values_are_not_silently_stringified(self):
        normalized = generate_html.normalize_json_value({"value": object()})
        with self.assertRaises(TypeError):
            json.dumps(normalized, allow_nan=False)


class HistoryValidationTests(unittest.TestCase):
    def test_duplicate_date_ticker_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.csv"
            source = pd.read_csv(REPO_HISTORY).iloc[[0, 0]]
            source.to_csv(path, index=False)

            with mock.patch.object(storage, "CSV_MIRROR", path):
                with self.assertRaisesRegex(ValueError, "duplicate Date/Ticker"):
                    generate_html.load_history()

    def test_invalid_dates_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.csv"
            source = pd.read_csv(REPO_HISTORY).iloc[[0]].copy()
            source["Date"] = "not-a-date"
            source.to_csv(path, index=False)

            with mock.patch.object(storage, "CSV_MIRROR", path):
                with self.assertRaisesRegex(ValueError, "invalid Date"):
                    generate_html.load_history()


class StorageRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.storage_patch = mock.patch.multiple(
            storage,
            DATA_DIR=self.data_dir,
            PARQUET_DIR=self.data_dir / "history_parquet",
            CSV_MIRROR=self.data_dir / "history.csv",
        )
        self.storage_patch.start()
        source = pd.read_csv(REPO_HISTORY).iloc[[0]].copy()
        source["Date"] = "2026-01-02"
        self.first_day = source
        self.second_day = source.copy()
        self.second_day["Date"] = "2026-01-05"

    def tearDown(self):
        self.storage_patch.stop()
        self.temp_dir.cleanup()

    def test_same_date_cannot_be_appended_twice(self):
        storage.append_daily_run(self.first_day)

        with self.assertRaisesRegex(ValueError, "data already exists"):
            storage.append_daily_run(self.first_day)

        history = storage.read_history()
        self.assertEqual(len(history), 1)
        self.assertTrue(pd.api.types.is_datetime64_ns_dtype(history["Date"]))

    def test_date_filters_work_for_partition_strings(self):
        storage.append_daily_run(self.first_day)
        storage.append_daily_run(self.second_day)

        filtered = storage.read_history(
            columns=["Ticker", "Price"],
            start="2026-01-05",
            end="2026-01-05",
        )

        self.assertEqual(len(filtered), 1)
        self.assertEqual(list(filtered.columns), ["Ticker", "Price"])


class RepositoryHistoryIntegrityTests(unittest.TestCase):
    def test_parquet_source_matches_csv_mirror(self):
        repo_data = REPO_HISTORY.parent
        with mock.patch.multiple(
            storage,
            DATA_DIR=repo_data,
            PARQUET_DIR=repo_data / "history_parquet",
            CSV_MIRROR=REPO_HISTORY,
        ):
            parquet = storage.read_history()

        csv = pd.read_csv(REPO_HISTORY)
        csv["Date"] = pd.to_datetime(
            csv["Date"],
            format="mixed",
        ).dt.normalize()
        csv = csv[storage.SCHEMA_COLUMNS]
        csv = csv.sort_values(["Date", "Ticker"]).reset_index(drop=True)

        self.assertFalse(parquet.duplicated(["Date", "Ticker"]).any())
        pd.testing.assert_frame_equal(
            parquet,
            csv,
            check_dtype=False,
            check_categorical=False,
            rtol=1e-12,
            atol=1e-12,
        )


class PageLinkTests(unittest.TestCase):
    def test_pages_the_dashboard_links_to_exist(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "templates" / "dashboard.html").read_text(encoding="utf-8")
        links = re.findall(r'href="([^":#]+\.html)"', template)
        self.assertIn("leaders.html", links)
        for link in links:
            self.assertTrue((root / "docs" / link).exists(), link)


class SiteDataRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(storage, "CSV_MIRROR", REPO_HISTORY):
            cls.payload, cls.days = generate_html.build_site_data()

    def test_output_is_strict_json_with_missing_values_as_null(self):
        raw = generate_html.to_json(self.days)
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        self.assertEqual(strict_loads(raw), self.days)
        self.assertEqual(strict_loads(generate_html.to_json(self.payload)), self.payload)
        self.assertTrue(
            any(
                value is None
                for day in self.days.values()
                for rows in day["drill"].values()
                for row in rows
                for value in row
            )
        )

    def test_index_embeds_only_the_latest_date(self):
        payload = self.payload
        self.assertEqual(payload["latest"], payload["dates"][0])
        self.assertEqual(payload["dates"], sorted(self.days, reverse=True))
        self.assertEqual(list(payload["data"]), [payload["latest"]])
        self.assertEqual(payload["data"][payload["latest"]], self.days[payload["latest"]])

    def test_every_date_has_consistent_complete_views(self):
        dates = self.payload["dates"]
        for index, date_str in enumerate(dates):
            with self.subTest(date=date_str):
                day = self.days[date_str]
                global_count = len(day["global_rows"])
                drill_count = sum(len(rows) for rows in day["drill"].values())
                self.assertGreater(global_count, 0)
                self.assertEqual(global_count, drill_count)
                self.assertEqual(len(day["sector_rows"]), len(day["drill"]))
                for cols, rows in (
                    (day["global_cols"], day["global_rows"]),
                    (day["sector_cols"], day["sector_rows"]),
                    (day["drill_cols"], [r for rows in day["drill"].values() for r in rows]),
                ):
                    self.assertTrue(all(len(row) == len(cols) for row in rows))
                has_prior = index < len(dates) - 1
                self.assertEqual("ScoreChange" in day["sector_cols"], has_prior)
                self.assertEqual(day["prior"], dates[index + 1] if has_prior else None)

    def test_rank_changes_net_to_zero_and_match_the_prior_date(self):
        latest = self.days[self.payload["latest"]]
        prior = self.days[latest["prior"]]
        ticker, change = latest["global_cols"].index("Ticker"), latest["global_cols"].index("RankChange")
        prior_rank = {row[ticker]: rank for rank, row in enumerate(prior["global_rows"], start=1)}
        for rank, row in enumerate(latest["global_rows"], start=1):
            if row[ticker] in prior_rank:
                self.assertEqual(row[change], prior_rank[row[ticker]] - rank)
            else:
                self.assertIsNone(row[change])
        sector_change = latest["sector_cols"].index("RankChange")
        self.assertEqual(sum(row[sector_change] for row in latest["sector_rows"]), 0)

    def test_trend_series_cover_every_date_and_match_the_day_views(self):
        trends = self.payload["trends"]
        self.assertEqual(trends["dates"], sorted(self.days))
        for sector, values in trends["scores"].items():
            self.assertEqual(len(values), len(trends["dates"]), sector)
        latest = self.days[self.payload["latest"]]
        name, score = latest["sector_cols"].index("Sector"), latest["sector_cols"].index("AvgGlobalScore")
        for rank, row in enumerate(latest["sector_rows"], start=1):
            self.assertAlmostEqual(trends["scores"][row[name]][-1], row[score], delta=0.06)
            self.assertEqual(trends["ranks"][row[name]][-1], rank)

    def test_written_site_has_a_small_index_and_one_file_per_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "data").mkdir()
            (out / "data" / "1999-01-01.json").write_text("{}", encoding="utf-8")
            index = generate_html.write_site(out, self.payload, self.days)
            html = index.read_text(encoding="utf-8")
            written = sorted(p.stem for p in (out / "data").glob("*.json"))
            one_day = strict_loads((out / "data" / f"{self.payload['latest']}.json").read_text(encoding="utf-8"))

        self.assertEqual(written, sorted(self.days))
        self.assertEqual(one_day, self.days[self.payload["latest"]])
        self.assertLess(len(html), 400_000)
        self.assertNotIn("__DB_JSON__", html)
        start = html.index('<script id="db" type="application/json">') + len('<script id="db" type="application/json">')
        embedded = html[start:html.index("</script>", start)]
        self.assertNotIn("<", embedded)
        self.assertEqual(strict_loads(embedded), self.payload)
        self.assertIn("function parseCSV(text)", html)
        self.assertIn("function escHtml(val)", html)

    def test_embedded_json_cannot_close_the_script_element(self):
        embedded = generate_html.embed_json({"note": "</script><script>alert(1)</script>&"})
        self.assertNotIn("<", embedded)
        self.assertNotIn(">", embedded)
        self.assertEqual(json.loads(embedded)["note"], "</script><script>alert(1)</script>&")


if __name__ == "__main__":
    unittest.main()
