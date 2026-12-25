# Daily Stock & Sector Ranking Dashboard

A daily-use dashboard built on a momentum / relative-strength model, with
append-only historical storage from day one. A GitHub Actions job scores
~110 large-cap stocks across the 11 sectors after each US close, stores the
day, and publishes a static dashboard with GitHub Pages.

- **Dashboard:** `docs/index.html`, served by GitHub Pages
  (`https://<user>.github.io/stock-sector-dashboard/`).
- **Leading stocks:** `docs/leaders.html`, linked from the top of the dashboard.
  The private `leadership-scanner` repo builds it and pushes it here after each
  scan, so nothing in this repo generates it and edits made here are overwritten.
- **Data:** `data/` — the historical store is the project's most valuable
  long-term asset, so nothing in normal operation overwrites or deletes it.

## Architecture

```
ScoringEngine          (scoring_engine.py — abstract interface)
    ↓
MomentumModel           (momentum_model.py — only implementation today)
    ↓
Scores
```

The dashboard only ever reads from the storage layer; the storage layer
only ever receives output from a `ScoringEngine`.

## Files

| File | Role |
|---|---|
| `config.py` | Stock universe, sector mapping, benchmark/sector ETFs, data-quality limit |
| `data_fetch.py` | Daily price pull (Yahoo Finance via `yfinance`) and the checks that decide whether a day is safe to store |
| `features.py` | Feature engineering (returns, RSI, trend R², vol, relative strength), for the latest date or any past date |
| `scoring_engine.py` | `ScoringEngine` abstract interface |
| `momentum_model.py` | `MomentumModel`, the first `ScoringEngine` implementation |
| `storage.py` | Append-only historical Parquet store plus a CSV mirror |
| `run_daily.py` | The daily script: fetch → validate → features → score → store → paper portfolio |
| `paper_trading.py` | Paper-only Top-5 and Top-minus-Bottom portfolio ledger; no broker integration |
| `generate_html.py` | Builds the static dashboard in `docs/` from `templates/dashboard.html` |
| `dashboard.py` | Optional Streamlit UI over the same data |
| `decision_journal.py` | Phase 2 decision log + Phase 3 batch outcome review |
| `.github/workflows/daily.yml` | The scheduled job |

## How the daily job works

The workflow runs twice per trading day and is safe to run any number of times:

- **21:30 UTC, Mon–Fri** — the primary run (4:30pm New York in winter,
  5:30pm in summer).
- **23:30 UTC, Mon–Fri** — a catch-up run. It does nothing if the day is
  already stored.

Both are deliberately before 8pm New York. Yahoo has been seen returning a
day's bar with no closing price later that evening (the runs GitHub delayed
past that point in September 2026 hit this). Such a run now simply finds
nothing new and a later run fills the day in.

Yahoo can also stop serving a past day altogether (see 2026-12-22 under
*Known data caveats*). The run warns about it, the paper ledger still counts
the day toward its 10-day cadence and folds the move into the next day's row,
and when the prices come back the ledger rebuilds itself so the day gets its
own row.

Each run:

1. Fetches ~14 months of prices and drops incomplete bars. A bar dated today
   is ignored until the New York session has closed.
2. Checks the data **before storing anything**: SPY and every sector ETF must
   have a bar for the run date, and at most `MAX_MISSING_TICKERS` (5) universe
   tickers may be missing. Otherwise the run fails and stores nothing.
3. Skips (and reports) any ticker with no bar on the run date instead of
   scoring it on a stale price. If the same ticker keeps appearing in that
   warning, it has probably been delisted or renamed — replace it in
   `config.py`.
4. Stores the day, and **fills in any trading date the store is missing**
   (within about two months — as far back as the fetched history allows a
   full 12-month feature window). Filled days carry a `Backfilled on …` note
   in `CorporateActionNote` because they use prices as restated on the day
   they were filled, not as seen live. A missed date whose prices are still
   incomplete is skipped with a warning and tried again on every later run; it
   never stops newer days from being stored. Until it is complete, the paper
   ledger folds it into the next day's row.
5. Advances the paper portfolio, regenerates `docs/`, and commits `data/` and
   `docs/`. If something else pushed in the meantime (a journal entry), it
   rebases and retries.

If a scheduled run fails, the workflow opens an issue titled **“Daily pipeline
is failing”** (and comments on it for repeat failures); the issue closes
itself on the next successful scheduled run. The dashboard also shows a
**stale data** banner when the newest stored date is more than four days old.

### Running it by hand

Actions tab → *Daily Stock & Sector Scoring* → **Run workflow**. The options:

| Option | What it does |
|---|---|
| *(none)* | A normal run |
| `backfill_missing` | Fetches 3 years of prices and fills **every** missing trading date since the first stored one |
| `rebuild_paper_ledger` | Replays the recorded paper signals with fresh prices and rewrites the ledger |
| `as_of` | Builds or replaces one specific date |
| `dry_run` | Does everything except commit; uploads `data/` and `docs/` as an artifact |

The same switches exist locally:

```bash
pip install -r requirements.lock      # Python 3.11
python run_daily.py                   # normal run
python run_daily.py --backfill-missing
python run_daily.py --rebuild-paper-ledger
python run_daily.py --as-of 2026-09-21
python generate_html.py               # rebuild docs/
python -m unittest discover           # tests (no network needed)
streamlit run dashboard.py            # optional Streamlit UI
```

**Adjusting the schedule:** edit the `cron:` lines in
`.github/workflows/daily.yml` (`minute hour day month weekday`, always UTC).

## The dashboard

`docs/index.html` holds the latest date, the sector trend series and the
paper portfolio. Each stored date also has a small `docs/data/YYYY-MM-DD.json`
that the page fetches only when you pick that date, so the page stays small
and a daily commit adds one small file. (Opening `index.html` straight from
disk shows the latest date only; older dates need the published site.)

- **Sector Rankings** — average score, breadth, and rank/score/breadth change
  versus the prior stored date, each sector's rank a week and a month earlier
  (5 and 21 trading days), and a trend chart: pick a sector (or click its row)
  to highlight it against the others.
- **Global Rankings** — all stocks, with places moved since the prior date.
- **Sector Drill-Down** — every feature for one sector's stocks.
- **Paper Portfolio** — the Top 5's return and its gap to equal weight and to
  SPY, the return curves, and the full ledger.
- **Log a Decision** — writes to `data/decision_journal.csv` through the
  GitHub API. The page is public, so use a **fine-grained token limited to
  this repository with only “Contents: Read and write”**, with an expiry. It
  is stored only in your browser.

## Prospective paper portfolio

The daily pipeline maintains a deliberately non-live paper portfolio. Its
rules are frozen so the prospective results remain comparable:

- rank the 11 dashboard sectors by average constituent `GlobalScore`;
- select the Top 5 and Bottom 5 every 10 trading days;
- execute hypothetically at the next trading-day close using the mapped
  sector ETFs;
- charge 10 basis points one-way on measured sector-membership turnover;
- track Top 5 Long, Top 5 minus Bottom 5, SPY, and an equal-weight mix of all
  11 sector ETFs from a $1 starting value.

**Compare Top 5 with equal weight, not only with SPY.** SPY is dominated by its
largest sectors, so simply holding sectors equally can beat or trail it by
several points without any ranking skill. The equal-weight line averages the
daily returns of all 11 sector ETFs the same way the Top 5 line averages its
five, so the gap between them is what the ranking (less its costs) adds. Like
SPY it pays no costs. It was added in December 2026: the first daily run
afterwards fills in its whole history. Adding it does not change any recorded
figure; only a ledger rebuild, such as the one that follows when Yahoo restores
a dropped day, recomputes the others.

Each day's return is measured from the previous processed close to the run
date's close, both taken from the same price fetch, so dividends are counted
and both prices are on one adjustment basis. The 10-day cadence counts real
trading days, so a missed run cannot stretch a holding period.

The files `data/paper_trading_signals.csv`, `data/paper_trading_orders.csv`,
`data/paper_trading_ledger.csv`, and `data/paper_trading_state.json` are the
audit trail. Every recorded order is explicitly labeled `NO — PAPER ONLY`.
There is no broker API, order routing, or live-capital capability.

## Known data caveats

- **Paper ledger before December 2026.** The first version of the ledger
  measured each day's move against the price at the last rebalance and then
  compounded that every day, which overstated every gain and loss (it showed
  SPY at 1.46x when it was roughly 0.95x). The ledger is rebuilt from the
  recorded signals — which sectors were picked on which date is unchanged;
  only the accounting is recomputed. Git history keeps the old files.
- **Retired tickers.** EA, WBD, AVB and EQR stopped trading between August
  and October 2026 but kept being scored on frozen prices (with neutral
  scores of roughly 40–65) until they were replaced by TTWO, LYV, CBRE and CCI
  in December 2026. Their rows remain in the append-only history and slightly
  distort the Communication Services and Real Estate sector averages over
  that period.
- **Missed days.** 2026-07-13, 07-30, 09-21 and 09-28 to 10-02 had no run.
  Once filled with `backfill_missing` they carry the backfill note described
  above. While they were missing, the "every 10 trading days" signal cadence
  counted stored days, so the 09-16 → 10-08 cycle really spanned 16.
- **2026-12-22.** The day was scored live, but from that night Yahoo stopped
  returning its prices. Until they come back, the paper ledger has no row for
  it (the 12-23 row covers both days and says so) and scores from 12-23
  onward are computed without that bar, so their "1-day" and longer return
  windows are one trading day longer than labelled across it.
- **Stored `Price` is the adjusted close as of the day it was stored.** A
  later dividend or split restates earlier adjusted prices, so comparing
  stored prices across such an event (as `decision_journal.batch_review`
  does) is approximate.

## Decisions made while implementing

- **Decision Journal Outcome-field sequencing:** resolved as a **Phase 3
  batch review**, not a Phase 2 daily task. See the docstring at the top of
  `decision_journal.py`.
- **MomentumModel feature weights** are a reasonable starting composite
  consistent with the project's momentum/relative-strength framing, not a
  transcription of AION's exact internal weights. More precise validated
  weights drop into `FEATURE_WEIGHTS` in `momentum_model.py`.
- **Universe** (`config.py`) is ~110 liquid large-caps across 11 sectors —
  enough to make every view meaningful without pretending to be a full
  market census. Expand it freely.

## Next steps (per the handoff doc)

1. Use the dashboard every trading day for two weeks (Phase 2) — no new
   features unless something is actually broken.
2. Log each decision from the **Log a Decision** tab (or
   `decision_journal.log_decision(...)`).
3. At the two-week mark, move to Phase 3: run
   `decision_journal.batch_review()` to propose Outcomes, then let cited
   journal evidence (not vibes) drive whatever comes next.
