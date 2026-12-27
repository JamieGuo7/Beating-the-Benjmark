# v3 plan: pooled model

Revised 11 Dec 2026. Papers: `research/pooled_lstm/`.

## Why

- v2 trained one LSTM per stock. On the held-out year it had no skill (IC −0.004).
- One ridge trained on all stocks scored +0.041 on the same 11 dates, so the model was
  the problem, not the year. (IC: how well the predicted ranking matches the real one.)
- The papers say: train on all stocks together, rank everything within each day, keep
  models small, add the sector, try a ranking loss, and leave out economic data.
- Expect small effects. A tie with ridge is a fair result.

## Fixed design

- **Stocks:** every stock ever seen in ESGU. This has survivorship bias, which every
  result must say.
- **Features:** fixed to `config.FEATURE_COLS`. Each is ranked within the day from -1 to
  1, and missing values become 0. No per-stock scaling or PCA.
- **Target:** the stock's rank that day by its return over the next 21 trading days,
  from -1 to 1.
- **Sector:** each sector becomes 2 learned numbers, added at the net's last layer.
- **Neural nets:** an MLP (32 then 16 units) and an LSTM (32 units, last 21 days).
  Dropout 0.1, Adam, average of 3 random starts. Training stops after 10 passes with no
  improvement on the validation year. No hyperparameter search.
- **Losses:** squared error, and ListNet (k = 5), which cares most about the top stocks.
  The nets learn one day at a time. v2's `directional_loss` is dropped.
- **Walk-forward:** retrain every year on all earlier years, use the year before the test
  year for validation, then predict the test year. Test years end at `DATA_CUTOFF`
  (2025-10-31).
- **No overlap:** leave a 21-day gap between splits, so no target reaches into the next
  one.

## The models (6 trained)

| Name | Model | Loss |
|---|---|---|
| ridge | ridge on all stocks (the one to beat) | squared error |
| LR | LightGBM trees (lambdarank) | ranking |
| M-mse / M-list | MLP | squared error / ListNet |
| L-mse / L-list | LSTM | squared error / ListNet |

Two simple rules are scored for comparison, with no training: reversal (last month's
losers) and momentum (the past year's winners, skipping the latest month).

## Scoring (walk-forward only)

- **Main score:** average IC across the test dates, with a Newey-West t-stat, which allows
  for results on nearby dates being related.
- **Also report:** IC per year, % of dates above zero, turnover, and the top 10% minus the
  bottom 10% after 15 bps fees.
- **A model beats ridge** if its IC gain has p < 0.05 after the Holm correction, which
  raises the bar because 5 models are being compared.
- **Report how big a gap we could detect,** from how much ridge's IC varies by date.
- **Finalist:** the model with the best IC, or two if two beat ridge.

## Held-out year (once, after Jamie approves the finalist)

- Score the finalist and ridge on the 11 held-out dates, both retrained the same way. The
  finalist is confirmed if its IC is at least ridge's.
- Turn scores into Black-Litterman views with the Grinold-Kahn formula, replacing v2's
  `calculate_omega`:
  - expected return: Q = IC × σ × z
  - uncertainty: Ω = σ²(1 − IC²)
  - IC is the validation IC, halved to be cautious. σ is the stock's volatility and z its
    score.
- Backtest against ESGU and equal weight. Report net return, Sharpe, t-stat, deflated
  Sharpe, drawdown and beta.
- This year was already used to score v2, ridge and GBRT, so it is a second look, not a
  clean test.

## Ground rules

- The plan is fixed before any training.
- The held-out year isn't scored until the last step.
- Every trained model goes in `docs/models_tried.md`. The deflated Sharpe uses its total.
- Each run records the git commit and which files had uncommitted changes.

## Details (fixed in step 2, in `trader/v3/spec.py`)

- **Data:** 349 stocks, 11 sectors, prices from `esgu_ohlcv_2026-12-11.csv`.
- **Usable rows:** a stock counts on a day if it has every feature except `ear_2d`. Only
  those rows are ranked.
- **Cutoff:** targets ending after it are blanked when the data is built.
- **Splits:** a date belongs to a split only if its next 21 days end inside that split.
  Features look backward, so they may use earlier splits.
- **Test dates:** 76 across 2019–2025, every 21st trading day from 1 January. The first
  model trains on 2015–2017.
- **Training and validation dates:** every 5th trading day. Models train on the training
  years only. Validation is for deciding when to stop, and for the validation IC.
- **LR:** average of 3 random starts, up to 500 trees, stopping after 50 with no
  improvement.
- **Beating ridge:** a one-sided test on the IC gain at each date, Holm-corrected over the
  5 other models.
- **Held-out dates:** the same 11 as the v2 backtest, 2025-11-03 to 2026-09-04.
- **Models tried** starts at 1,714: every model trained on this data since v0.
- **Deviation (12 Dec 2026, after seeing the held-out IC, before the backtest):**
  Ω = τσ²(1 − IC²), with τ = 0.025. The original left out τ, so each view got only about
  2% of the weight. See `trader/v3/views.py`.

## Steps

1. **Data:** fill the 72 missing sectors and refresh the data. STOP.
2. **Build:** `trader/v3/` and its tests. STOP for Jamie to commit.
3. **Run** every model on walk-forward and report one table. STOP.
4. **Held-out year** for the approved finalist. Write it up in `docs/results.md`, bad
   results included.
