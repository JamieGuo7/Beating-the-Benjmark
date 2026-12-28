"""
Which features help? This script compares feature sets using simple, fast models.

    python -m trader.analysis.feature_ablation     # about 15 minutes

How it works:
- For each year from 2017 to 2026, train on everything before it and score on
  that year alone.
- Leave a gap before each test year, because a 21-day return that starts just
  before it would use prices from inside it.
- Fit two models: ridge (straight lines only) and gbrt (decision trees). If both
  agree, the signal is in the features and not a quirk of one model.

What is compared:
- 13 variants (VARIANTS below). The first 8 are every mix of:
    - Features: v1 or v2.
    - Units: raw values, or ranked against the other stocks that day.
    - Target: total return or residual return.
- The other 5 all add the earnings return (ear_2d):
    - v1 with it.
    - v2 with it.
    - v2 with it, without the three weakest features (pruned).
    - v2 with it, plus a flag for recent earnings news.
    - v2 with it, ranked within each sector.
- 10 paired comparisons (COMPARISONS below):
    - Each one scores two variants on the same years.
    - Most change one thing at a time, so we know what caused the gain.
- 2 stock lists:
    - Original: the first list we used.
    - Collected: every ticker we have collected.
    - Collected has some hindsight, because a stock that joins the index today
      brings its full history.

How it is scored:
- IC: how well the predicted order of the stocks matches the real order.
- We always score against the residual return:
    - This is how much a stock beat or lagged the market.
    - Some variants train on a different target, so this keeps the comparison fair.

What it can't tell you:
- How the per-ticker LSTMs would do. These models learn from all stocks at once.
- Portfolio returns or costs.

Writes runs/feature_ablation.csv (one row per variant and model) and
runs/feature_ablation.json (the same, plus every year).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

from trader.data.collector import price_file
from trader.data.sources import holdings
from trader.data.features import (
    engineer_panel,
    RAW_SUFFIX,
    TOTAL_TARGET_COL,
    RESIDUAL_TARGET_COL,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"

# The v1 feature set, kept here rather than read from config because config
# describes the *next* run and this comparison needs the old list pinned.
V1_FEATURES = [
    'dist_sma200', 'ret_21d', 'momentum_quality', 'dist_high52w',
    'efficiency_ratio', 'adx_slope', 'vol_ratio', 'NATR',
]

V2_FEATURES = [
    'beta_252', 'realised_vol', 'max_ret_21d', 'amihud', 'dollar_vol',
    'ret_5d', 'ret_21d', 'dist_high52w', 'adx_slope',
]

# Ranked within the day's sector rather than the whole day's cross-section.
SECTOR_SUFFIX = '_sn'

# The three v2 features with the weakest univariate IC.
PRUNED = ['adx_slope', 'ret_5d', 'dollar_vol']
V2_PRUNED = [f for f in V2_FEATURES if f not in PRUNED]

# (features, column suffix, training target). The empty suffix means the
# ranked column; RAW_SUFFIX means the value in its own units.
VARIANTS = {
    'v1 raw / total':      (V1_FEATURES, RAW_SUFFIX, TOTAL_TARGET_COL),
    'v1 raw / residual':   (V1_FEATURES, RAW_SUFFIX, RESIDUAL_TARGET_COL),
    'v1 rank / total':     (V1_FEATURES, '',         TOTAL_TARGET_COL),
    'v1 rank / residual':  (V1_FEATURES, '',         RESIDUAL_TARGET_COL),
    'v2 raw / total':      (V2_FEATURES, RAW_SUFFIX, TOTAL_TARGET_COL),
    'v2 raw / residual':   (V2_FEATURES, RAW_SUFFIX, RESIDUAL_TARGET_COL),
    'v2 rank / total':     (V2_FEATURES, '',         TOTAL_TARGET_COL),
    'v2 rank / residual':  (V2_FEATURES, '',         RESIDUAL_TARGET_COL),
    'v1 + ear_2d':         (V1_FEATURES + ['ear_2d'], '', RESIDUAL_TARGET_COL),
    'v2 + ear_2d':         (V2_FEATURES + ['ear_2d'], '', RESIDUAL_TARGET_COL),
    'v2 pruned + ear_2d':  (V2_PRUNED + ['ear_2d'], '', RESIDUAL_TARGET_COL),
    'v2 + ear_2d + fresh': (V2_FEATURES + ['ear_2d', 'has_fresh_ear'], '', RESIDUAL_TARGET_COL),
    'v2 + ear_2d sector':  (V2_FEATURES + ['ear_2d'], SECTOR_SUFFIX, RESIDUAL_TARGET_COL),
}

# (label, variant, the variant it is measured against). Each is a paired,
# year-by-year IC gain, so one comparison changes one thing.
COMPARISONS = [
    ('ear_2d on v2',          'v2 + ear_2d',         'v2 rank / residual'),
    ('ear_2d on v1',          'v1 + ear_2d',         'v1 rank / residual'),
    ('v2 over v1, with ear',  'v2 + ear_2d',         'v1 + ear_2d'),
    ('rank, v1 (total)',      'v1 rank / total',     'v1 raw / total'),
    ('rank, v2 (total)',      'v2 rank / total',     'v2 raw / total'),
    ('residual, v1 (rank)',   'v1 rank / residual',  'v1 rank / total'),
    ('residual, v2 (rank)',   'v2 rank / residual',  'v2 rank / total'),
    ('pruning',               'v2 pruned + ear_2d',  'v2 + ear_2d'),
    ('has_fresh_ear',         'v2 + ear_2d + fresh', 'v2 + ear_2d'),
    ('sector-neutral',        'v2 + ear_2d sector',  'v2 + ear_2d'),
]

# 31 calendar days comfortably exceeds the 21 *trading* days a label reaches
# forward. Without it the last month of training is built from test-year
# prices and every variant scores too well.
PURGE = pd.Timedelta(days=31)

TEST_YEARS = list(range(2017, 2027))

# A date needs a real cross-section before a rank correlation across it means
# anything.
MIN_TICKERS_PER_DATE = 30


def original_universe():
    """The hand-kept ticker list under current names, free of later joiners."""
    return sorted({holdings.RENAMES.get(t, t) for t in holdings.TICKER_PATH.read_text().split()})


def sector_map():
    """Ticker -> GICS sector from the holdings snapshots, newest winning.

    Today's sectors applied to the whole history, so a stock keeps one sector
    throughout. Tickers no snapshot has seen share an 'Unknown' group.
    """
    sectors = {}
    for path in sorted(holdings.OUT_DIR.glob("esgu_holdings_*.csv")):
        sectors.update(holdings.read(path).set_index('Ticker')['Sector'])
    return sectors


def build_panel(tickers=None):
    """Engineer every candidate feature once, ranked, keeping raw copies."""
    df = pd.read_csv(
        price_file(),
        usecols=['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume'],
        parse_dates=['Date'],
    )
    if tickers is not None:
        df = df[df['Ticker'].isin(tickers)]
    features = sorted(set(V1_FEATURES + V2_FEATURES + ['ear_2d']))
    panel = engineer_panel(df, feature_cols=features, rank=True)

    # 1 while a release is recent enough for ear_2d to carry news. Ranking
    # fills the stale rows with 0, which the model cannot tell from a release
    # that landed exactly on the median.
    panel['has_fresh_ear'] = panel['ear_2d' + RAW_SUFFIX].notna().astype(float)

    # The same percentile rank, taken within the day's sector.
    sector = panel['Ticker'].map(sector_map()).fillna('Unknown')
    for col in features:
        ranked = panel.groupby(['Date', sector])[col + RAW_SUFFIX].rank(pct=True) - 0.5
        if col == 'ear_2d':
            ranked = ranked.fillna(0)
        # Blank wherever the day-wide rank is blank (thin dates).
        panel[col + SECTOR_SUFFIX] = ranked.where(panel[col].notna())
    return panel


def _models():
    return [
        ('ridge', lambda: Ridge(alpha=1.0)),
        ('gbrt', lambda: HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=200, random_state=0)),
    ]


def evaluate(panel, features, suffix, target, make_model):
    """Walk forward a year at a time. Returns per-year IC and direction rate."""
    cols = [f + suffix for f in features]
    usable = panel.dropna(subset=cols + [target, RESIDUAL_TARGET_COL])

    per_year = {}
    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year}-12-31")

        train = usable[usable.Date < start - PURGE]
        test = usable[(usable.Date >= start) & (usable.Date <= end)]
        if len(train) < 20_000 or len(test) < 2_000:
            continue

        model = make_model().fit(train[cols].values, train[target].values)
        test = test.assign(pred=model.predict(test[cols].values))

        ic = test.groupby('Date').apply(
            lambda d: (d['pred'].corr(d[RESIDUAL_TARGET_COL], method='spearman')
                       if len(d) > MIN_TICKERS_PER_DATE else np.nan),
            include_groups=False,
        ).dropna()

        # Top decile of predictions minus the bottom, in residual forward
        # return. IC weighs every stock equally; this is the tails, which is
        # where a long-only portfolio actually takes its positions.
        pct = test.groupby('Date')['pred'].rank(pct=True)
        big = test.groupby('Date')['pred'].transform('size') > MIN_TICKERS_PER_DATE
        top = test[big & (pct > 0.9)].groupby('Date')[RESIDUAL_TARGET_COL].mean()
        bottom = test[big & (pct <= 0.1)].groupby('Date')[RESIDUAL_TARGET_COL].mean()

        per_year[year] = {
            'ic': float(ic.mean()),
            'decile_spread': float((top - bottom).mean()),
            'direction_accuracy': float(
                (np.sign(test['pred']) == np.sign(test[RESIDUAL_TARGET_COL])).mean()
            ),
            'n_test_rows': int(len(test)),
        }
    return per_year


def paired_gain(with_it, without_it):
    """Year-by-year IC gain from one variant over another, as mean, t and years improved."""
    gains = np.array([with_it[y]['ic'] - without_it[y]['ic'] for y in with_it])
    return {
        'mean_gain': float(gains.mean()),
        't_stat': float(gains.mean() / (gains.std(ddof=1) / np.sqrt(len(gains)))),
        'years_improved': int((gains > 0).sum()),
        'n_years': int(len(gains)),
    }


def summarise(name, model_name, per_year):
    ics = np.array([v['ic'] for v in per_year.values()])
    accs = np.array([v['direction_accuracy'] for v in per_year.values()])
    spreads = np.array([v['decile_spread'] for v in per_year.values()])
    return {
        'variant': name,
        'model': model_name,
        'mean_ic': float(ics.mean()),
        # Across years, not across dates: the question is whether the edge
        # recurs, not whether it existed on many overlapping days.
        'ic_t_stat': float(ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))),
        'ic_sd_across_years': float(ics.std(ddof=1)),
        'positive_years': int((ics > 0).sum()),
        'n_years': int(len(ics)),
        'direction_accuracy': float(accs.mean()),
        # 21-day log return of the top decile over the bottom, averaged by year.
        'decile_spread': float(spreads.mean()),
        'spread_t_stat': float(spreads.mean() / (spreads.std(ddof=1) / np.sqrt(len(spreads)))),
        'spread_positive_years': int((spreads > 0).sum()),
        'worst_year': int(min(per_year, key=lambda y: per_year[y]['ic'])),
        'best_year': int(max(per_year, key=lambda y: per_year[y]['ic'])),
    }


def main():
    rows, detail, gains = [], {}, {}
    price_name = price_file().name
    for universe, tickers in [('collected', None), ('original', original_universe())]:
        print(f"[*] Engineering the {universe} panel (this takes about a minute)...")
        panel = build_panel(tickers)
        print(f"[ok] {len(panel):,} rows, {panel.Ticker.nunique()} tickers")

        for name, (features, suffix, target) in VARIANTS.items():
            for model_name, make_model in _models():
                per_year = evaluate(panel, features, suffix, target, make_model)
                row = {'universe': universe, **summarise(name, model_name, per_year)}
                rows.append(row)
                detail[f"{universe} | {name} | {model_name}"] = per_year
                print(f"  {name:20s} {model_name:5s}  "
                      f"IC {row['mean_ic']:+.4f}  t {row['ic_t_stat']:+5.2f}  "
                      f"sd {row['ic_sd_across_years']:.3f}  "
                      f"years+ {row['positive_years']}/{row['n_years']}  "
                      f"dir {row['direction_accuracy']:.2%}  "
                      f"spread {row['decile_spread']:+.4f} (t {row['spread_t_stat']:+.2f})",
                      flush=True)

        for label, variant, against in COMPARISONS:
            for model_name, _ in _models():
                gain = paired_gain(detail[f"{universe} | {variant} | {model_name}"],
                                   detail[f"{universe} | {against} | {model_name}"])
                gains[f"{universe} | {label} | {model_name}"] = gain
                print(f"  {label:22s} {model_name:5s}  gain {gain['mean_gain']:+.4f}  "
                      f"t {gain['t_stat']:+5.2f}  "
                      f"years+ {gain['years_improved']}/{gain['n_years']}", flush=True)

    df = pd.DataFrame(rows)
    RUNS_DIR.mkdir(exist_ok=True)
    df.to_csv(RUNS_DIR / "feature_ablation.csv", index=False)
    with open(RUNS_DIR / "feature_ablation.json", "w") as f:
        json.dump({'price_file': price_name, 'summary': rows,
                   'paired_gains': gains, 'per_year': detail}, f, indent=2)

    print(f"\n[ok] Written to {RUNS_DIR / 'feature_ablation.csv'} "
          f"and feature_ablation.json")


if __name__ == "__main__":
    main()
