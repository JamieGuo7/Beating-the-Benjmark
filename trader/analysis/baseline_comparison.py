"""
Was the held-out year hard, or was the model bad?

    python -m trader.analysis.baseline_comparison [--run NAME]

The LSTMs did badly on the held-out year. To find out why, we give two simpler
models the same test and see if they do any better.

How it works:
- Train ridge and gbrt (decision trees) on the same features as the LSTMs.
- Stop training a month before the cutoff:
    - Each target is the return over the next 21 trading days.
    - Any later and those targets would run into the held-out year.
- Score everyone on the same dates and the same stocks.

How to read this:
- If they all do badly, it was probably a hard year.
- If only the LSTMs do badly, it was probably the model.
- There are only about 11 dates, so treat this as a hint.

How it is scored:
- IC: how well the predicted order of the stocks matches the real order.
- Decile spread: how much the top 10% of picks beat the bottom 10%.

Writes runs/{run}/baseline_comparison.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trader.analysis import feature_ablation as fa
from trader.data.features import TOTAL_TARGET_COL, RESIDUAL_TARGET_COL


def ic_by_date(df, pred_col):
    return df.groupby("Date").apply(
        lambda d: d[pred_col].corr(d[RESIDUAL_TARGET_COL], method="spearman")
        if len(d) > fa.MIN_TICKERS_PER_DATE else np.nan,
        include_groups=False).dropna()


def spread(df, pred_col):
    pct = df.groupby("Date")[pred_col].rank(pct=True)
    top = df[pct > 0.9].groupby("Date")[RESIDUAL_TARGET_COL].mean()
    bot = df[pct <= 0.1].groupby("Date")[RESIDUAL_TARGET_COL].mean()
    return float((top - bot).mean())


def main(run):
    RUN = fa.RUNS_DIR / run
    manifest = json.loads((RUN / "manifest.json").read_text())
    cutoff = pd.Timestamp(manifest["data_cutoff"])
    bt = next(p for p in sorted((RUN / "backtests").iterdir()) if (p / "forecasts_history.csv").exists())
    lstm = pd.read_csv(bt / "forecasts_history.csv", index_col=0, parse_dates=True)

    features = manifest["feature_cols"]
    panel = fa.build_panel(None)
    usable = panel.dropna(subset=features + [TOTAL_TARGET_COL, RESIDUAL_TARGET_COL])
    train = usable[usable.Date <= cutoff - fa.PURGE]
    test = usable[usable.Date > cutoff]
    print(f"train {len(train):,} rows to {train.Date.max().date()}, "
          f"test {len(test):,} rows {test.Date.min().date()} to {test.Date.max().date()}")

    # LSTM forecasts in long form, joined to realised residual returns.
    long = lstm.stack().rename("lstm").reset_index()
    long.columns = ["Date", "Ticker", "lstm"]
    reb = long.merge(panel[["Date", "Ticker", RESIDUAL_TARGET_COL]], on=["Date", "Ticker"]).dropna()
    lstm_ic = ic_by_date(reb, "lstm")
    out = {"lstm": {"rebalance_ic_mean": float(lstm_ic.mean()), "n_dates": int(len(lstm_ic)),
                    "positive_dates": int((lstm_ic > 0).sum()),
                    "decile_spread": spread(reb, "lstm"),
                    "per_date": {str(d.date()): round(float(v), 4) for d, v in lstm_ic.items()}}}
    print(f"LSTM       rebalance IC {lstm_ic.mean():+.4f} ({(lstm_ic > 0).sum()}/{len(lstm_ic)} dates +)  "
          f"spread {out['lstm']['decile_spread']:+.4f}")

    for target_name, target in [("total", TOTAL_TARGET_COL), ("residual", RESIDUAL_TARGET_COL)]:
        for model_name, make in fa._models():
            model = make().fit(train[features].values, train[target].values)
            scored = test.assign(pred=model.predict(test[features].values))
            daily = ic_by_date(scored, "pred")
            same = scored.merge(reb[["Date", "Ticker"]], on=["Date", "Ticker"])
            same_ic = ic_by_date(same, "pred")
            key = f"{model_name} / {target_name}"
            out[key] = {"daily_ic_mean": float(daily.mean()), "n_days": int(len(daily)),
                        "daily_ic_positive_frac": float((daily > 0).mean()),
                        "daily_decile_spread": spread(scored, "pred"),
                        "rebalance_ic_mean": float(same_ic.mean()),
                        "rebalance_positive_dates": int((same_ic > 0).sum()),
                        "rebalance_decile_spread": spread(same, "pred"),
                        "per_date": {str(d.date()): round(float(v), 4) for d, v in same_ic.items()}}
            print(f"{key:16s} daily IC {daily.mean():+.4f} over {len(daily)} days ({(daily > 0).mean():.0%} +)  "
                  f"spread {out[key]['daily_decile_spread']:+.4f} | "
                  f"LSTM's dates/tickers: IC {same_ic.mean():+.4f} "
                  f"({(same_ic > 0).sum()}/{len(same_ic)} +) spread {out[key]['rebalance_decile_spread']:+.4f}")

    out["period"] = bt.name
    (RUN / "baseline_comparison.json").write_text(json.dumps(out, indent=2))
    print(f"[ok] Written to {RUN / 'baseline_comparison.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="esgu_november_refresh_v2_lstm")
    main(parser.parse_args().run)
