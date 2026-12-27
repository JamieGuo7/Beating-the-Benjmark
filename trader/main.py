import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from trader import config
from trader.training.trainer import TickerModelTrainer, calendar_split
from trader.training.batch import BatchTrainer
from trader.data.collector import price_file
from trader.data.features import engineer_panel

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def git_state():
    """ (HEAD commit, whether the working tree has uncommitted changes). Read-only. """
    def git(*args):
        return subprocess.check_output(["git", *args], text=True,
                                       stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT).strip()
    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", "trader"))
    except Exception:
        return None, None


def earnings_refreshed():
    """Date the newest file under data/raw/earnings/ was written, or None."""
    files = list((PROJECT_ROOT / "data" / "raw" / "earnings").glob("*.csv"))
    if not files:
        return None
    return date.fromtimestamp(max(f.stat().st_mtime for f in files)).isoformat()


def write_manifest(run_dir, trainer, price_path, data_start, data_cutoff, n_tickers, n_rows):
    """
    Record what produced this run, so its models can be loaded and checked later.

    The ordered feature list matters most. A saved preprocessor only knows how
    many columns, not which ones, so inference must use this list rather
    than what is stored in config.FEATURE_COLS.
    """
    commit, dirty = git_state()
    manifest = {
        "run": run_dir.name,
        "forecast_name": config.FORECAST_NAME,
        "version_name": config.VERSION_NAME,
        "model_name": config.MODEL_NAME,
        "reconstructed": False,

        # Model inputs, in order
        "feature_cols": list(trainer.feature_cols),
        "target_col": trainer.target_col,
        "target_mode": config.TARGET_MODE,
        "cross_sectional_rank": config.CROSS_SECTIONAL_RANK,
        "min_cross_section": config.MIN_CROSS_SECTION,
        "window": trainer.window,
        "forecast_horizon_days": trainer.horizon,
        "split_dates": {
            "val_start": str(trainer.split_dates[0].date()),
            "test_start": str(trainer.split_dates[1].date()),
        },
        "epochs": trainer.epochs,
        "batch_size": trainer.batch_size,
        "learning_rate": trainer.learning_rate,

        # What data the run saw. Backtests must start after data_cutoff (see backtesting/backtest_window.py).
        "data_start": str(data_start),
        "data_cutoff": str(data_cutoff),
        "source_file": price_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_bytes": price_path.stat().st_size,
        # Earnings files are overwritten in place, so the newest file's date is
        # the only record of which announcements ear_2d could have seen.
        "earnings_refreshed": earnings_refreshed(),
        "n_tickers": n_tickers,
        "n_rows": int(n_rows),
        "commit": commit,
        "uncommitted_changes": dirty,
        "trained_at": date.today().isoformat(),
    }

    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(f"[ok] Manifest written to {path}")
    return manifest


def main(max_tickers=None, data_cutoff=config.DATA_CUTOFF):
    """
    Train one run into runs/{config.run_name()}. 
    Refuses to overwrite an existing run - bump VERSION_NAME instead. 
    
    `data_cutoff` None = all data.
    """
    run_dir = PROJECT_ROOT / "runs" / config.run_name()
    if run_dir.exists():
        raise FileExistsError(
            f"{run_dir.name} already exists. Bump VERSION_NAME in trader/config.py "
            f"(currently '{config.VERSION_NAME}'), or delete it if it was an interrupted attempt."
        )

    price_path = price_file()
    df = pd.read_csv(price_path, parse_dates=["Date"])
    if data_cutoff is not None:
        df = df[df["Date"] <= pd.Timestamp(data_cutoff)]
    if df.empty:
        raise ValueError(f"No price data at or before {data_cutoff}.")

    # The realised range, not the requested one.
    data_start, data_cutoff = df["Date"].min().date(), df["Date"].max().date()
    tickers = sorted(df["Ticker"].unique())[:max_tickers]

    print(f"[i] Run:  {run_dir.name}")
    print(f"[i] Data: {data_start} to {data_cutoff} ({len(df):,} rows), "
          f"training {len(tickers)} tickers")

    # Engineer and split on the full universe, even for a --max-tickers smoke test. 
    # Beta, ranks and split dates are all defined against every ticker.
    df = engineer_panel(df)
    split_dates = calendar_split(df, config.FEATURE_COLS, config.TARGET_COL,
                                 config.TRAIN_RATIO, config.VAL_RATIO)
    print(f"[i] Split: val from {split_dates[0].date()}, test from {split_dates[1].date()}")

    ticker_trainer = TickerModelTrainer(
        feature_cols=config.FEATURE_COLS,
        target_col=config.TARGET_COL,
        split_dates=split_dates,
        models_dir=str(run_dir / "models"),
        plots_dir=str(run_dir / "plots"),
        window=config.WINDOW,
        horizon=config.FORECAST_HORIZON_DAYS,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
    )

    print(f"\n[!] About to train {len(tickers)} models (~{len(tickers) * 0.5:.0f} min)")
    if input("Proceed? (yes/no): ").strip().lower() not in ("yes", "y"):
        print("Cancelled.")
        return

    run_dir.mkdir(parents=True)
    
    # Written before training so interrupted runs are still recorded.
    write_manifest(run_dir, ticker_trainer, price_path,
                   data_start, data_cutoff, len(tickers), len(df))

    batch_trainer = BatchTrainer(ticker_trainer=ticker_trainer, results_dir=str(run_dir))
    if batch_trainer.train_all(df, tickers) is None:
        return

    batch_trainer.save_results("results.csv")
    batch_trainer.save_forecasts("forecasts.csv")
    batch_trainer.print_summary()


if __name__ == "__main__":
    main()
