"""
Rebuild the honest performance record from saved backtest weights.

Unlike the exploratory scripts elsewhere in this repo, this module does nothing
on import so we need to run it explicitly:

    python -m trader.analysis.rebuild_backtest

This script:
- reads every `weights_history.csv` under `runs/`
- reconstructs a real daily-marked equity curve for each
- reports realised performance 
- and the significance tests

Outputs, written next to each source file:
    equity_curve.csv        daily portfolio and benchmark value
    period_ledger.csv       per-rebalance gross/net return, cost, turnover
    honest_performance.json all metrics and significance results
    honest_performance.png  equity curve and drawdown chart
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from trader.config import FORECAST_HORIZON_DAYS
from trader.data.collector import price_file
from trader.analysis.feature_ablation import VARIANTS as ABLATION_VARIANTS
from trader.evaluation.performance import (
    build_price_panel,
    build_equity_curve,
    benchmark_equity,
    excess_returns,
    performance_metrics,
    compare_to_benchmark,
    drawdown_series,
    format_report,
)
from trader.evaluation.significance import (
    newey_west_sharpe_tstat,
    deflated_sharpe_ratio,
    overlap_adjusted_proportion_ci,
    cross_sectional_skill_test,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RUNS_DIR = PROJECT_ROOT / "runs"


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def load_prices() -> pd.DataFrame:
    print("[*] Loading price panel...")
    data = pd.read_csv(price_file())
    panel = build_price_panel(data)
    print(f"    {panel.shape[0]} dates x {panel.shape[1]} tickers "
          f"({panel.index.min().date()} to {panel.index.max().date()})")
    return panel


def load_benchmark() -> pd.DataFrame | None:
    path = DATA_DIR / "index" / "esgu_benchmark.csv"
    if not path.exists():
        print("[!] No benchmark file found - skipping comparison.")
        return None
    return pd.read_csv(path)


def load_risk_free() -> pd.Series:
    """13-week T-bill yield (IRX) by date, as a yearly rate (0.04 = 4%)."""
    regime = pd.read_csv(DATA_DIR / "regime" / "yahoo_regime.csv", index_col="Date", parse_dates=True)
    return regime["IRX"].dropna() / 100.0


def plot(equity: pd.Series, bench: pd.Series | None, out_path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )

    ax1.plot(equity.index, equity.values, linewidth=2,
             color="#1f77b4", label="Strategy (net of costs)")
    if bench is not None and not bench.empty:
        ax1.plot(bench.index, bench.values, linewidth=2, linestyle="--",
                 color="#ff7f0e", label="ESGU benchmark")
    ax1.axhline(1.0, color="grey", linewidth=0.8, linestyle=":")
    ax1.set_ylabel("Cumulative value (1.0 base)")
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    dd = drawdown_series(equity)
    ax2.fill_between(dd.index, dd.values * 100, 0, color="red", alpha=0.35)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.grid(alpha=0.3)
    plt.xticks(rotation=30)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def count_trials(weights: pd.DataFrame) -> int:
    return weights.shape[1] + len(ABLATION_VARIANTS)


def analyse_backtest(weights_path: Path, prices: pd.DataFrame,
                     benchmark: pd.DataFrame | None) -> dict:
    # Name each result after its run and dates, so we know which is which.
    if len(weights_path.parents) > 2 and weights_path.parents[1].name == "backtests":
        label = f"{weights_path.parents[2].name} / {weights_path.parent.name}"
    else:
        label = weights_path.parent.name
    print(f"\n{'#' * 62}\n# {label}\n{'#' * 62}")

    weights = pd.read_csv(weights_path, index_col=0)
    n_trials = count_trials(weights)
    equity, ledger = build_equity_curve(weights, prices)

    if equity.empty:
        print("[!] Could not build an equity curve - skipping.")
        return {}

    risk_free = load_risk_free()
    metrics = performance_metrics(equity, risk_free)

    bench = None
    comparison = None
    if benchmark is not None:
        bench = benchmark_equity(benchmark, equity.index.min(), equity.index.max())
        if not bench.empty:
            comparison = compare_to_benchmark(equity, bench, risk_free)

    print(format_report(metrics, comparison, title=f"REALISED PERFORMANCE - {label}"))

    daily = excess_returns(equity, risk_free)
    hac = newey_west_sharpe_tstat(daily)
    dsr = deflated_sharpe_ratio(daily, n_trials=n_trials)

    print(f"\n  --- Is the Sharpe real? ---")
    print(f"  HAC t-statistic            {hac.get('t_stat_hac', float('nan')):>12.3f}")
    print(f"  p-value                    {hac.get('p_value', float('nan')):>12.4f}")
    print(f"  significant at 5%          {str(hac.get('significant_5pct')):>12}")
    print(f"  autocorr inflation factor  {hac.get('autocorr_inflation', float('nan')):>12.3f}")
    print(f"\n  Trials assumed             {n_trials:>12}")
    print(f"  E[max Sharpe] under null   {dsr.get('expected_max_sharpe_annualised', float('nan')):>12.3f}  (annualised)")
    print(f"  Deflated Sharpe Ratio      {dsr.get('deflated_sharpe_ratio', float('nan')):>12.4f}")
    print(f"  passes 95% threshold       {str(dsr.get('passes_95pct')):>12}")

    # Cost drag - what the strategy would have earned with no fees.
    gross = float((1 + ledger["gross_return"]).prod() - 1)
    net = float(equity.iloc[-1] / equity.iloc[0] - 1)
    print(f"\n  --- Cost drag ---")
    print(f"  gross total return         {gross:>12.2%}")
    print(f"  net total return           {net:>12.2%}")
    print(f"  drag from costs            {gross - net:>12.2%}")
    print(f"  mean turnover per period   {ledger['turnover'].mean():>12.2%}")

    out_dir = weights_path.parent
    curve = pd.DataFrame({"portfolio": equity})
    if bench is not None and not bench.empty:
        curve["benchmark"] = bench.reindex(equity.index).ffill()
    curve.to_csv(out_dir / "equity_curve.csv")
    ledger.to_csv(out_dir / "period_ledger.csv", index=False)

    plot(equity, curve.get("benchmark"), out_dir / "honest_performance.png",
         f"Realised performance - {label}")

    payload = {
        "label": label,
        "metrics": metrics,
        "benchmark_comparison": comparison,
        "sharpe_significance": hac,
        "deflated_sharpe": dsr,
        "cost_drag": {"gross_total_return": gross, "net_total_return": net,
                      "drag": gross - net,
                      "mean_turnover": float(ledger["turnover"].mean())},
    }
    with open(out_dir / "honest_performance.json", "w") as f:
        json.dump(_to_jsonable(payload), f, indent=2)

    print(f"\n[ok] Written to {out_dir}")
    return payload


def typical_test_size(accuracy_pct: pd.Series) -> int:
    """How many days was each model tested on?
    
    We need to work this out since we haven't saved it.

    For example, 52.5735% is 143 right out of 272, so there were 272 days.
    """
    sizes = [Fraction(a / 100).limit_denominator(1000).denominator for a in accuracy_pct.dropna()]
    return int(pd.Series(sizes).mode().iloc[0])


def analyse_forecast_skill() -> dict:
    """Were the old LSTMs any good at guessing if a stock would go up or down?"""
    path = RUNS_DIR / "unknown_v0_lstm" / "results.csv"
    if not path.exists():
        return {}

    res = pd.read_csv(path)
    print(f"\n{'#' * 62}\n# FORECAST SKILL ({len(res)} per-ticker models)\n{'#' * 62}")

    skill = cross_sectional_skill_test(res["test_dir_acc"])
    print(f"\n  mean direction accuracy    {skill['mean_accuracy']:>12.2f}%")
    print(f"  median                     {skill['median_accuracy']:>12.2f}%")
    print(f"  fraction above 50%         {skill['fraction_above_null']:>12.1%}")
    print(f"  t-stat vs 50%              {skill['t_stat_vs_null']:>12.3f}")
    print(f"  p-value                    {skill['p_value']:>12.4f}")

    if "test_r2" in res:
        print(f"\n  median test R2             {res['test_r2'].median():>12.3f}")
        print(f"  fraction with R2 > 0       {(res['test_r2'] > 0).mean():>12.1%}")

    n_test = typical_test_size(res["test_dir_acc"])
    acc = float(res["test_dir_acc"].median()) / 100.0
    ci = overlap_adjusted_proportion_ci(acc, n_test, FORECAST_HORIZON_DAYS)

    print(f"\n  --- Median accuracy, corrected for {FORECAST_HORIZON_DAYS}-day overlap ---")
    print(f"  accuracy                   {ci['accuracy']:>12.2%}")
    print(f"  observations               {ci['n_obs']:>12}")
    print(f"  effective observations     {ci['n_effective']:>12.1f}")
    print(f"  naive 95% CI               [{ci['ci_naive'][0]:.3f}, {ci['ci_naive'][1]:.3f}]  z = {ci['z_naive']:.2f}")
    print(f"  adjusted 95% CI            [{ci['ci_overlap_adjusted'][0]:.3f}, {ci['ci_overlap_adjusted'][1]:.3f}]  z = {ci['z_overlap_adjusted']:.2f}")
    print(f"  significant at 5%          {str(ci['significant_5pct']):>12}")

    payload = {"cross_sectional_skill": skill, "overlap_adjusted_median": ci}
    with open(RUNS_DIR / "forecast_skill.json", "w") as f:
        json.dump(_to_jsonable(payload), f, indent=2)
    return payload


def main() -> None:
    prices = load_prices()
    benchmark = load_benchmark()

    weight_files = sorted(RUNS_DIR.rglob("weights_history.csv"))
    if not weight_files:
        print("[!] No weights_history.csv found under runs/.")
        return
    print(f"[*] Found {len(weight_files)} backtest(s).")

    summary = [analyse_backtest(p, prices, benchmark) for p in weight_files]

    skill = analyse_forecast_skill()

    print(f"\n{'=' * 62}\nSUMMARY\n{'=' * 62}")
    rows = []
    for s in summary:
        if not s:
            continue
        m, c = s["metrics"], s.get("benchmark_comparison") or {}
        rows.append({
            "backtest": s["label"],
            "total_return": m["total_return"],
            "cagr": m["cagr"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "hac_t_stat": s["sharpe_significance"].get("t_stat_hac"),
            "dsr": s["deflated_sharpe"].get("deflated_sharpe_ratio"),
            "n_trials": s["deflated_sharpe"].get("n_trials"),
            "benchmark_return": c.get("benchmark_total_return"),
            "excess": c.get("excess_total_return"),
        })

    if rows:
        df = pd.DataFrame(rows)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", None)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        df.to_csv(RUNS_DIR / "honest_summary.csv", index=False)
        print(f"\n[ok] Summary written to {RUNS_DIR / 'honest_summary.csv'}")

    if skill:
        print("\nForecast skill: see runs/forecast_skill.json")


if __name__ == "__main__":
    main()
