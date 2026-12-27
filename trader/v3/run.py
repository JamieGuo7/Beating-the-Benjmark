"""
Train the v3 models, score them on 2019-2025, and compare them with ridge.

    python -m trader.v3.run ridge LR M-mse   # train and score these models
    python -m trader.v3.run --report         # compare every saved model with ridge

- Results go in runs/v3_{name}/: predictions, scores, and the settings and data used.
- Every trained model is added to docs/models_tried.md, reruns included.
- The naive rules aren't added, as they learn nothing.
- The held-out year is never used here. That is heldout.py's job.
"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trader.v3 import metrics, models, spec
from trader.v3.panel import build
from trader.v3.walkforward import walk_forward

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_TRIED = PROJECT_ROOT / "docs" / "models_tried.md"
PLAN = PROJECT_ROOT / "docs" / "v3-plan.md"
DESCRIPTIONS = {
    'ridge': 'pooled ridge on ranked features, rank target',
    'LR': 'LightGBM lambdarank, date as query, 5 quantile grades',
    'M-mse': 'MLP (32,16) + sector embedding, MSE on rank target',
    'M-list': 'MLP (32,16) + sector embedding, ListNet k=5',
    'L-mse': 'LSTM 32, 21-day window + sector embedding, MSE on rank target',
    'L-list': 'LSTM 32, 21-day window + sector embedding, ListNet k=5',
    'reversal': 'naive: -ret_21d rank',
    'momentum': 'naive: 12-1 momentum rank',
}


def git_state() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        changes = git("status", "--porcelain", "--", "trader", "tests", "docs/v3-plan.md")
        return {'commit': git("rev-parse", "HEAD"), 'dirty': bool(changes),
                'uncommitted': changes.splitlines(), 'diff_stat': git("diff", "--stat", "HEAD")}
    except Exception as error:
        return {'commit': None, 'dirty': None, 'error': str(error)}


def manifest(panel, folds, design_name, design) -> dict:
    earnings = list((PROJECT_ROOT / "data" / "raw" / "earnings").glob("*.csv"))
    return {
        'design': design_name,
        'description': DESCRIPTIONS[design_name],
        'created': datetime.now().isoformat(timespec='seconds'),
        'git': git_state(),
        'plan_sha256': hashlib.sha256(PLAN.read_bytes()).hexdigest() if PLAN.exists() else None,
        'spec': {k: v for k, v in vars(spec).items() if k.isupper()},
        'data': {
            **panel.source,
            'sector_files': sorted(p.name for p in (PROJECT_ROOT / "data" / "raw" / "fundamentals")
                                   .glob("sectors_*.csv")),
            'earnings_refreshed': date.fromtimestamp(max(f.stat().st_mtime for f in earnings)).isoformat()
                                  if earnings else None,
            'n_tickers': len(panel.tickers),
            'survivorship': 'every ticker ever seen in ESGU, today\'s list applied to all history',
        },
        'folds': [f.describe(panel.dates) for f in folds],
        'fit_info': design.info,
    }


def record_model(design_name, suffix=''):
    lines = MODELS_TRIED.read_text().rstrip().splitlines()
    total = int(lines[-1].split('|')[-2]) + 1
    lines.append(f"| {date.today()} | v3 `{design_name}`{suffix} | {DESCRIPTIONS[design_name]} | 1 | {total} |")
    MODELS_TRIED.write_text("\n".join(lines) + "\n")
    return total


def run_design(name, panel, folds, rerun=False):
    out = RUNS_DIR / f"v3_{name}"
    if out.exists() and not rerun:
        raise FileExistsError(f"{out} exists; pass --rerun to replace it (it still counts as a trial)")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    test_idx, scores, val_ic, infos = [], [], {}, {}
    for fold in folds:
        design = models.make(name).fit(panel, fold)
        scores.append(design.predict(panel, fold.test))
        test_idx.append(fold.test)
        val_ic[fold.year] = float(np.nanmean(metrics.ic_by_date(
            design.predict(panel, fold.val), panel.resid[fold.val])))
        infos[fold.year] = design.info
        print(f"  {name} {fold.year}: val IC {val_ic[fold.year]:+.4f}", flush=True)
    idx, scores = np.concatenate(test_idx), np.concatenate(scores)
    design.info = infos

    dates = panel.dates[idx]
    ic = metrics.ic_by_date(scores, panel.resid[idx])
    book = metrics.decile_book(scores, panel.resid[idx])
    summary = metrics.summarise(dates, ic, book)

    long = pd.DataFrame(scores, index=dates, columns=panel.tickers).stack().rename('score')
    long.rename_axis(['date', 'ticker']).reset_index().to_csv(out / "predictions.csv.gz", index=False)
    (out / "metrics.json").write_text(json.dumps({
        'summary': summary, 'val_ic': val_ic,
        'ic_by_date': {str(d.date()): (None if np.isnan(v) else float(v)) for d, v in zip(dates, ic)},
        'seconds': round(time.time() - t0, 1),
    }, indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest(panel, folds, name, design), indent=2, default=str))

    total = record_model(name) if design.fitted else None
    print(f"[ok] {name}: IC {summary['mean_ic']:+.4f} (t {summary['nw_t']:+.2f}), "
          f"{summary['n_dates']} dates" + (f", models tried so far: {total}" if total else ""), flush=True)


def report():
    runs = {p.parent.name[3:]: json.loads(p.read_text())
            for p in sorted(RUNS_DIR.glob("v3_*/metrics.json"))}
    if 'ridge' not in runs:
        raise SystemExit("No ridge run yet: run `python -m trader.v3.run ridge` first.")
    ic = {k: pd.Series(v['ic_by_date'], dtype=float) for k, v in runs.items()}
    vs = {k: metrics.versus(ic[k], ic['ridge']) for k in runs if k != 'ridge'}
    family = {k: vs[k]['p'] for k in vs if k in spec.FITTED}
    adjusted = metrics.holm(family)

    rows = []
    for k, v in runs.items():
        s = v['summary']
        rows.append({'id': k, 'mean_ic': s['mean_ic'], 'nw_t': s['nw_t'],
                     'pct_pos': s['pct_positive'], 'net_spread': s['net_spread'],
                     'turnover': s['turnover'], 'gain_vs_ridge': vs.get(k, {}).get('gain'),
                     'holm_p': adjusted.get(k), 'beats_ridge': adjusted.get(k, 1) < spec.ALPHA})
    table = pd.DataFrame(rows).set_index('id')
    years = pd.DataFrame({k: v['summary']['ic_by_year'] for k, v in runs.items()}).T

    sd, n = runs['ridge']['summary']['ic_sd'], runs['ridge']['summary']['n_dates']
    pd.set_option('display.width', 200)
    print(table.round(4).to_string())
    print("\nIC by year\n" + years.round(4).to_string())
    print(f"\nRidge per-date IC SD {sd:.3f} over {n} dates: SE of a mean {sd / np.sqrt(n):.4f}; "
          f"gaps under ~{2.5 * sd / np.sqrt(n):.3f} are not detectable.")
    print("Universe: every ticker ever seen in ESGU, so survivorship bias applies.")
    table.to_csv(RUNS_DIR / "v3_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('designs', nargs='*', choices=spec.FITTED + spec.NAIVE)
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--rerun', action='store_true')
    args = parser.parse_args()

    if args.designs:
        print("[*] Building the panel (lockbox shut)...", flush=True)
        panel = build(heldout=False)
        folds = walk_forward(panel.dates, panel.first_valid)
        for f in folds:
            print("   ", f.describe(panel.dates))
        for name in args.designs:
            run_design(name, panel, folds, rerun=args.rerun)
    if args.report or not args.designs:
        report()


if __name__ == "__main__":
    main()
