# Models tried

| date | design | what | models | total so far |
|---|---|---|---|---|
| before 2026-09 | v0 Model Set | one LSTM per ticker, `unknown_v0_lstm` (2025 backtest) | 274 | 274 |
| before 2026-09 | v1 Model Set | 2022-05 to 2023-02 period | 272 | 546 |
| before 2026-09 | v1 Model Set | 2023-02 to 2024-01 period | 273 | 819 |
| before 2026-09 | v1 Model Set | 2024 period | 274 | 1093 |
| 2026-09-03 | v1 Model Set | `esgu_september_refresh_v1_lstm` | 271 | 1364 |
| 2026-11-15 | feature ablation | 13 feature-set arms (ridge + GBRT, two universes) | 13 | 1377 |
| 2026-11-15 | v2 Model Set | one LSTM per ticker, `esgu_november_refresh_v2_lstm` | 334 | 1711 |
| 2026-11-15 | v2 top-decile backtest | same models, top-decile weights instead of BL | 1 | 1712 |
| 2026-11-16 | held-out baseline | pooled ridge on the held-out year | 1 | 1713 |
| 2026-11-16 | held-out baseline | pooled GBRT on the held-out year | 1 | 1714 |
| 2026-12-11 | v3 `ridge` | pooled ridge on ranked features, rank target | 1 | 1715 |
| 2026-12-11 | v3 `LR` | LightGBM lambdarank, date as query, 5 quantile grades | 1 | 1716 |
| 2026-12-11 | v3 `M-mse` | MLP (32,16) + sector embedding, MSE on rank target | 1 | 1717 |
| 2026-12-11 | v3 `M-list` | MLP (32,16) + sector embedding, ListNet k=5 | 1 | 1718 |
| 2026-12-11 | v3 `L-mse` | LSTM 32, 21-day window + sector embedding, MSE on rank target | 1 | 1719 |
| 2026-12-12 | v3 `L-list` | LSTM 32, 21-day window + sector embedding, ListNet k=5 | 1 | 1720 |
| 2026-12-12 | v3 `ridge` held-out refit | pooled ridge on ranked features, rank target | 1 | 1721 |
