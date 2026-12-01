# Supplementary Ablation Study: RUL Cap & LSTM Depth

## Experimental Setup
- **Compute Device:** `cpu`
- **Fixed Hyperparameters:** `hidden_size=64`, `dropout=0.2`, `lr=0.001`, `batch_size=64`, `Adam`, `MSELoss`, `patience=8`, `max_epochs=60`, `L=30`
- **Seeds:** `[42, 43, 44]` (first run time: `127.19s`)
- **Scoring References:** All models are scored uniformly against both (1) Raw True RUL (`RUL_FD001.txt`) and (2) Capped True RUL (`min(RUL, 125)`). Early stopping monitors Validation MAE only.

## Experiment A: RUL Capping Ablation (num_layers = 2)

| Level | Target Scale | Val MAE (Native) | Test MAE (Cap 125) | Test RMSE (Cap 125) | Test NASA (Cap 125) | Test MAE (Raw) | Test RMSE (Raw) | Test NASA (Raw) | Best Epoch | Epochs Trained | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cap=100 | 100 | 5.67 ± 0.07 | 11.55 ± 0.05 | 15.31 ± 0.08 | 266.4 ± 4.6 | 12.62 ± 0.05 | 17.56 ± 0.09 | 394.7 ± 8.5 | 18.0 ± 1.6 | 26.0 ± 1.6 | 109.0 ± 6.8 |
| **cap=125 (Champion)** | 125 | 8.98 ± 0.16 | 9.75 ± 0.12 | 13.01 ± 0.11 | 282.8 ± 14.6 | 10.82 ± 0.12 | 14.44 ± 0.10 | 324.3 ± 9.0 | 22.0 ± 4.3 | 30.0 ± 4.3 | 127.9 ± 18.4 |
| cap=150 | 150 | 12.09 ± 0.14 | 11.59 ± 0.22 | 16.13 ± 0.20 | 599.5 ± 39.7 | 12.11 ± 0.23 | 16.76 ± 0.11 | 619.3 ± 32.4 | 16.7 ± 5.6 | 24.7 ± 5.6 | 109.3 ± 24.9 |
| None (raw) | 361 | 15.48 ± 0.86 | 15.36 ± 1.77 | 23.07 ± 2.85 | 1529.7 ± 349.2 | 15.33 ± 1.54 | 22.77 ± 2.48 | 1477.3 ± 320.6 | 15.7 ± 6.8 | 23.7 ± 6.8 | 104.6 ± 30.0 |

## Experiment B: LSTM Depth Ablation (cap = 125)

| Level | Target Scale | Val MAE (Native) | Test MAE (Cap 125) | Test RMSE (Cap 125) | Test NASA (Cap 125) | Test MAE (Raw) | Test RMSE (Raw) | Test NASA (Raw) | Best Epoch | Epochs Trained | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| layers=1 | 125 | 9.49 ± 0.03 | 9.90 ± 0.45 | 13.32 ± 0.39 | 278.3 ± 18.6 | 10.96 ± 0.46 | 14.82 ± 0.39 | 326.6 ± 22.7 | 20.0 ± 4.9 | 28.0 ± 4.9 | 58.7 ± 10.4 |
| **layers=2 (Champion)** | 125 | 8.98 ± 0.16 | 9.75 ± 0.12 | 13.01 ± 0.11 | 282.8 ± 14.6 | 10.82 ± 0.12 | 14.44 ± 0.10 | 324.3 ± 9.0 | 22.0 ± 4.3 | 30.0 ± 4.3 | 127.9 ± 18.4 |
| layers=3 | 125 | 8.94 ± 0.07 | 9.82 ± 0.15 | 13.48 ± 0.38 | 347.6 ± 77.2 | 10.89 ± 0.15 | 14.71 ± 0.13 | 384.1 ± 65.5 | 23.0 ± 5.7 | 31.0 ± 5.7 | 212.8 ± 38.8 |
