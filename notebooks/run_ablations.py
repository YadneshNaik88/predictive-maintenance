"""
run_ablations.py

Supplementary ablation studies for Phase 3 LSTM RUL prediction on NASA C-MAPSS FD001:
- Experiment A (RUL Cap): max_rul in {100, 125, 150, none (raw)} at num_layers=2.
- Experiment B (LSTM Depth): num_layers in {1, 2, 3} at cap=125.

Design invariants:
- Reuses exact preprocessing, MinMaxScaler fitted on train only, engine-level 80/20 split
  (seed=42), and held-out test set from notebooks/run_training.py.
- Uses champion hyperparameters for all non-ablated factors:
  hidden_size=64, dropout=0.2, lr=0.001, batch_size=64, Adam, MSELoss, patience=8,
  max_epochs=60, sequence_length=30.
- Never writes to outputs/best_lstm_model.pt, outputs/scaler.pkl,
  outputs/tuning_results.csv, or outputs/results_final.json.
- Saves run checkpoints strictly under scratch/ablation_runs/.
- Scores every model on identical held-out references:
  (1) Raw true RUL from RUL_FD001.txt
  (2) RUL capped at 125
  Test results are computed once post-training and never used for model selection.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_cmapss
from src.model import LSTMRegressor
from src.preprocessing import (
    RETAINED_SENSOR_COLUMNS,
    compute_rul,
    drop_uninformative_columns,
    generate_sequences,
    get_engine_train_val_split,
    get_test_sequences,
    scale_features,
)
from src.train import (
    compute_mae,
    compute_nasa_score,
    compute_rmse,
    evaluate_model,
    scale_target,
    train_model,
)

# Visual styling
plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

PROTECTED_FILES = [
    PROJECT_ROOT / "outputs" / "results_final.json",
    PROJECT_ROOT / "outputs" / "best_lstm_model.pt",
    PROJECT_ROOT / "outputs" / "scaler.pkl",
    PROJECT_ROOT / "outputs" / "tuning_results.csv",
]

CHAMPION_CONFIG = {
    "input_size": 14,
    "hidden_size": 64,
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "batch_size": 64,
    "sequence_length": 30,
    "patience": 8,
    "max_epochs": 60,
    "val_ratio": 0.2,
    "split_seed": 42,
}


def compute_md5(path: Path) -> str:
    """Compute hex MD5 checksum of a file."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def print_protected_hashes(label: str) -> Dict[str, str]:
    """Print and return MD5 hashes for results_final.json and best_lstm_model.pt."""
    hashes: Dict[str, str] = {}
    print(f"\n[{label} Integrity Checksums]")
    for p in [
        PROJECT_ROOT / "outputs" / "results_final.json",
        PROJECT_ROOT / "outputs" / "best_lstm_model.pt",
    ]:
        h = compute_md5(p) if p.exists() else "MISSING"
        hashes[p.name] = h
        print(f"  MD5({p.relative_to(PROJECT_ROOT)}) = {h}")
    return hashes


def prepare_datasets(
    cap: Union[int, str],
    runs_dir: Path,
    sequence_length: int = 30,
    val_ratio: float = 0.2,
    split_seed: int = 42,
) -> Dict[str, Any]:
    """
    Load FD001, compute RUL under the specified cap, fit MinMaxScaler on train only
    (persisted strictly under runs_dir), and create engine-level train/val/test arrays.
    """
    train_df, test_df, rul_df = load_cmapss(
        "FD001", data_dir=PROJECT_ROOT / "data" / "raw"
    )
    train_clean = drop_uninformative_columns(train_df)
    test_clean = drop_uninformative_columns(test_df)

    # Determine effective cap and target_scale
    if str(cap).lower() == "none":
        tmp_rul = compute_rul(train_clean, max_rul=10**9, is_train=True)
        effective_cap = int(tmp_rul["RUL"].max())
        cap_label = "none"
    else:
        effective_cap = int(cap)
        cap_label = str(effective_cap)

    target_scale = float(effective_cap)
    train_rul = compute_rul(train_clean, max_rul=effective_cap, is_train=True)

    # IMPORTANT: save scaler strictly inside runs_dir (never outputs/scaler.pkl)
    scaler_path = runs_dir / "scaler.pkl"
    train_scaled, test_scaled, _ = scale_features(
        train_rul, test_clean, scaler_path=scaler_path
    )

    X_train, y_train, X_val, y_val, train_units, val_units = (
        get_engine_train_val_split(
            train_scaled,
            val_ratio=val_ratio,
            sequence_length=sequence_length,
            feature_cols=RETAINED_SENSOR_COLUMNS,
            label_col="RUL_capped",
            seed=split_seed,
        )
    )

    # Also compute uniform reference validation targets (raw and cap=125) for transparency
    val_df_split = train_scaled[train_scaled["unit_number"].isin(val_units)]
    _, y_val_raw = generate_sequences(
        val_df_split,
        sequence_length=sequence_length,
        feature_cols=RETAINED_SENSOR_COLUMNS,
        label_col="RUL",
    )
    y_val_cap125 = np.minimum(y_val_raw, 125.0).astype(np.float32)

    X_test, test_unit_order = get_test_sequences(
        test_scaled, sequence_length=sequence_length
    )
    y_test_raw = rul_df["RUL"].values.astype(np.float32)
    y_test_cap125 = np.minimum(y_test_raw, 125.0).astype(np.float32)

    return {
        "cap_label": cap_label,
        "effective_cap": effective_cap,
        "target_scale": target_scale,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "y_val_raw": y_val_raw,
        "y_val_cap125": y_val_cap125,
        "X_test": X_test,
        "y_test_raw": y_test_raw,
        "y_test_cap125": y_test_cap125,
        "train_units": train_units,
        "val_units": val_units,
        "test_unit_order": test_unit_order,
    }


def run_single_configuration(
    data: Dict[str, Any],
    num_layers: int,
    seed: int,
    epochs: int,
    patience: int,
    runs_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Train and evaluate a single (cap, num_layers, seed) model."""
    target_scale = float(data["target_scale"])
    cap_label = data["cap_label"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    y_train_norm = scale_target(data["y_train"], target_scale)
    y_val_norm = scale_target(data["y_val"], target_scale)

    train_dataset = TensorDataset(
        torch.tensor(data["X_train"], dtype=torch.float32),
        torch.tensor(y_train_norm, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(data["X_val"], dtype=torch.float32),
        torch.tensor(y_val_norm, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(data["X_test"], dtype=torch.float32),
        torch.tensor(data["y_test_raw"], dtype=torch.float32),
    )

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=CHAMPION_CONFIG["batch_size"],
        shuffle=True,
        generator=dl_gen,
    )
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    model = LSTMRegressor(
        input_size=CHAMPION_CONFIG["input_size"],
        hidden_size=CHAMPION_CONFIG["hidden_size"],
        num_layers=num_layers,
        dropout_rate=CHAMPION_CONFIG["dropout_rate"],
    )

    t0 = time.perf_counter()
    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=CHAMPION_CONFIG["learning_rate"],
        patience=patience,
        target_scale=target_scale,
        device=device,
        verbose=False,
    )
    runtime_sec = time.perf_counter() - t0

    # Validation predictions for native and uniform reference metrics
    val_preds, _, val_metrics = evaluate_model(
        trained_model, val_loader, target_scale=target_scale, device=device
    )
    val_mae_native = float(val_metrics["MAE"])
    val_mae_cap125 = compute_mae(data["y_val_cap125"], val_preds)
    val_mae_raw = compute_mae(data["y_val_raw"], val_preds)

    # Test evaluation once post-training (never used for selection)
    test_preds, _, _ = evaluate_model(
        trained_model, test_loader, target_scale=target_scale, device=device
    )

    y_test_raw = data["y_test_raw"]
    y_test_cap125 = data["y_test_cap125"]

    metrics = {
        "rul_cap": cap_label,
        "effective_cap": int(data["effective_cap"]),
        "target_scale": target_scale,
        "num_layers": int(num_layers),
        "seed": int(seed),
        "best_epoch": int(history["best_epoch"]),
        "epochs_trained": int(history["epochs_trained"]),
        "runtime_sec": float(round(runtime_sec, 3)),
        "val_mae": float(val_mae_native),
        "val_mae_cap125": float(val_mae_cap125),
        "val_mae_raw": float(val_mae_raw),
        "test_mae_raw": compute_mae(y_test_raw, test_preds),
        "test_rmse_raw": compute_rmse(y_test_raw, test_preds),
        "test_nasa_raw": compute_nasa_score(y_test_raw, test_preds),
        "test_mae_cap125": compute_mae(y_test_cap125, test_preds),
        "test_rmse_cap125": compute_rmse(y_test_cap125, test_preds),
        "test_nasa_cap125": compute_nasa_score(y_test_cap125, test_preds),
    }

    ckpt_name = f"cap_{cap_label}_layers_{num_layers}_seed_{seed}.pt"
    ckpt_path = runs_dir / ckpt_name
    torch.save(
        {
            "model_state_dict": trained_model.state_dict(),
            "config": {
                "input_size": CHAMPION_CONFIG["input_size"],
                "hidden_size": CHAMPION_CONFIG["hidden_size"],
                "num_layers": int(num_layers),
                "dropout_rate": CHAMPION_CONFIG["dropout_rate"],
                "sequence_length": CHAMPION_CONFIG["sequence_length"],
                "target_scale": target_scale,
                "rul_cap": cap_label,
                "seed": int(seed),
            },
            "metrics": metrics,
            "history": history,
        },
        ckpt_path,
    )
    metrics["checkpoint_path"] = str(ckpt_path.relative_to(PROJECT_ROOT)) if ckpt_path.is_relative_to(PROJECT_ROOT) else str(ckpt_path)

    return metrics


def aggregate_runs(
    experiment: str,
    factor: str,
    level: str,
    runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-seed metrics into mean and std summary row."""
    metric_keys = [
        "val_mae",
        "val_mae_cap125",
        "val_mae_raw",
        "test_mae_raw",
        "test_rmse_raw",
        "test_nasa_raw",
        "test_mae_cap125",
        "test_rmse_cap125",
        "test_nasa_cap125",
        "best_epoch",
        "epochs_trained",
        "runtime_sec",
    ]
    summary: Dict[str, Any] = {
        "experiment": experiment,
        "factor": factor,
        "level": level,
        "rul_cap": runs[0]["rul_cap"],
        "target_scale": runs[0]["target_scale"],
        "num_layers": runs[0]["num_layers"],
        "n_seeds": len(runs),
        "seeds": ",".join(str(r["seed"]) for r in runs),
    }
    for k in metric_keys:
        vals = np.array([r[k] for r in runs], dtype=float)
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=0))
    return summary


def format_mean_std(mean: float, std: float, decimals: int = 2) -> str:
    """Format mean +/- std string."""
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def generate_markdown_report(
    summary_df: pd.DataFrame,
    meta: Dict[str, Any],
) -> str:
    """Build clean Markdown summary tables for Experiment A and Experiment B."""
    lines = [
        "# Supplementary Ablation Study: RUL Cap & LSTM Depth",
        "",
        "## Experimental Setup",
        f"- **Compute Device:** `{meta['device']}`",
        f"- **Fixed Hyperparameters:** `hidden_size={CHAMPION_CONFIG['hidden_size']}`, "
        f"`dropout={CHAMPION_CONFIG['dropout_rate']}`, `lr={CHAMPION_CONFIG['learning_rate']}`, "
        f"`batch_size={CHAMPION_CONFIG['batch_size']}`, `Adam`, `MSELoss`, "
        f"`patience={meta['patience']}`, `max_epochs={meta['epochs']}`, `L={CHAMPION_CONFIG['sequence_length']}`",
        f"- **Seeds:** `{meta['seeds_used']}` (first run time: `{meta['first_run_sec']:.2f}s`)",
        "- **Scoring References:** All models are scored uniformly against both (1) Raw True RUL (`RUL_FD001.txt`) "
        "and (2) Capped True RUL (`min(RUL, 125)`). Early stopping monitors Validation MAE only.",
        "",
    ]

    for exp_name, exp_title in [
        ("Experiment A (RUL Cap)", "## Experiment A: RUL Capping Ablation (num_layers = 2)"),
        ("Experiment B (Depth)", "## Experiment B: LSTM Depth Ablation (cap = 125)"),
    ]:
        sub = summary_df[summary_df["experiment"] == exp_name]
        if sub.empty:
            continue
        lines.extend([
            exp_title,
            "",
            "| Level | Target Scale | Val MAE (Native) | Test MAE (Cap 125) | Test RMSE (Cap 125) | Test NASA (Cap 125) | Test MAE (Raw) | Test RMSE (Raw) | Test NASA (Raw) | Best Epoch | Epochs Trained | Runtime (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for _, row in sub.iterrows():
            level_str = str(row["level"])
            if (exp_name.startswith("Experiment A") and row["rul_cap"] == "125") or (
                exp_name.startswith("Experiment B") and int(row["num_layers"]) == 2
            ):
                level_str = f"**{level_str} (Champion)**"
            lines.append(
                f"| {level_str} "
                f"| {row['target_scale']:.0f} "
                f"| {format_mean_std(row['val_mae_mean'], row['val_mae_std'])} "
                f"| {format_mean_std(row['test_mae_cap125_mean'], row['test_mae_cap125_std'])} "
                f"| {format_mean_std(row['test_rmse_cap125_mean'], row['test_rmse_cap125_std'])} "
                f"| {format_mean_std(row['test_nasa_cap125_mean'], row['test_nasa_cap125_std'], 1)} "
                f"| {format_mean_std(row['test_mae_raw_mean'], row['test_mae_raw_std'])} "
                f"| {format_mean_std(row['test_rmse_raw_mean'], row['test_rmse_raw_std'])} "
                f"| {format_mean_std(row['test_nasa_raw_mean'], row['test_nasa_raw_std'], 1)} "
                f"| {format_mean_std(row['best_epoch_mean'], row['best_epoch_std'], 1)} "
                f"| {format_mean_std(row['epochs_trained_mean'], row['epochs_trained_std'], 1)} "
                f"| {format_mean_std(row['runtime_sec_mean'], row['runtime_sec_std'], 1)} |"
            )
        lines.append("")

    return "\n".join(lines)


def plot_ablation(
    sub_df: pd.DataFrame,
    x_labels: List[str],
    champion_idx: int,
    title: str,
    xlabel: str,
    out_path: Path,
) -> None:
    """Create 3-panel ablation comparison chart (MAE, RMSE, NASA Score across both references)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    x = np.arange(len(x_labels))
    width = 0.36

    panels = [
        ("MAE (Cycles)", "test_mae_cap125", "test_mae_raw"),
        ("RMSE (Cycles)", "test_rmse_cap125", "test_rmse_raw"),
        ("NASA Asymmetric Score", "test_nasa_cap125", "test_nasa_raw"),
    ]

    for ax, (ylabel, cap_col, raw_col) in zip(axes, panels):
        cap_means = sub_df[f"{cap_col}_mean"].values
        cap_stds = sub_df[f"{cap_col}_std"].values
        raw_means = sub_df[f"{raw_col}_mean"].values
        raw_stds = sub_df[f"{raw_col}_std"].values

        bars_cap = ax.bar(
            x - width / 2,
            cap_means,
            width,
            yerr=cap_stds,
            capsize=4,
            label="vs. Capped RUL (125)",
            color="#2563eb",
            alpha=0.88,
            edgecolor="#0f172a",
            linewidth=0.7,
        )
        bars_raw = ax.bar(
            x + width / 2,
            raw_means,
            width,
            yerr=raw_stds,
            capsize=4,
            label="vs. Raw True RUL",
            color="#f59e0b",
            alpha=0.88,
            edgecolor="#0f172a",
            linewidth=0.7,
        )

        # Highlight champion position
        if 0 <= champion_idx < len(x):
            ax.axvspan(
                champion_idx - 0.45,
                champion_idx + 0.45,
                color="#10b981",
                alpha=0.10,
                zorder=0,
                label="Champion Setting" if ax is axes[0] else None,
            )

        for b, std_val in list(zip(bars_cap, cap_stds)) + list(zip(bars_raw, raw_stds)):
            h = b.get_height()
            fmt = f"{h:.0f}" if "nasa" in cap_col else f"{h:.1f}"
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + std_val + max(cap_means.max(), raw_means.max()) * 0.015,
                fmt,
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

        max_top = max(float(np.max(cap_means + cap_stds)), float(np.max(raw_means + raw_stds)))
        ax.set_ylim(0, max_top * 1.15 if max_top > 0 else 1.0)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(ylabel, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_ablations(
    caps: Optional[List[Union[int, str]]] = None,
    depths: Optional[List[int]] = None,
    seeds: Optional[List[int]] = None,
    epochs: int = 60,
    patience: int = 8,
    outputs_dir: Optional[Path] = None,
    plots_dir: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    time_limit_single_sec: float = 360.0,
    time_one_only: bool = False,
) -> Dict[str, Any]:
    """Execute Experiments A and B ablations and persist CSV, JSON, MD, and plots."""
    if caps is None:
        caps = [100, 125, 150, "none"]
    if depths is None:
        depths = [1, 2, 3]
    if seeds is None:
        seeds = [42, 43, 44]

    outputs_dir = outputs_dir or (PROJECT_ROOT / "outputs")
    plots_dir = plots_dir or (outputs_dir / "eda_plots")
    runs_dir = runs_dir or (PROJECT_ROOT / "scratch" / "ablation_runs")

    outputs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("SUPPLEMENTARY ABLATION STUDY: RUL CAP (EXP A) & LSTM DEPTH (EXP B)")
    print("=" * 80)
    print(f"Device: {device} | Max Epochs: {epochs} | Patience: {patience} | Seeds: {seeds}")

    before_hashes = print_protected_hashes("BEFORE")
    expected_results_md5 = "3836c87899fed7c9d4ea725678734165"
    if before_hashes["results_final.json"] != expected_results_md5:
        raise RuntimeError(
            f"results_final.json MD5 mismatch before start: {before_hashes['results_final.json']}"
        )

    # Cache prepared datasets by cap label so preprocessing stays fast and consistent
    datasets_by_cap: Dict[str, Dict[str, Any]] = {}
    unique_caps_needed: List[Union[int, str]] = list(caps)
    if depths and 125 not in unique_caps_needed and "125" not in [str(c) for c in unique_caps_needed]:
        unique_caps_needed.append(125)

    for c in unique_caps_needed:
        ds = prepare_datasets(
            cap=c,
            runs_dir=runs_dir,
            sequence_length=CHAMPION_CONFIG["sequence_length"],
            val_ratio=CHAMPION_CONFIG["val_ratio"],
            split_seed=CHAMPION_CONFIG["split_seed"],
        )
        datasets_by_cap[ds["cap_label"]] = ds

    # Run and time the first run (baseline cap=125, layers=2, seed=seeds[0])
    # unless baseline isn't requested (e.g., tiny smoke test override)
    run_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    first_cap = "125" if "125" in datasets_by_cap else str(caps[0])
    first_layers = 2 if 2 in depths else depths[0]
    first_seed = seeds[0]

    print(
        f"\n[Timing Probe] Running baseline cap={first_cap}, num_layers={first_layers}, seed={first_seed}..."
    )
    first_result = run_single_configuration(
        data=datasets_by_cap[first_cap],
        num_layers=first_layers,
        seed=first_seed,
        epochs=epochs,
        patience=patience,
        runs_dir=runs_dir,
        device=device,
    )
    run_cache[(first_cap, first_layers, first_seed)] = first_result
    first_run_sec = first_result["runtime_sec"]
    print(
        f"  -> Completed in {first_run_sec:.2f}s | "
        f"Best Ep: {first_result['best_epoch']}/{first_result['epochs_trained']} | "
        f"Val MAE: {first_result['val_mae']:.2f} | "
        f"Test MAE (cap125/raw): {first_result['test_mae_cap125']:.2f} / {first_result['test_mae_raw']:.2f}"
    )

    if time_one_only:
        print_protected_hashes("AFTER (time-one-only)")
        return {"first_run": first_result, "before_hashes": before_hashes}

    if first_run_sec > time_limit_single_sec and len(seeds) > 1:
        print(
            f"  [Timing Notice] Single run ({first_run_sec:.1f}s) exceeded {time_limit_single_sec:.0f}s; "
            f"restricting to seed {first_seed} only."
        )
        seeds_used = [first_seed]
    else:
        seeds_used = list(seeds)

    def get_or_run(cap_val: Union[int, str], layers_val: int, seed_val: int) -> Dict[str, Any]:
        c_key = str(cap_val).lower() if str(cap_val).lower() == "none" else str(int(cap_val))
        key = (c_key, int(layers_val), int(seed_val))
        if key not in run_cache:
            print(f"  Running cap={c_key}, num_layers={layers_val}, seed={seed_val}...")
            res = run_single_configuration(
                data=datasets_by_cap[c_key],
                num_layers=layers_val,
                seed=seed_val,
                epochs=epochs,
                patience=patience,
                runs_dir=runs_dir,
                device=device,
            )
            print(
                f"    -> {res['runtime_sec']:.2f}s | Ep {res['best_epoch']}/{res['epochs_trained']} | "
                f"Val MAE={res['val_mae']:.2f} | Test MAE(cap125/raw)={res['test_mae_cap125']:.2f}/{res['test_mae_raw']:.2f} | "
                f"NASA(cap125/raw)={res['test_nasa_cap125']:.1f}/{res['test_nasa_raw']:.1f}"
            )
            run_cache[key] = res
        return run_cache[key]

    summary_rows: List[Dict[str, Any]] = []

    print("\n[Experiment A] RUL Cap Ablation (num_layers=2)...")
    for c in caps:
        runs_for_level = [get_or_run(c, 2, s) for s in seeds_used]
        label = "None (raw)" if str(c).lower() == "none" else f"cap={c}"
        summary_rows.append(
            aggregate_runs("Experiment A (RUL Cap)", "rul_cap", label, runs_for_level)
        )

    print("\n[Experiment B] LSTM Depth Ablation (cap=125)...")
    for d in depths:
        runs_for_level = [get_or_run(125, d, s) for s in seeds_used]
        summary_rows.append(
            aggregate_runs("Experiment B (Depth)", "num_layers", f"layers={d}", runs_for_level)
        )

    summary_df = pd.DataFrame(summary_rows)
    csv_path = outputs_dir / "ablation_cap_depth.csv"
    json_path = outputs_dir / "ablation_cap_depth.json"
    md_path = outputs_dir / "ablation_cap_depth.md"

    summary_df.to_csv(csv_path, index=False)

    after_hashes = print_protected_hashes("AFTER")
    if after_hashes != before_hashes:
        raise RuntimeError(
            f"Protected file hash changed! Before={before_hashes}, After={after_hashes}"
        )

    meta = {
        "device": str(device),
        "epochs": epochs,
        "patience": patience,
        "seeds_requested": seeds,
        "seeds_used": seeds_used,
        "first_run_sec": first_run_sec,
        "champion_config": CHAMPION_CONFIG,
        "before_hashes": before_hashes,
        "after_hashes": after_hashes,
    }

    report_payload = {
        "metadata": meta,
        "summary": summary_rows,
        "per_seed_runs": list(run_cache.values()),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    md_text = generate_markdown_report(summary_df, meta)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    # Plots
    exp_a_df = summary_df[summary_df["experiment"] == "Experiment A (RUL Cap)"]
    if not exp_a_df.empty:
        cap_labels = [
            f"Cap {r['rul_cap']}" if r["rul_cap"] != "none" else "No Cap\n(Raw)"
            for _, r in exp_a_df.iterrows()
        ]
        champ_a_idx = next(
            (i for i, (_, r) in enumerate(exp_a_df.iterrows()) if r["rul_cap"] == "125"),
            -1,
        )
        plot_ablation(
            exp_a_df,
            cap_labels,
            champ_a_idx,
            title="Experiment A: RUL Capping Ablation (2-Layer LSTM, Test Metrics vs. Fixed References)",
            xlabel="Training RUL Cap",
            out_path=plots_dir / "ablation_cap.png",
        )

    exp_b_df = summary_df[summary_df["experiment"] == "Experiment B (Depth)"]
    if not exp_b_df.empty:
        depth_labels = [f"{int(r['num_layers'])} Layer{'s' if int(r['num_layers']) > 1 else ''}" for _, r in exp_b_df.iterrows()]
        champ_b_idx = next(
            (i for i, (_, r) in enumerate(exp_b_df.iterrows()) if int(r["num_layers"]) == 2),
            -1,
        )
        plot_ablation(
            exp_b_df,
            depth_labels,
            champ_b_idx,
            title="Experiment B: LSTM Depth Ablation (Cap=125, Test Metrics vs. Fixed References)",
            xlabel="Number of LSTM Layers",
            out_path=plots_dir / "ablation_depth.png",
        )

    print(f"\nSaved ablation outputs:\n  - {csv_path}\n  - {json_path}\n  - {md_path}")
    print(f"  - {plots_dir / 'ablation_cap.png'}\n  - {plots_dir / 'ablation_depth.png'}")
    return report_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 supplementary ablations (RUL cap & LSTM depth).")
    parser.add_argument("--epochs", type=int, default=CHAMPION_CONFIG["max_epochs"])
    parser.add_argument("--patience", type=int, default=CHAMPION_CONFIG["patience"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--time-one-only", action="store_true", help="Time a single baseline run and exit.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablations(
        seeds=args.seeds,
        epochs=args.epochs,
        patience=args.patience,
        time_one_only=args.time_one_only,
    )
