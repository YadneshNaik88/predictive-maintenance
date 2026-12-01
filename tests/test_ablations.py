"""
Smoke tests for notebooks/run_ablations.py.
"""

from pathlib import Path
import json
import pandas as pd

from notebooks.run_ablations import compute_md5, run_ablations


def test_run_ablations_one_epoch_smoke(tmp_path):
    """Run a fast 1-epoch ablation smoke test into tmp_path without touching canonical outputs."""
    project_root = Path(__file__).resolve().parents[1]
    protected = [
        project_root / "outputs" / "results_final.json",
        project_root / "outputs" / "best_lstm_model.pt",
        project_root / "outputs" / "scaler.pkl",
        project_root / "outputs" / "tuning_results.csv",
    ]
    before_md5 = {p.name: compute_md5(p) for p in protected if p.exists()}

    out_dir = tmp_path / "outputs"
    plots_dir = tmp_path / "plots"
    runs_dir = tmp_path / "runs"

    payload = run_ablations(
        caps=[125, "none"],
        depths=[1, 2],
        seeds=[42],
        epochs=1,
        patience=1,
        outputs_dir=out_dir,
        plots_dir=plots_dir,
        runs_dir=runs_dir,
    )

    after_md5 = {p.name: compute_md5(p) for p in protected if p.exists()}
    assert after_md5 == before_md5

    # Verify generated files exist and have expected schema
    csv_path = out_dir / "ablation_cap_depth.csv"
    json_path = out_dir / "ablation_cap_depth.json"
    md_path = out_dir / "ablation_cap_depth.md"
    cap_plot = plots_dir / "ablation_cap.png"
    depth_plot = plots_dir / "ablation_depth.png"

    for p in [csv_path, json_path, md_path, cap_plot, depth_plot]:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    df = pd.read_csv(csv_path)
    assert len(df) == 4  # 2 caps + 2 depths
    required_cols = {
        "experiment",
        "level",
        "val_mae_mean",
        "test_mae_raw_mean",
        "test_rmse_raw_mean",
        "test_nasa_raw_mean",
        "test_mae_cap125_mean",
        "test_rmse_cap125_mean",
        "test_nasa_cap125_mean",
        "best_epoch_mean",
        "epochs_trained_mean",
    }
    assert required_cols.issubset(set(df.columns))

    with open(json_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert len(loaded["per_seed_runs"]) == 3  # (125,2), (none,2), (125,1)
    assert "metadata" in loaded and loaded["metadata"]["epochs"] == 1
    assert len(payload["summary"]) == 4

    # Checkports and scaler stay strictly under runs_dir
    assert (runs_dir / "scaler.pkl").exists()
    pt_files = list(runs_dir.glob("*.pt"))
    assert len(pt_files) == 3
