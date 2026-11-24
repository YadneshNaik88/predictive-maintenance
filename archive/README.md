# Archive

This directory stores archived experimental scripts, historical verification benchmarks, and diagnostic artifacts retained for transparency and research auditability.

## Structure

- `archive/scratch/`: One-off and experimental scripts used during earlier development phases:
  - **Phase 8b Strict-Dispatch Experiment & Stall Audits:** Scripts investigating shop dispatch mechanics, forward calendar reservations, and dispatch priority (`step0_reservation_check.py`, `step0_stall_audit.py`, `check_full_stalls.py`, `check_stall_breakdown.py`, `trace_dispatch.py`, `debug_stalls.py`, `debug_print_reject.py`, `diagnose_rejections.py`).
  - **Scenario Calibration & Baseline Verification:** Scripts for calibrating simulation parameters and ensuring bit-for-bit equivalence against canonical baselines across seeds (`calibrate_scenarios.py`, `tune_all_scenarios.py`, `check_baseline_seed42.py`, `check_baseline_v1_bit_for_bit.py`, `verify_v1_exact_match.py`, `verify_fleet_snapshots.py`, `verify_live_lstm.py`).
  - **Diagnostics & Traces:** Granular tracing tools for single-slot histories and edge-case engine cycles (`trace_slot21.py`, `trace_slot55.py`, `trace_slot66.py`, `trace_e070.py`, `trace_e075.py`, `trace_c62.py`, `diagnose_tech100.py`, `check_holding_cost.py`).
  - **Historical Agent Versions:** Intermediate snapshots of agent implementations explored during multi-agent design iterations (`agents_v1.py`, `agents_v1_canonical.py`, `agents_step1440.py`, `clean_agents_v1.py`).
- `archive/outputs/`:
  - `results_final_v1.json`: Earlier canonical results benchmark file before Phase 8/8b consolidation.
  - `baseline_grid_B.csv`, `baseline_grid_C.csv`: Tuning grid evaluations for heuristic baselines under Scenarios B and C.
