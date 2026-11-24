"""
src/service.py

Unified service layer for predictive maintenance fleet analytics and decision-making.
Extracts pure-Python domain logic and data accessors away from Streamlit UI code
so both the Streamlit dashboard (app/app.py) and the FastAPI backend (web/api.py)
can consume identical business logic with zero duplication and zero leakage.

Single Source of Truth: outputs/results_final.json.
"""

import sys
import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union, Sequence
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_cmapss
from src.agents import (
    PrognosticAgent,
    ResourceAgent,
    CostAgent,
    CoordinatorAgent,
)
from src.simulator import EngineObservation

RESULTS_FINAL_PATH = PROJECT_ROOT / "outputs" / "results_final.json"
OOF_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "oof_predictions_L30.csv"
DECISION_LOG_PATH = PROJECT_ROOT / "outputs" / "decision_log.jsonl"
PHASE7_RESULTS_PATH = PROJECT_ROOT / "outputs" / "phase7_results.json"
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train_FD001.txt"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_FD001.txt"
RUL_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "RUL_FD001.txt"

# Canonical E-017 Brief Test Fixture Definition (Section 14)
E017_FIXTURE: Dict[str, Any] = {
    "engine": "E-017 (Test Fixture)",
    "cycle": 120,
    "predicted_rul": 28.0,
    "interval": [21.0, 35.0],
    "chosen_cycle": 16,
    "escalated": False,
    "spare_order_cycle": 0,
    "reason": "Selected cycle 16 (offset +16 cycles) with lowest expected cost rate $18.38/cycle (prob_fail=0.0%, age=120). Cycle 22 deferred due to higher failure tail risk (prob_fail=7.22%, cost rate $21.89/cycle).",
    "candidates": [
        {"start_cycle": 16, "offset_s": 16, "feasible": True, "part_ready": True, "part_arrival": 8, "tech_ready": True, "cost_rate": 18.38, "prob_fail": 0.00},
        {"start_cycle": 17, "offset_s": 17, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
        {"start_cycle": 18, "offset_s": 18, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
        {"start_cycle": 19, "offset_s": 19, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
        {"start_cycle": 20, "offset_s": 20, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
        {"start_cycle": 21, "offset_s": 21, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
        {"start_cycle": 22, "offset_s": 22, "feasible": True, "part_ready": True, "part_arrival": 8, "tech_ready": True, "cost_rate": 21.89, "prob_fail": 0.0722},
        {"start_cycle": 23, "offset_s": 23, "feasible": False, "part_ready": True, "part_arrival": 8, "tech_ready": False, "cost_rate": None, "prob_fail": None},
    ],
}

# In-memory caches for fast sub-millisecond retrieval
_CACHE: Dict[str, Any] = {}


def load_results_final() -> Dict[str, Any]:
    """Load canonical evaluation benchmark from outputs/results_final.json."""
    if "results_final" not in _CACHE:
        if not RESULTS_FINAL_PATH.exists():
            return {}
        with open(RESULTS_FINAL_PATH, "r", encoding="utf-8") as f:
            _CACHE["results_final"] = json.load(f)
    return _CACHE["results_final"]


def load_oof_predictions() -> pd.DataFrame:
    """Load out-of-fold prognostic predictions and intervals."""
    if "oof_predictions" not in _CACHE:
        if not OOF_PREDICTIONS_PATH.exists():
            return pd.DataFrame()
        _CACHE["oof_predictions"] = pd.read_csv(OOF_PREDICTIONS_PATH)
    return _CACHE["oof_predictions"]


def load_decision_logs(max_records: int = 500) -> List[Dict[str, Any]]:
    """Load structured decision records from outputs/decision_log.jsonl."""
    if not DECISION_LOG_PATH.exists():
        return []
    records = []
    with open(DECISION_LOG_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_records:
                break
            line_str = line.strip()
            if line_str:
                try:
                    records.append(json.loads(line_str))
                except json.JSONDecodeError:
                    continue
    return records


def load_phase7_results() -> Dict[str, Any]:
    """Load Phase 7 sensitivity analysis results."""
    if "phase7_results" not in _CACHE:
        if not PHASE7_RESULTS_PATH.exists():
            return {}
        with open(PHASE7_RESULTS_PATH, "r", encoding="utf-8") as f:
            _CACHE["phase7_results"] = json.load(f)
    return _CACHE["phase7_results"]


def load_sensor_telemetry(unit_number: int) -> pd.DataFrame:
    """Load raw sensor measurements from train_FD001.txt for a specific engine unit."""
    if not TRAIN_DATA_PATH.exists():
        return pd.DataFrame()
    col_names = (
        ["unit_number", "time_in_cycles", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(TRAIN_DATA_PATH, sep=r"\s+", header=None, names=col_names)
    return df[df["unit_number"] == unit_number].copy()


def load_fd001_test_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load FD001 test telemetry data and ground-truth RUL."""
    if "fd001_test_data" not in _CACHE:
        _, test_df, y_test_df = load_cmapss(subset="FD001", data_dir=PROJECT_ROOT / "data" / "raw")
        _CACHE["fd001_test_data"] = (test_df, y_test_df)
    return _CACHE["fd001_test_data"]


def get_live_prognostic_agent() -> PrognosticAgent:
    """Load live PrognosticAgent from PyTorch LSTM checkpoint."""
    if "live_prognostic_agent" not in _CACHE:
        _CACHE["live_prognostic_agent"] = PrognosticAgent.from_checkpoint()
    return _CACHE["live_prognostic_agent"]


def parse_technician_cycles(
    tech_input: Union[str, Sequence[int]],
    current_cycle: int = 0,
    horizon_W: int = 60,
) -> np.ndarray:
    """
    Parse technician availability cycles into a binary capacity roster.
    Accepts comma-separated strings (e.g. '16, 22') or integer sequences.
    """
    total_len = current_cycle + horizon_W + 50
    roster = np.zeros(total_len, dtype=int)

    if isinstance(tech_input, str):
        if not tech_input.strip():
            return roster
        cycles = [int(c.strip()) for c in tech_input.split(",") if c.strip()]
    elif isinstance(tech_input, (list, tuple)):
        cycles = [int(c) for c in tech_input]
    else:
        cycles = []

    for c in cycles:
        abs_c = (current_cycle + c) if (c < current_cycle and current_cycle > 0) else c
        if abs_c < total_len - 1:
            roster[abs_c : abs_c + 2] = np.maximum(roster[abs_c : abs_c + 2], 1)
        elif abs_c < total_len:
            roster[abs_c] = max(roster[abs_c], 1)
    return roster


def run_live_decision(
    unit_id: int = 24,
    current_cycle: Optional[int] = None,
    lead_time: int = 8,
    tech_str: Union[str, List[int]] = "16, 22",
    c_pm: float = 2000.0,
    c_fail: float = 10000.0,
    c_down: float = 100.0,
    c_spare: float = 300.0,
    d_pm: int = 2,
    d_fail: int = 6,
    is_fixture: bool = False,
) -> Dict[str, Any]:
    """
    Execute the live end-to-end multi-agent decision pipeline.
    Connects PrognosticAgent (LSTM + residual interval), ResourceAgent (lead time & technician constraints),
    CostAgent (renewal reward cost rate), and CoordinatorAgent.
    """
    # Canonical string representation of technician slots for serialization
    if isinstance(tech_str, (list, tuple)):
        tech_repr = ", ".join(str(c) for c in tech_str)
    else:
        tech_repr = str(tech_str)

    if is_fixture:
        prognostic = PrognosticAgent(use_intervals=True)
        resource = ResourceAgent(spare_lead_time=lead_time, preventive_duration=d_pm, horizon_W=60)
        cost = CostAgent(
            cost_preventive=c_pm,
            cost_corrective=c_fail,
            cost_production_loss=c_down,
            cost_spare=c_spare,
            preventive_duration=d_pm,
            corrective_duration=d_fail,
        )
        coordinator = CoordinatorAgent(
            prognostic=prognostic,
            resource=resource,
            cost=cost,
            replan_k=5,
            horizon_W=60,
            spare_lead_time=lead_time,
        )
        roster = np.zeros(65, dtype=int)
        roster[16:18] = 1
        roster[22:24] = 1
        coordinator.reset(total_horizon=60, capacity_roster=roster)

        obs = EngineObservation(
            slot_id=0,
            unit_number=17,
            current_cycle=0,
            age=120,
            pred_rul=28.0,
            lower_rul=21.0,
            upper_rul=35.0,
            order_already_placed=False,
        )
        coordinator.plan_fleet(current_cycle=0, observations=[obs])
        rec = coordinator.decision_records[0]

        return {
            "unit_id": 17,
            "current_cycle": 0,
            "engine_age": 120,
            "max_obs_cycle": 120,
            "pred_rul": 28.0,
            "lower_rul": 21.0,
            "upper_rul": 35.0,
            "true_rul": 28.0,
            "outside_planning_horizon": False,
            "planning_horizon": int(lead_time + 60),
            "lead_time": int(lead_time),
            "horizon_W": 60,
            "rec": rec,
            "candidates": rec["candidates"],
            "tech_str": tech_repr,
            "is_fixture": True,
            "telemetry": None,
        }

    test_df, y_test_df = load_fd001_test_data()
    engine_data = test_df[test_df["unit_number"] == unit_id].copy()
    if engine_data.empty:
        raise ValueError(f"Engine unit #{unit_id} not found in FD001 test set.")

    max_obs_cycle = int(engine_data["time_in_cycles"].max())
    if current_cycle is None or current_cycle > max_obs_cycle:
        current_cycle = max_obs_cycle
    elif current_cycle < 1:
        current_cycle = 1

    engine_subset = engine_data[engine_data["time_in_cycles"] <= current_cycle].copy()

    # Ground truth calculation for evaluation display
    true_rul_last = float(y_test_df[y_test_df["unit_number"] == unit_id]["RUL"].values[0])
    true_rul_at_current = true_rul_last + (max_obs_cycle - current_cycle)

    # 1. Prognostic Agent (live LSTM inference)
    prognostic = get_live_prognostic_agent()
    pred_rul, lower_rul, upper_rul = prognostic.predict(engine_subset, method="binned_residual")

    # 2. Resource Agent
    resource = ResourceAgent(spare_lead_time=lead_time, preventive_duration=d_pm, horizon_W=60)
    roster = parse_technician_cycles(tech_str, current_cycle=current_cycle, horizon_W=60)

    # 3. Cost Agent
    cost = CostAgent(
        cost_preventive=c_pm,
        cost_corrective=c_fail,
        cost_production_loss=c_down,
        cost_spare=c_spare,
        preventive_duration=d_pm,
        corrective_duration=d_fail,
    )

    # 4. Coordinator Agent
    coordinator = CoordinatorAgent(
        prognostic=prognostic,
        resource=resource,
        cost=cost,
        replan_k=5,
        horizon_W=60,
        spare_lead_time=lead_time,
    )
    coordinator.reset(total_horizon=current_cycle + 60, capacity_roster=roster)

    obs = EngineObservation(
        slot_id=0,
        unit_number=unit_id,
        current_cycle=current_cycle,
        age=current_cycle,
        pred_rul=pred_rul,
        lower_rul=lower_rul,
        upper_rul=upper_rul,
        order_already_placed=False,
    )
    coordinator.plan_fleet(current_cycle=current_cycle, observations=[obs])
    planning_horizon = int(lead_time + 60)

    if not coordinator.decision_records:
        return {
            "unit_id": unit_id,
            "current_cycle": current_cycle,
            "engine_age": current_cycle,
            "max_obs_cycle": max_obs_cycle,
            "pred_rul": float(pred_rul),
            "lower_rul": float(lower_rul),
            "upper_rul": float(upper_rul),
            "true_rul": float(true_rul_at_current),
            "outside_planning_horizon": True,
            "planning_horizon": planning_horizon,
            "lead_time": int(lead_time),
            "horizon_W": 60,
            "rec": None,
            "candidates": [],
            "tech_str": tech_repr,
            "is_fixture": False,
            "telemetry": engine_subset,
        }

    rec = coordinator.decision_records[0]

    return {
        "unit_id": unit_id,
        "current_cycle": current_cycle,
        "engine_age": current_cycle,
        "max_obs_cycle": max_obs_cycle,
        "pred_rul": float(pred_rul),
        "lower_rul": float(lower_rul),
        "upper_rul": float(upper_rul),
        "true_rul": float(true_rul_at_current),
        "outside_planning_horizon": False,
        "planning_horizon": planning_horizon,
        "lead_time": int(lead_time),
        "horizon_W": 60,
        "rec": rec,
        "candidates": rec["candidates"],
        "tech_str": tech_repr,
        "is_fixture": False,
        "telemetry": engine_subset,
    }


def get_fleet_snapshot(
    snapshot_pct: int = 80,
    stagger: bool = False,
) -> Dict[str, Any]:
    """
    Generate fleet operational health overview across all 100 aircraft fleet slots.
    Status calculation strictly adheres to:
    - Critical: RUL <= 20
    - Planned: 20 < RUL <= 45
    - OK: RUL > 45
    - Escalated: only if the snapshot's own RUL puts engine in a window that could not be scheduled.
    Counts sum exactly to 100.
    """
    oof_df = load_oof_predictions()
    decision_logs = load_decision_logs()

    if oof_df.empty:
        return {
            "snapshot_pct": snapshot_pct,
            "stagger": stagger,
            "counts": {"critical": 0, "escalated": 0, "planned": 0, "ok": 0, "total": 0},
            "summary": "OOF predictions unavailable.",
            "engines": [],
        }

    dec_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for d in decision_logs:
        eng_str = d.get("engine", "")
        c_val = d.get("cycle")
        try:
            u_id = int(eng_str.replace("E-", ""))
            if c_val is not None:
                dec_map[(u_id, int(c_val))] = d
        except (ValueError, TypeError):
            continue

    latest_records = []
    for u in range(1, 101):
        sub = oof_df[oof_df["unit_number"] == u]
        if sub.empty:
            continue
        max_cycles = len(sub)
        if stagger:
            pct_u = np.clip(snapshot_pct + ((u * 17) % 51 - 25), 10, 100)
        else:
            pct_u = snapshot_pct
        target_idx = max(0, min(max_cycles - 1, int(round(max_cycles * (pct_u / 100.0))) - 1))
        row = sub.iloc[target_idx]
        pred_rul = float(row["pred_rul"])
        lower_rul = float(row["lower"])
        upper_rul = float(row["upper"])
        current_age = int(row["cycle"])

        d_info = dec_map.get((u, current_age))
        if pred_rul <= 20.0:
            status = "ESCALATED" if (d_info and d_info.get("escalated", False)) else "CRITICAL"
        elif pred_rul <= 45.0:
            status = "ESCALATED" if (d_info and d_info.get("escalated", False)) else "PLANNED"
        else:
            status = "OK"

        if d_info and d_info.get("chosen_cycle") is not None:
            planned_start = str(d_info["chosen_cycle"])
        else:
            planned_start = "Not Scheduled"

        latest_records.append({
            "unit_id": f"E-{u:03d}",
            "unit_number": u,
            "current_cycle": current_age,
            "pred_rul": round(pred_rul, 1),
            "lower_rul": round(lower_rul, 1),
            "upper_rul": round(upper_rul, 1),
            "uncertainty_width": round(upper_rul - lower_rul, 1),
            "planned_overhaul_cycle": planned_start,
            "status": status,
        })

    # Sort engines by urgency (lowest predicted RUL first)
    latest_records.sort(key=lambda r: r["pred_rul"])

    n_crit = sum(1 for r in latest_records if r["status"] == "CRITICAL")
    n_esc = sum(1 for r in latest_records if r["status"] == "ESCALATED")
    n_plan = sum(1 for r in latest_records if r["status"] == "PLANNED")
    n_ok = sum(1 for r in latest_records if r["status"] == "OK")
    n_total = len(latest_records)

    summary_text = (
        f"{n_crit + n_esc} engines need service within 20 cycles (Critical/Escalated urgency), "
        f"{n_plan} engines planned for service within 20–45 cycles, and {n_ok} engines nominal (>45 cycles). "
        f"All {n_total} active fleet units accounted for."
    )

    return {
        "snapshot_pct": snapshot_pct,
        "stagger": stagger,
        "counts": {
            "critical": n_crit,
            "escalated": n_esc,
            "planned": n_plan,
            "ok": n_ok,
            "total": n_total,
        },
        "summary": summary_text,
        "engines": latest_records,
    }


def get_policy_results(scenario: str = "B") -> Dict[str, Any]:
    """
    Retrieve benchmark policy economics for Scenario A, B, or C from results_final.json.
    All cost differences and savings percentages are dynamically computed from file data, never typed.
    """
    data = load_results_final()
    scenarios = data.get("scenarios", {})

    key_map = {
        "a": "scenario_a",
        "scenario_a": "scenario_a",
        "b": "scenario_b",
        "scenario_b": "scenario_b",
        "c": "scenario_c",
        "scenario_c": "scenario_c",
    }
    s_key = key_map.get(str(scenario).strip().lower())
    if not s_key or s_key not in scenarios:
        raise ValueError(f"Scenario '{scenario}' not found. Available: A, B, C.")

    scen_info = scenarios[s_key]
    paired = scen_info.get("paired_vs_naive", {})

    # Compute cross-scenario summary dynamically from raw numbers
    cross_summary = {}
    for sk in ["scenario_a", "scenario_b", "scenario_c"]:
        if sk in scenarios:
            p = scenarios[sk].get("paired_vs_naive", {})
            diff = float(p.get("diff_mean_dollar", 0.0))
            pct = float(p.get("saving_pct_over_naive", 0.0))
            cross_summary[sk] = {
                "diff_dollar": diff,
                "saving_pct": pct,
                "agent_cost": float(p.get("agent_interval_mean_cost", 0.0)),
                "ci_95": p.get("ci_95", [0.0, 0.0]),
                "p_value": float(p.get("p_value", 1.0)),
            }

    # Format policy metrics cleanly
    policies_formatted = {}
    for pol_name, pol_data in scen_info.get("policies", {}).items():
        policies_formatted[pol_name] = {
            "mean_cost": float(pol_data.get("mean_cost", 0.0)),
            "std_cost": float(pol_data.get("std_cost_sample", 0.0)),
            "mean_failures": float(pol_data.get("mean_failures", 0.0)),
            "mean_pm_actions": float(pol_data.get("mean_pm_actions", 0.0)),
            "downtime_pct": float(pol_data.get("downtime_pct", 0.0)),
            "utilization": float(pol_data.get("utilization", 0.0)),
            "offered_load": float(pol_data.get("offered_load", 0.0)),
            "num_escalations": float(pol_data.get("num_escalations", 0.0)),
            "cost_decomposition": pol_data.get("cost_decomposition", {}),
        }

    return {
        "scenario": s_key,
        "label": {
            "scenario_a": "Scenario A (Abundant: Constant 4 Techs/Cycle)",
            "scenario_b": "Scenario B (Constrained: Mean 1.549 Techs/Cycle, Target Util ~80%)",
            "scenario_c": "Scenario C (Tight: Mean 1.487 Techs/Cycle, Target Util ~90%)",
        }[s_key],
        "T_star": scen_info.get("T_star"),
        "tau_star": scen_info.get("tau_star"),
        "m_star": scen_info.get("m_star"),
        "fixed_infeasible": bool(scen_info.get("fixed_infeasible", False)),
        "paired_vs_naive": {
            "agent_cost": float(paired.get("agent_interval_mean_cost", 0.0)),
            "diff_mean_dollar": float(paired.get("diff_mean_dollar", 0.0)),
            "saving_pct_over_naive": float(paired.get("saving_pct_over_naive", 0.0)),
            "ci_95": paired.get("ci_95", [0.0, 0.0]),
            "p_value": float(paired.get("p_value", 1.0)),
        },
        "cross_scenario_savings": cross_summary,
        "policies": policies_formatted,
    }


def get_sensitivity_data() -> Dict[str, Any]:
    """
    Retrieve Phase 7 sensitivity analysis results (lead times and failure penalties).
    All cost differences, savings %, and metrics are computed dynamically from phase7_results.json.
    """
    p7 = load_phase7_results()
    if not p7:
        return {"lead_time_sweep": [], "failure_penalty_sweep": []}

    # 1. Lead Time Sweep on Scenario B: L in [4, 8, 12, 16]
    l_keys = [("L4_cf10000", 4), ("L8_cf10000", 8), ("L12_cf10000", 12), ("L16_cf10000", 16)]
    lead_time_sweep = []
    for k, l_val in l_keys:
        if k in p7:
            entry = p7[k]
            tau = entry.get("tau_star")
            eval_res = entry.get("evaluation_results", {})
            naive_data = eval_res.get(f"Naive Threshold (tau={tau})") or eval_res.get("Naive Threshold")
            agent_data = eval_res.get("Agent-Interval")

            if naive_data and agent_data:
                naive_c = float(naive_data.get("mean_cost", 0.0))
                agent_c = float(agent_data.get("mean_cost", 0.0))
                diff_dollar = agent_c - naive_c
                saving_pct = ((naive_c - agent_c) / naive_c) * 100.0 if naive_c > 0 else 0.0
                ci = agent_data.get("diff_vs_naive_ci", [0.0, 0.0])

                lead_time_sweep.append({
                    "lead_time": l_val,
                    "lead_time_label": f"L = {l_val} cycles",
                    "tau_star": tau,
                    "naive_cost": naive_c,
                    "agent_interval_cost": agent_c,
                    "difference_dollar": diff_dollar,
                    "saving_pct": round(saving_pct, 2),
                    "ci_95": ci,
                })

    # 2. Failure Penalty Sweep: C_fail in [10000, 20000, 40000] at L=8
    p_keys = [("L8_cf10000", 10000.0, "5x"), ("L8_cf20000", 20000.0, "10x"), ("L8_cf40000", 40000.0, "20x")]
    failure_penalty_sweep = []
    for k, cf_val, mult in p_keys:
        if k in p7:
            entry = p7[k]
            eval_res = entry.get("evaluation_results", {})
            pt_data = eval_res.get("Agent-Point", {})
            inv_data = eval_res.get("Agent-Interval", {})

            pt_cost = float(pt_data.get("mean_cost", 0.0))
            pt_fail = float(pt_data.get("mean_failures", 0.0))
            inv_cost = float(inv_data.get("mean_cost", 0.0))
            inv_fail = float(inv_data.get("mean_failures", 0.0))
            adv_dollar = inv_cost - pt_cost

            failure_penalty_sweep.append({
                "failure_penalty": cf_val,
                "label": f"${cf_val:,.0f} ({mult})",
                "agent_point_failures": round(pt_fail, 2),
                "agent_point_cost": pt_cost,
                "agent_interval_failures": round(inv_fail, 2),
                "agent_interval_cost": inv_cost,
                "multi_agent_advantage": adv_dollar,
            })

    return {
        "lead_time_sweep": lead_time_sweep,
        "failure_penalty_sweep": failure_penalty_sweep,
    }


def get_engine_list() -> List[Dict[str, Any]]:
    """List all 100 aircraft test engines with flight cycle bounds and metadata."""
    test_df, y_test_df = load_fd001_test_data()
    y_map = dict(zip(y_test_df["unit_number"], y_test_df["RUL"]))
    engines = []
    for u in range(1, 101):
        sub = test_df[test_df["unit_number"] == u]
        max_c = int(sub["time_in_cycles"].max()) if not sub.empty else 0
        min_c = int(sub["time_in_cycles"].min()) if not sub.empty else 0
        final_rul = float(y_map.get(u, 0.0))
        engines.append({
            "engine_id": u,
            "unit_number": u,
            "label": f"Unit #{u:03d} (FD001)",
            "min_cycle": min_c,
            "max_cycle": max_c,
            "final_true_rul": final_rul,
        })
    return engines


INFORMATIVE_SENSORS: List[Dict[str, str]] = [
    {
        "sensor": "sensor_2",
        "name": "Total temperature at LPC outlet",
        "unit": "°R",
        "description": "Total temperature at LPC outlet (°R) showing thermal degradation",
    },
    {
        "sensor": "sensor_9",
        "name": "Physical core speed",
        "unit": "rpm",
        "description": "Physical core speed (rpm) tracking mechanical core degradation",
    },
    {
        "sensor": "sensor_11",
        "name": "Static pressure at HPC outlet",
        "unit": "psia",
        "description": "Static pressure at HPC outlet (psia) degradation indicator",
    },
    {
        "sensor": "sensor_14",
        "name": "Corrected core speed",
        "unit": "rpm",
        "description": "Corrected core speed (rpm) aerodynamic/mechanical degradation",
    },
]

_TRAJECTORY_CACHE: Dict[int, List[Dict[str, Any]]] = {}


def get_engine_trajectory(unit_id: int) -> List[Dict[str, Any]]:
    """
    Compute and cache full predicted-RUL degradation trajectory for an engine unit
    from cycle 30 up to max observed cycle using live LSTM inference + OOF residual table.
    """
    if unit_id in _TRAJECTORY_CACHE:
        return _TRAJECTORY_CACHE[unit_id]

    test_df, _ = load_fd001_test_data()
    sub = test_df[test_df["unit_number"] == unit_id]
    if sub.empty:
        raise ValueError(f"Engine #{unit_id} not found in FD001 dataset.")

    max_c = int(sub["time_in_cycles"].max())
    prognostic = get_live_prognostic_agent()

    trajectory = []
    for c in range(30, max_c + 1):
        s = sub[sub["time_in_cycles"] <= c]
        p, l, u = prognostic.predict(s, method="binned_residual")
        trajectory.append({
            "cycle": int(c),
            "pred_rul": round(float(p), 1),
            "lower": round(float(l), 1),
            "upper": round(float(u), 1),
        })

    _TRAJECTORY_CACHE[unit_id] = trajectory
    return trajectory


def get_engine_telemetry(unit_id: int, cycle: Optional[int] = None) -> Dict[str, Any]:
    """
    Retrieve raw multi-sensor telemetry records for a test engine up to a specified cycle,
    along with predicted-RUL trajectory from cycle 30 up to target cycle and informative sensors.
    """
    test_df, y_test_df = load_fd001_test_data()
    sub = test_df[test_df["unit_number"] == unit_id]
    if sub.empty:
        raise ValueError(f"Engine #{unit_id} not found in FD001 dataset.")

    max_obs = int(sub["time_in_cycles"].max())
    target_cycle = max_obs if cycle is None else min(max_obs, max(1, cycle))
    subset = sub[sub["time_in_cycles"] <= target_cycle].copy()

    true_rul_last = float(y_test_df[y_test_df["unit_number"] == unit_id]["RUL"].values[0])
    true_rul_at_target = true_rul_last + (max_obs - target_cycle)

    # Predicted RUL trajectory from cycle 30 up to target_cycle
    full_trajectory = get_engine_trajectory(unit_id)
    filtered_trajectory = [pt for pt in full_trajectory if pt["cycle"] <= target_cycle]

    return {
        "engine_id": unit_id,
        "current_cycle": target_cycle,
        "max_observed_cycle": max_obs,
        "true_rul_at_cycle": float(true_rul_at_target),
        "record_count": len(subset),
        "informative_sensors": INFORMATIVE_SENSORS,
        "predicted_rul_trajectory": filtered_trajectory,
        "telemetry": subset.to_dict(orient="records"),
    }
