"""
tests/test_service.py

Unit tests for src/service.py pure-Python domain service layer.
Verifies that the service output equals the baseline outputs for engine 24 at
flight cycles 186, 172, 153, 60, and for the canonical Section 14 E-017 fixture.
Also verifies fleet snapshots, policy benchmarks, and sensitivity analysis data loaders.
"""

import numpy as np
import pytest

from src.service import (
    run_live_decision,
    get_fleet_snapshot,
    get_policy_results,
    get_sensitivity_data,
    get_engine_list,
    get_engine_telemetry,
    E017_FIXTURE,
)


def test_service_decision_engine24_cycles():
    """Verify service outputs match expected values for engine 24 across key operational lifecycles."""
    # 1. Cycle 186 (Late-life, urgent overhaul window, inside planning horizon)
    res_186 = run_live_decision(unit_id=24, current_cycle=186, lead_time=8, tech_str="16, 22")
    assert res_186["outside_planning_horizon"] is False
    assert np.isclose(res_186["pred_rul"], 19.08, atol=0.2)
    assert res_186["rec"] is not None
    assert res_186["rec"]["chosen_cycle"] == 202
    assert res_186["rec"]["escalated"] is False
    assert len(res_186["candidates"]) > 0

    # 2. Cycle 172 (Mid-to-late life, inside planning horizon)
    res_172 = run_live_decision(unit_id=24, current_cycle=172, lead_time=8, tech_str="16, 22")
    assert res_172["outside_planning_horizon"] is False
    assert np.isclose(res_172["pred_rul"], 32.70, atol=0.2)
    assert res_172["rec"] is not None
    assert res_172["rec"]["chosen_cycle"] == 188
    assert res_172["rec"]["escalated"] is False

    # 3. Cycle 153 (Mid-life, inside planning horizon)
    res_153 = run_live_decision(unit_id=24, current_cycle=153, lead_time=8, tech_str="16, 22")
    assert res_153["outside_planning_horizon"] is False
    assert np.isclose(res_153["pred_rul"], 54.19, atol=0.2)
    assert res_153["rec"] is not None
    assert res_153["rec"]["chosen_cycle"] == 175
    assert res_153["rec"]["escalated"] is False

    # 4. Cycle 60 (Early-life, pred_rul ~ 123.4 > 68, outside planning horizon)
    res_60 = run_live_decision(unit_id=24, current_cycle=60, lead_time=8, tech_str="16, 22")
    assert res_60["outside_planning_horizon"] is True
    assert res_60["pred_rul"] > 68.0
    assert np.isclose(res_60["pred_rul"], 123.45, atol=0.5)
    assert res_60["rec"] is None
    assert len(res_60["candidates"]) == 0
    assert res_60["planning_horizon"] == 68


def test_service_decision_e017_fixture():
    """Verify service outputs for Section 14 E-017 canonical benchmark fixture."""
    res_fix = run_live_decision(unit_id=17, current_cycle=0, lead_time=8, is_fixture=True)
    assert res_fix["is_fixture"] is True
    assert res_fix["outside_planning_horizon"] is False
    assert res_fix["pred_rul"] == 28.0
    assert res_fix["lower_rul"] == 21.0
    assert res_fix["upper_rul"] == 35.0
    assert res_fix["rec"] is not None
    assert res_fix["rec"]["chosen_cycle"] == 16
    assert res_fix["rec"]["escalated"] is False

    # Check candidates match E017_FIXTURE
    cand_map = {c["start_cycle"]: c for c in res_fix["candidates"]}
    assert cand_map[16]["feasible"] is True
    assert cand_map[22]["feasible"] is True
    assert np.isclose(cand_map[16]["cost_rate"], 18.38, atol=0.05)
    assert np.isclose(cand_map[22]["cost_rate"], 21.89, atol=0.05)


def test_service_fleet_snapshot():
    """Verify fleet overview snapshot sums to 100 and follows RUL urgency rules."""
    snap = get_fleet_snapshot(snapshot_pct=80, stagger=False)
    counts = snap["counts"]
    assert counts["total"] == 100
    assert counts["critical"] + counts["escalated"] + counts["planned"] + counts["ok"] == 100
    assert len(snap["engines"]) == 100

    # Invariants on urgency thresholds
    for eng in snap["engines"]:
        rul = eng["pred_rul"]
        status = eng["status"]
        if rul <= 20.0:
            assert status in ["CRITICAL", "ESCALATED"]
        elif rul <= 45.0:
            assert status in ["PLANNED", "ESCALATED"]
        else:
            assert status == "OK"


def test_service_policy_and_sensitivity_results():
    """Verify policy benchmark retrieval and Phase 7 sensitivity analysis."""
    # Policy B
    pol_b = get_policy_results("B")
    assert pol_b["scenario"] == "scenario_b"
    assert "Agent-Interval" in pol_b["policies"]
    assert "Naive Threshold (tau=60)" in pol_b["policies"]
    assert pol_b["paired_vs_naive"]["diff_mean_dollar"] < 0  # Proactive coordination saves money

    # Sensitivity
    sens = get_sensitivity_data()
    assert len(sens["lead_time_sweep"]) == 4
    assert len(sens["failure_penalty_sweep"]) == 3
    for entry in sens["lead_time_sweep"]:
        assert entry["lead_time"] in [4, 8, 12, 16]
        assert entry["saving_pct"] > 0


def test_service_engine_telemetry_and_trajectory():
    """Verify get_engine_telemetry returns informative sensors and cached RUL trajectory from cycle 30."""
    # First call computes and caches
    tel = get_engine_telemetry(unit_id=24, cycle=100)
    assert tel["engine_id"] == 24
    assert tel["current_cycle"] == 100
    assert "informative_sensors" in tel
    assert len(tel["informative_sensors"]) == 4

    sensor_map = {s["sensor"]: s for s in tel["informative_sensors"]}
    assert "sensor_2" in sensor_map
    assert sensor_map["sensor_2"]["name"] == "Total temperature at LPC outlet"
    assert sensor_map["sensor_2"]["unit"] == "°R"
    assert "sensor_9" in sensor_map
    assert sensor_map["sensor_9"]["name"] == "Physical core speed"
    assert sensor_map["sensor_9"]["unit"] == "rpm"
    assert "sensor_11" in sensor_map
    assert sensor_map["sensor_11"]["name"] == "Static pressure at HPC outlet"
    assert sensor_map["sensor_11"]["unit"] == "psia"
    assert "sensor_14" in sensor_map
    assert sensor_map["sensor_14"]["name"] == "Corrected core speed"
    assert sensor_map["sensor_14"]["unit"] == "rpm"

    traj = tel["predicted_rul_trajectory"]
    assert len(traj) > 0
    assert traj[0]["cycle"] == 30
    assert traj[-1]["cycle"] == 100
    for pt in traj:
        assert pt["lower"] <= pt["pred_rul"] <= pt["upper"]

    # Second call uses cache and is instant
    tel2 = get_engine_telemetry(unit_id=24, cycle=60)
    assert tel2["current_cycle"] == 60
    traj2 = tel2["predicted_rul_trajectory"]
    assert traj2[0]["cycle"] == 30
    assert traj2[-1]["cycle"] == 60

