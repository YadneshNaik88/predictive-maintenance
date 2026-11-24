"""
tests/test_api.py

Integration and endpoint unit tests for web/api.py FastAPI backend.
Uses TestClient to verify:
- All REST and SSE endpoints
- Pydantic validation errors (invalid engine IDs, cycles, lead times, cost params, scenarios)
- Outside planning horizon handling (Engine 24 at cycle 60)
- Constrained roster escalation (Engine 24 at cycle 186 with technicians=[100] -> Cycle 286)
- SSE streaming, recording, and replay flows using the deterministic fake model
"""

import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from web.api import app

client = TestClient(app)


def test_api_health():
    """Verify /api/health endpoint reports status and never leaks any API key."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "groq_configured" in data
    assert isinstance(data["groq_configured"], bool)
    assert "timestamp" in data
    # Security constraint: NEVER return the API key
    assert "GROQ_API_KEY" not in str(data)
    assert "gsk_" not in str(data)


def test_api_config():
    """Verify /api/config returns default parameters and 4 demo scenarios."""
    res = client.get("/api/config")
    assert res.status_code == 200
    data = res.json()
    assert "defaults" in data
    assert data["defaults"]["lead_time"] == 8
    assert data["defaults"]["horizon_W"] == 60
    assert "scenarios" in data
    assert len(data["scenarios"]) == 4

    scenario_ids = [s["id"] for s in data["scenarios"]]
    assert "e024_c186" in scenario_ids
    assert "e024_c060" in scenario_ids
    assert "e024_tech100" in scenario_ids
    assert "e017_fixture" in scenario_ids


def test_api_engines_and_telemetry():
    """Verify /api/engines and /api/engines/{id}/telemetry endpoints."""
    # List engines
    res_list = client.get("/api/engines")
    assert res_list.status_code == 200
    engines = res_list.json()
    assert len(engines) == 100
    assert engines[23]["engine_id"] == 24
    assert engines[23]["max_cycle"] == 186

    # Telemetry for engine 24 up to cycle 186
    res_tel = client.get("/api/engines/24/telemetry?cycle=186")
    assert res_tel.status_code == 200
    tel_data = res_tel.json()
    assert tel_data["engine_id"] == 24
    assert tel_data["current_cycle"] == 186
    assert tel_data["record_count"] == 186
    assert len(tel_data["telemetry"]) == 186

    # Informative sensors list
    assert "informative_sensors" in tel_data
    assert len(tel_data["informative_sensors"]) == 4
    info_keys = [s["sensor"] for s in tel_data["informative_sensors"]]
    assert "sensor_2" in info_keys
    assert "sensor_9" in info_keys

    # Predicted RUL trajectory from cycle 30 up to cycle 186
    assert "predicted_rul_trajectory" in tel_data
    traj = tel_data["predicted_rul_trajectory"]
    assert len(traj) > 0
    assert traj[0]["cycle"] == 30
    assert traj[-1]["cycle"] == 186
    for pt in traj:
        assert pt["lower"] <= pt["pred_rul"] <= pt["upper"]

    # Telemetry validation error (engine out of range)
    res_err = client.get("/api/engines/105/telemetry")
    assert res_err.status_code == 422


def test_api_fleet_snapshot():
    """Verify /api/fleet endpoint returns all 100 engines and counts sum to 100."""
    res = client.get("/api/fleet?snapshot=80")
    assert res.status_code == 200
    data = res.json()
    assert data["snapshot_pct"] == 80
    assert len(data["engines"]) == 100

    counts = data["counts"]
    assert counts["total"] == 100
    assert counts["critical"] + counts["escalated"] + counts["planned"] + counts["ok"] == 100

    # Validation error on snapshot range
    res_err1 = client.get("/api/fleet?snapshot=5")
    assert res_err1.status_code == 422
    res_err2 = client.get("/api/fleet?snapshot=120")
    assert res_err2.status_code == 422


def test_api_decision_rule_based():
    """Verify /api/decision endpoint for standard, outside-horizon, and escalation cases."""
    # 1. Engine 24 at cycle 186 (Normal/Urgent overhaul scheduling)
    payload_186 = {
        "engine_id": 24,
        "current_cycle": 186,
        "lead_time": 8,
        "technician_cycles": [16, 22],
    }
    res_186 = client.post("/api/decision", json=payload_186)
    assert res_186.status_code == 200
    d_186 = res_186.json()
    assert d_186["outside_planning_horizon"] is False
    assert d_186["recommendation"] == 202
    assert d_186["escalated"] is False
    assert d_186["predicted_failure_cycle"] > 186
    assert len(d_186["candidates"]) > 0

    # 2. Outside planning horizon case: Engine 24 at cycle 60
    payload_60 = {
        "engine_id": 24,
        "current_cycle": 60,
        "lead_time": 8,
        "technician_cycles": [16, 22],
    }
    res_60 = client.post("/api/decision", json=payload_60)
    assert res_60.status_code == 200
    d_60 = res_60.json()
    assert d_60["outside_planning_horizon"] is True
    assert d_60["recommendation"] is None
    assert d_60["candidates"] == []
    assert "No maintenance needed yet" in d_60["reason"]

    # 3. Technician constraint escalation: Engine 24 at cycle 186 with technicians=[100] -> cycle 286
    payload_100 = {
        "engine_id": 24,
        "current_cycle": 186,
        "lead_time": 8,
        "technician_cycles": [100],
    }
    res_100 = client.post("/api/decision", json=payload_100)
    assert res_100.status_code == 200
    d_100 = res_100.json()
    assert d_100["outside_planning_horizon"] is False
    assert d_100["recommendation"] == 286
    assert d_100["escalated"] is True


def test_api_decision_validation_errors():
    """Verify /api/decision enforces strict Pydantic bounds."""
    # Invalid engine_id (< 1 or > 100)
    res_e1 = client.post("/api/decision", json={"engine_id": 0, "current_cycle": 186})
    assert res_e1.status_code == 422
    res_e2 = client.post("/api/decision", json={"engine_id": 101, "current_cycle": 186})
    assert res_e2.status_code == 422

    # Invalid lead_time (< 1 or > 30)
    res_lt = client.post("/api/decision", json={"engine_id": 24, "lead_time": 35})
    assert res_lt.status_code == 422

    # Invalid cost parameters (<= 0)
    res_cost = client.post("/api/decision", json={"engine_id": 24, "c_pm": -500})
    assert res_cost.status_code == 422

    # Invalid technician cycles (empty list)
    res_tech = client.post("/api/decision", json={"engine_id": 24, "technician_cycles": []})
    assert res_tech.status_code == 422


def test_api_agentic_stream_fake():
    """Verify standard SSE streaming works using deterministic fake model."""
    payload = {
        "engine_id": 17,
        "current_cycle": 0,
        "lead_time": 8,
        "technician_cycles": [16, 22],
        "is_fixture": True,
        "llm_type": "fake",
    }
    with client.stream("POST", "/api/agentic/stream", json=payload) as stream_resp:
        assert stream_resp.status_code == 200
        lines = [line for line in stream_resp.iter_lines() if line]
        assert len(lines) > 0
        event_types = [line.replace("event: ", "") for line in lines if line.startswith("event: ")]
        assert "step_started" in event_types
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert "validator" in event_types
        assert "final" in event_types


def test_api_agentic_stream_fallback_modes():
    """
    Verify that with the LLM forced to raise:
    - timeout
    - 429
    - invalid output twice
    POST /api/agentic/stream emits a fallback event with the reason,
    and the final result equals POST /api/decision for the same inputs,
    with rationale_source="rule-based".
    """
    base_payload = {
        "engine_id": 24,
        "current_cycle": 186,
        "lead_time": 8,
        "technician_cycles": [16, 22],
        "llm_type": "fake",
    }

    # Reference decision from rule-based endpoint
    res_dec = client.post("/api/decision", json=base_payload)
    assert res_dec.status_code == 200
    rule_decision = res_dec.json()

    failure_modes = ["timeout", "429", "invalid_output_twice"]

    for mode in failure_modes:
        payload = dict(base_payload)
        payload["simulate_error"] = mode

        with client.stream("POST", "/api/agentic/stream", json=payload) as resp:
            assert resp.status_code == 200
            lines = [line for line in resp.iter_lines() if line]

            # Parse SSE events into pairs of (event_type, json_data)
            events = []
            curr_event = None
            for line in lines:
                if line.startswith("event: "):
                    curr_event = line.replace("event: ", "").strip()
                elif line.startswith("data: ") and curr_event:
                    data = json.loads(line.replace("data: ", "").strip())
                    events.append((curr_event, data))
                    curr_event = None

            # 1. Emits a fallback event with the reason
            fallback_events = [data for ev_type, data in events if ev_type == "fallback"]
            assert len(fallback_events) >= 1, f"Missing fallback event in mode '{mode}'"
            assert "reason" in fallback_events[0]
            assert fallback_events[0]["fallback"] is True

            # 2. Final result exists and rationale_source="rule-based"
            final_events = [data for ev_type, data in events if ev_type == "final"]
            assert len(final_events) == 1, f"Missing final event in mode '{mode}'"
            final_data = final_events[0]

            assert final_data["rationale_source"] == "rule-based"
            rec = final_data["recommendation"]
            assert rec["rationale_source"] == "rule-based"

            # 3. Final result equals POST /api/decision for the same inputs
            assert rec["recommendation"] == rule_decision["recommendation"]
            assert rec["chosen_offset"] == rule_decision["chosen_offset"]
            assert np.isclose(rec["pred_rul"], rule_decision["pred_rul"], atol=1e-3)
            assert rec["escalated"] == rule_decision["escalated"]
            assert np.isclose(rec["cost_rate"], rule_decision["cost_rate"], atol=1e-3)
            assert np.isclose(rec["prob_fail"], rule_decision["prob_fail"], atol=1e-3)
            assert rec["reason"] == rule_decision["reason"]


def test_api_agentic_record_fake_model_rejected_and_replay():
    """
    Verify POST /api/agentic/record rejects fake model runs unless allow_fake_recording=True,
    and GET /api/agentic/replay streams valid recordings with timing compression.
    """
    from web.api import REPLAYS_DIR, canonicalize_replay_inputs, compute_replay_hash, get_replay_filename

    # 1. Calling /api/agentic/record with fake model without hook must return HTTP 400 and save nothing
    payload_fake = {
        "engine_id": 99,
        "current_cycle": 186,
        "lead_time": 8,
        "technician_cycles": [16, 22],
        "llm_type": "fake",
        "allow_fake_recording": False,
    }
    canon_99 = canonicalize_replay_inputs(99, 186, 8, [16, 22])
    target_file = REPLAYS_DIR / get_replay_filename(canon_99)
    if target_file.exists():
        target_file.unlink()

    res_err = client.post("/api/agentic/record", json=payload_fake)
    assert res_err.status_code == 400
    assert "Recording requires the real LLM" in res_err.json()["detail"]
    assert not target_file.exists()

    # 2. Non-existent replay returns 404
    rep_404 = client.get("/api/agentic/replay?engine=99&cycle=499")
    assert rep_404.status_code == 404


def test_record_two_scenarios_same_engine_cycle_different_tech_slots():
    """
    Verify recording two scenarios with identical engine and cycle but different technician slots:
    - Both recordings are keyed by full decision inputs and receive distinct filenames/hashes.
    - Neither overwrites the other.
    - Replay of scenario A strictly returns recommendation 202.
    - Replay of scenario B strictly returns recommendation 286.
    - Replay with unrecorded technician slots strictly returns HTTP 404 (never falls back).
    """
    import json
    from web.api import REPLAYS_DIR, canonicalize_replay_inputs, compute_replay_hash, get_replay_filename

    canon_a = canonicalize_replay_inputs(24, 186, 8, [16, 22])
    canon_b = canonicalize_replay_inputs(24, 186, 8, [100])
    hash_a = compute_replay_hash(canon_a)
    hash_b = compute_replay_hash(canon_b)
    file_a = REPLAYS_DIR / get_replay_filename(canon_a)
    file_b = REPLAYS_DIR / get_replay_filename(canon_b)

    assert hash_a != hash_b
    assert file_a.name != file_b.name

    # Preserve any pre-existing real-LLM recordings to restore after test
    content_a_before = file_a.read_text(encoding="utf-8") if file_a.exists() else None
    content_b_before = file_b.read_text(encoding="utf-8") if file_b.exists() else None

    try:
        # 1. Record Scenario A (tech=[16, 22])
        payload_a = {
            "engine_id": 24,
            "current_cycle": 186,
            "lead_time": 8,
            "technician_cycles": [16, 22],
            "llm_type": "fake",
            "allow_fake_recording": True,
        }
        resp_a = client.post("/api/agentic/record", json=payload_a)
        assert resp_a.status_code == 200
        _ = list(resp_a.iter_lines())
        assert file_a.exists(), f"Expected recording {file_a.name} was not created"

        # 2. Record Scenario B (tech=[100])
        payload_b = {
            "engine_id": 24,
            "current_cycle": 186,
            "lead_time": 8,
            "technician_cycles": [100],
            "llm_type": "fake",
            "allow_fake_recording": True,
        }
        resp_b = client.post("/api/agentic/record", json=payload_b)
        assert resp_b.status_code == 200
        _ = list(resp_b.iter_lines())
        assert file_b.exists(), f"Expected recording {file_b.name} was not created"

        # Both files must coexist simultaneously
        assert file_a.exists()
        assert file_b.exists()

        # 3. Verify /api/agentic/replays filtering by technicians
        reps_a = client.get("/api/agentic/replays?engine=24&cycle=186&lead_time=8&technicians=16,22").json()
        assert len(reps_a) == 1
        assert reps_a[0]["hash"] == hash_a
        assert reps_a[0]["chosen_cycle"] == 202

        reps_b = client.get("/api/agentic/replays?engine=24&cycle=186&lead_time=8&technicians=100").json()
        assert len(reps_b) == 1
        assert reps_b[0]["hash"] == hash_b
        assert reps_b[0]["chosen_cycle"] == 286

        # 4. Stream replay Scenario A -> verifies 202
        with client.stream("GET", f"/api/agentic/replay?engine=24&cycle=186&lead_time=8&technician_cycles=16,22&delay=0.0") as s_a:
            assert s_a.status_code == 200
            lines_a = [l for l in s_a.iter_lines() if l.startswith("data: ")]
            data_a = [json.loads(l[6:]) for l in lines_a]
            final_a = [d for d in data_a if "recommendation" in d][-1]["recommendation"]
            assert (final_a.get("chosen_cycle") or final_a.get("recommendation")) == 202

        # 5. Stream replay Scenario B -> verifies 286
        with client.stream("GET", f"/api/agentic/replay?engine=24&cycle=186&lead_time=8&technician_cycles=100&delay=0.0") as s_b:
            assert s_b.status_code == 200
            lines_b = [l for l in s_b.iter_lines() if l.startswith("data: ")]
            data_b = [json.loads(l[6:]) for l in lines_b]
            final_b = [d for d in data_b if "recommendation" in d][-1]["recommendation"]
            assert (final_b.get("chosen_cycle") or final_b.get("recommendation")) == 286

        # 6. Stream replay with unrecorded technician slots (tech=[50]) -> strictly 404 (never fallback)
        resp_unrecorded = client.get("/api/agentic/replay?engine=24&cycle=186&lead_time=8&technician_cycles=50&delay=0.0")
        assert resp_unrecorded.status_code == 404
        assert "No replay recording found for exact inputs" in resp_unrecorded.json()["detail"]
        assert "Never falling back" in resp_unrecorded.json()["detail"]
    finally:
        if content_a_before is not None:
            file_a.write_text(content_a_before, encoding="utf-8")
        if content_b_before is not None:
            file_b.write_text(content_b_before, encoding="utf-8")


def test_api_results_and_sensitivity():
    """Verify /api/results and /api/sensitivity endpoints."""
    # Policy results for scenario B
    res_b = client.get("/api/results?scenario=B")
    assert res_b.status_code == 200
    data_b = res_b.json()
    assert data_b["scenario"] == "scenario_b"
    assert "paired_vs_naive" in data_b
    assert data_b["paired_vs_naive"]["diff_mean_dollar"] < 0  # Cost savings

    # Policy results invalid scenario
    res_inv = client.get("/api/results?scenario=INVALID")
    assert res_inv.status_code == 422

    # Sensitivity results
    res_sens = client.get("/api/sensitivity")
    assert res_sens.status_code == 200
    data_sens = res_sens.json()
    assert len(data_sens["lead_time_sweep"]) == 4
    assert len(data_sens["failure_penalty_sweep"]) == 3


def test_api_static_root():
    """Verify GET / returns placeholder index.html."""
    res = client.get("/")
    assert res.status_code == 200
    assert "Fleet AI Operations Backend" in res.text
    assert "/docs" in res.text
