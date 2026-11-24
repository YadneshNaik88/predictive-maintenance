"""
web/api.py

FastAPI Local High-Performance Multi-Agent Predictive Maintenance Backend.
Strict validation via Pydantic schemas. Pure-Python business logic backed by src/service.py.
Supports live rule-based scheduling, SSE agentic execution via LangGraph, recording,
replay, fleet overviews, telemetry, benchmark economics, and sensitivity sweeps.

Security Rule: Never log, trace, or return any API key under any circumstance.
"""

import sys
import os
import json
import time
import asyncio
import hashlib
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

from dotenv import load_dotenv
load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query, Path as FPath, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from sse_starlette.sse import EventSourceResponse

from src.service import (
    run_live_decision,
    get_fleet_snapshot,
    get_policy_results,
    get_sensitivity_data,
    get_engine_list,
    get_engine_telemetry,
    E017_FIXTURE,
)
from src.agentic_graph import (
    build_predictive_maintenance_graph,
    AgentSession,
    AgenticState,
    sanitize_key_from_text,
)

REPLAYS_DIR = PROJECT_ROOT / "outputs" / "demo_replays"
REPLAYS_DIR.mkdir(parents=True, exist_ok=True)


def canonicalize_replay_inputs(
    engine_id: int,
    current_cycle: int,
    lead_time: int = 8,
    technician_cycles: Optional[List[int]] = None,
    c_pm: float = 2000.0,
    c_fail: float = 10000.0,
    c_down: float = 100.0,
    c_spare: float = 300.0,
    d_pm: int = 2,
    d_fail: int = 6,
    is_fixture: bool = False,
) -> Dict[str, Any]:
    """Return normalized, canonicalized dictionary of all decision inputs for exact recording keying."""
    if technician_cycles is None:
        technician_cycles = [16, 22]
    tech_sorted = sorted([int(x) for x in technician_cycles])
    return {
        "engine_id": int(engine_id),
        "current_cycle": int(current_cycle),
        "lead_time": int(lead_time),
        "technician_cycles": tech_sorted,
        "c_pm": round(float(c_pm), 2),
        "c_fail": round(float(c_fail), 2),
        "c_down": round(float(c_down), 2),
        "c_spare": round(float(c_spare), 2),
        "d_pm": int(d_pm),
        "d_fail": int(d_fail),
        "is_fixture": bool(is_fixture),
    }


def compute_replay_hash(inputs: Dict[str, Any]) -> str:
    """Generate deterministic 12-char SHA-256 hash across canonical inputs."""
    raw = json.dumps(inputs, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def get_replay_filename(inputs: Dict[str, Any]) -> str:
    """Return filename keyed by engine, cycle, and exact inputs hash."""
    eng = inputs["engine_id"]
    cyc = inputs["current_cycle"]
    h = compute_replay_hash(inputs)
    return f"{eng}_{cyc}_{h}.json"

app = FastAPI(
    title="Fleet Operations AI - Predictive Maintenance Backend",
    description="Local FastAPI backend providing collaborative multi-agent predictive maintenance operations.",
    version="1.0.0",
)

# Enable CORS for local cross-origin prototyping
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# PYDANTIC VALIDATION SCHEMAS
# =============================================================================

class DecisionRequest(BaseModel):
    engine_id: int = Field(default=24, ge=1, le=100, description="Test fleet engine identifier (1-100)")
    current_cycle: Optional[int] = Field(default=None, ge=0, le=500, description="Operating flight cycle (None for max observed)")
    lead_time: int = Field(default=8, ge=1, le=30, description="Spare parts delivery lead time (1-30 cycles)")
    technician_cycles: List[int] = Field(default=[16, 22], description="Available technician capacity cycle offsets")
    c_pm: float = Field(default=2000.0, gt=0, le=100000.0, description="Preventive maintenance overhaul cost")
    c_fail: float = Field(default=10000.0, gt=0, le=1000000.0, description="In-service failure penalty cost")
    c_down: float = Field(default=100.0, ge=0, le=10000.0, description="Flight downtime cost per cycle")
    c_spare: float = Field(default=300.0, ge=0, le=100000.0, description="Spare part acquisition cost")
    d_pm: int = Field(default=2, ge=1, le=20, description="Preventive overhaul duration in cycles")
    d_fail: int = Field(default=6, ge=1, le=50, description="Corrective repair duration in cycles")
    is_fixture: bool = Field(default=False, description="Run canonical Section 14 E-017 test fixture")

    @model_validator(mode="before")
    @classmethod
    def alias_cost_params(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "cost_planned" in data and "c_pm" not in data:
                data["c_pm"] = data["cost_planned"]
            if "cost_unplanned" in data and "c_fail" not in data:
                data["c_fail"] = data["cost_unplanned"]
            if "cost_holding" in data and "c_down" not in data:
                data["c_down"] = data["cost_holding"]
            if "cost_spare" in data and "c_spare" not in data:
                data["c_spare"] = data["cost_spare"]
        return data

    @field_validator("technician_cycles")
    @classmethod
    def validate_tech_cycles(cls, v: List[int]) -> List[int]:
        if not v:
            raise ValueError("technician_cycles must contain at least one capacity slot cycle.")
        for item in v:
            if not isinstance(item, int) or item < 0 or item > 500:
                raise ValueError(f"Technician cycle offset '{item}' is out of valid range (0-500).")
        return v


class AgenticRunRequest(DecisionRequest):
    llm_type: Optional[str] = Field(default=None, description="LLM backend: 'groq' or 'fake' (defaults to groq if configured, else fake)")
    timeout_seconds: float = Field(default=120.0, ge=0.0, le=300.0, description="Maximum execution timeout in seconds")
    simulate_error: Optional[str] = Field(default=None, description="Simulate specific error condition: 'timeout', '429', or 'invalid_output_twice'")
    simulate_429_count: int = Field(default=0, ge=0, le=20, description="Simulate number of 429 rate limit exceptions")
    inject_invalid_cycles: int = Field(default=0, ge=0, le=10, description="Inject invalid cycles to trigger validator rejection and fallback")
    allow_fake_recording: bool = Field(default=False, description="Test hook: allow scripted fake model runs to be recorded")


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/api/health", summary="System Health & Credentials Status")
def get_health() -> Dict[str, Any]:
    """
    Report system health and whether GROQ_API_KEY is configured.
    Strict constraint: NEVER returns or logs the actual API key.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_MODEL", "").strip()
    return {
        "status": "ok",
        "groq_configured": bool(api_key),
        "groq_model": model if model else None,
        "timestamp": time.time(),
    }


@app.get("/api/config", summary="Default Parameters & Demo Scenarios")
def get_config() -> Dict[str, Any]:
    """Return default operational parameters, cost coefficients, and canonical demo scenarios."""
    return {
        "defaults": {
            "lead_time": 8,
            "horizon_W": 60,
            "technician_cycles": [16, 22],
            "cost_params": {
                "c_pm": 2000.0,
                "c_fail": 10000.0,
                "c_down": 100.0,
                "c_spare": 300.0,
                "d_pm": 2,
                "d_fail": 6,
            },
        },
        "scenarios": [
            {
                "id": "e024_c186",
                "name": "Engine #24 at Cycle 186 (Critical/Normal Urgency)",
                "engine_id": 24,
                "cycle": 186,
                "lead_time": 8,
                "technician_cycles": [16, 22],
                "description": "Engine near end-of-life with predicted RUL 19.1 cycles, demonstrating renewal cost rate minimization.",
            },
            {
                "id": "e024_c060",
                "name": "Engine #24 at Cycle 60 (Outside Planning Horizon)",
                "engine_id": 24,
                "cycle": 60,
                "lead_time": 8,
                "technician_cycles": [16, 22],
                "description": "Healthy early-life engine with predicted RUL 123.4 cycles, above the 68-cycle planning horizon.",
            },
            {
                "id": "e024_tech100",
                "name": "Engine #24 with Technicians=[100] (Shop Escalation)",
                "engine_id": 24,
                "cycle": 186,
                "lead_time": 8,
                "technician_cycles": [100],
                "description": "Severe crew constraint: no feasible window within predicted RUL forces escalation to cycle 286.",
            },
            {
                "id": "e017_fixture",
                "name": "Section 14 E-017 Benchmark Fixture",
                "engine_id": 17,
                "cycle": 0,
                "lead_time": 8,
                "technician_cycles": [16, 22],
                "is_fixture": True,
                "description": "Canonical benchmark fixture from section 14 (RUL 28.0, interval [21, 35], chosen cycle 16).",
            },
        ],
    }


@app.get("/api/engines", summary="List All 100 Fleet Test Engines")
def list_engines() -> List[Dict[str, Any]]:
    """List all 100 test engines with cycle bounds and final ground-truth RUL."""
    return get_engine_list()


@app.get("/api/engines/{engine_id}/telemetry", summary="Engine Sensor Telemetry")
def get_telemetry(
    engine_id: int = FPath(..., ge=1, le=100, description="Engine identifier (1-100)"),
    cycle: Optional[int] = Query(default=None, ge=1, le=500, description="Flight cycle cutoff"),
) -> Dict[str, Any]:
    """Retrieve raw multi-sensor telemetry up to a target flight cycle."""
    try:
        return get_engine_telemetry(unit_id=engine_id, cycle=cycle)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@app.get("/api/fleet", summary="Fleet Urgency Overview Snapshot")
def get_fleet(
    snapshot: int = Query(default=80, ge=10, le=100, description="Fleet life percentage snapshot (10-100)"),
    stagger: bool = Query(default=False, description="Desynchronized operational spread"),
) -> Dict[str, Any]:
    """
    Fleet operational health overview.
    Urgency categorization adheres strictly to:
    - Critical: RUL <= 20
    - Planned: 20 < RUL <= 45
    - OK: RUL > 45
    - Escalated: snapshot RUL window cannot be scheduled.
    Counts sum exactly to 100.
    """
    return get_fleet_snapshot(snapshot_pct=snapshot, stagger=stagger)


@app.post("/api/decision", summary="Rule-Based Multi-Agent Maintenance Decision")
def post_decision(req: DecisionRequest) -> Dict[str, Any]:
    """
    Deterministic rule-based collaborative decision pipeline.
    Handles outside-planning-horizon engines gracefully, identifies candidate windows,
    evaluates renewal cost rates, checks technician rosters, and logs escalation if necessary.
    """
    tech_str = ", ".join(str(c) for c in req.technician_cycles)
    res = run_live_decision(
        unit_id=req.engine_id,
        current_cycle=req.current_cycle,
        lead_time=req.lead_time,
        tech_str=tech_str,
        c_pm=req.c_pm,
        c_fail=req.c_fail,
        c_down=req.c_down,
        c_spare=req.c_spare,
        d_pm=req.d_pm,
        d_fail=req.d_fail,
        is_fixture=req.is_fixture,
    )

    cur_c = int(res.get("current_cycle") or 0)
    pred_rul = float(res.get("pred_rul", 0.0))
    fail_cycle = round(cur_c + pred_rul, 1)

    is_outside = bool(res.get("outside_planning_horizon", False))
    rec = res.get("rec")

    if is_outside or rec is None:
        return {
            "engine_id": req.engine_id,
            "current_cycle": cur_c,
            "engine_age": int(res.get("engine_age", cur_c)),
            "max_observed_cycle": int(res.get("max_obs_cycle", cur_c)),
            "pred_rul": pred_rul,
            "lower_rul": float(res.get("lower_rul", 0.0)),
            "upper_rul": float(res.get("upper_rul", 0.0)),
            "true_rul": float(res.get("true_rul", 0.0)),
            "outside_planning_horizon": True,
            "planning_horizon": int(res.get("planning_horizon", req.lead_time + 60)),
            "lead_time": req.lead_time,
            "horizon_W": 60,
            "predicted_failure_cycle": fail_cycle,
            "recommendation": None,
            "chosen_offset": None,
            "escalated": False,
            "reason": (
                f"No maintenance needed yet. Predicted RUL ({pred_rul:.1f} cycles) "
                f"is above the planning horizon ({res.get('planning_horizon', req.lead_time + 60)} cycles = "
                f"lead time {req.lead_time} + window 60). The agents start planning when it drops below this."
            ),
            "candidates": [],
            "cost_rate": None,
            "prob_fail": None,
        }

    chosen_c = int(rec["chosen_cycle"])
    chosen_offset = chosen_c - cur_c

    # Find winning candidate details
    cand_list = rec.get("candidates", [])
    winning_cand = next((c for c in cand_list if c.get("start_cycle") == chosen_c), None)
    cost_rate = float(winning_cand["cost_rate"]) if (winning_cand and winning_cand.get("cost_rate") is not None) else None
    prob_fail = float(winning_cand["prob_fail"]) if (winning_cand and winning_cand.get("prob_fail") is not None) else None

    # Clean candidate list for serialisation
    cleaned_cands = []
    for c in cand_list:
        cleaned_cands.append({
            "start_cycle": int(c["start_cycle"]),
            "offset_s": int(c["offset_s"]),
            "feasible": bool(c["feasible"]),
            "part_ready": bool(c["part_ready"]),
            "part_arrival": int(c.get("part_arrival", cur_c + req.lead_time)),
            "tech_ready": bool(c["tech_ready"]),
            "cost_rate": float(c["cost_rate"]) if c.get("cost_rate") is not None else None,
            "prob_fail": float(c["prob_fail"]) if c.get("prob_fail") is not None else None,
        })

    return {
        "engine_id": req.engine_id,
        "current_cycle": cur_c,
        "engine_age": int(res.get("engine_age", cur_c)),
        "max_observed_cycle": int(res.get("max_obs_cycle", cur_c)),
        "pred_rul": pred_rul,
        "lower_rul": float(res.get("lower_rul", 0.0)),
        "upper_rul": float(res.get("upper_rul", 0.0)),
        "true_rul": float(res.get("true_rul", 0.0)),
        "outside_planning_horizon": False,
        "planning_horizon": int(res.get("planning_horizon", req.lead_time + 60)),
        "lead_time": req.lead_time,
        "horizon_W": 60,
        "predicted_failure_cycle": fail_cycle,
        "recommendation": chosen_c,
        "chosen_offset": chosen_offset,
        "escalated": bool(rec.get("escalated", False)),
        "reason": str(rec.get("reason", "")),
        "candidates": cleaned_cands,
        "cost_rate": cost_rate,
        "prob_fail": prob_fail,
    }


# =============================================================================
# AGENTIC STREAMING & RECORDING
# =============================================================================

async def _agentic_event_generator(
    req: AgenticRunRequest,
    record_mode: bool = False,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Execute LangGraph multi-agent pipeline and stream SSE events.
    Events emitted:
    - step_started: node execution beginning
    - tool_call: tool name and arguments
    - tool_result: tool result and enforcement attribution
    - validator: verification status and guardrail details
    - fallback: emitted on validation failures or LLM exceptions
    - final: structured recommendation, rationale source, and rule-based comparison
    """
    tech_str = ", ".join(str(c) for c in req.technician_cycles)

    # 1. First obtain rule-based baseline decision for comparison
    rule_res = run_live_decision(
        unit_id=req.engine_id,
        current_cycle=req.current_cycle,
        lead_time=req.lead_time,
        tech_str=tech_str,
        c_pm=req.c_pm,
        c_fail=req.c_fail,
        c_down=req.c_down,
        c_spare=req.c_spare,
        d_pm=req.d_pm,
        d_fail=req.d_fail,
        is_fixture=req.is_fixture,
    )

    # Standardized rule-based decision dictionary matching POST /api/decision
    rule_dec = post_decision(DecisionRequest(
        engine_id=req.engine_id,
        current_cycle=req.current_cycle,
        lead_time=req.lead_time,
        technician_cycles=req.technician_cycles,
        c_pm=req.c_pm,
        c_fail=req.c_fail,
        c_down=req.c_down,
        c_spare=req.c_spare,
        d_pm=req.d_pm,
        d_fail=req.d_fail,
        is_fixture=req.is_fixture,
    ))

    is_outside = bool(rule_res.get("outside_planning_horizon", False))
    cur_c = int(rule_res.get("current_cycle") or 0)
    pred_rul = float(rule_res.get("pred_rul", 0.0))

    recorded_events: List[Dict[str, Any]] = []

    def make_event(event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        sanitized_data = json.loads(sanitize_key_from_text(json.dumps(data)))
        ev = {"event": event_type, "data": json.dumps(sanitized_data)}
        if record_mode:
            recorded_events.append({"event": event_type, "data": sanitized_data, "time": time.time()})
        return ev

    # Early exit if outside planning horizon
    if is_outside:
        yield make_event("step_started", {"node": "supervisor", "status": "outside_planning_horizon"})
        final_payload = {
            "outside_planning_horizon": True,
            "engine_id": req.engine_id,
            "current_cycle": cur_c,
            "pred_rul": pred_rul,
            "planning_horizon": int(rule_res.get("planning_horizon", req.lead_time + 60)),
            "reason": (
                f"No maintenance needed yet. Predicted RUL ({pred_rul:.1f} cycles) "
                f"is above the planning horizon ({rule_res.get('planning_horizon', req.lead_time + 60)} cycles). "
                f"The agents start planning when it drops below this."
            ),
            "recommendation": None,
            "rationale_source": "rule-based",
            "enforced_by_per_step": {},
            "rule_based_comparison": {"agreed": True, "outside_planning_horizon": True},
        }
        yield make_event("final", final_payload)
        return

    inject_invalid = 3 if (req.simulate_error == "invalid_output_twice" or req.inject_invalid_cycles == 2) else req.inject_invalid_cycles
    sim_429 = req.simulate_429_count

    # Resolve LLM type
    has_creds = bool(os.environ.get("GROQ_API_KEY", "").strip() and os.environ.get("GROQ_MODEL", "").strip())
    resolved_llm = req.llm_type
    if resolved_llm is None:
        resolved_llm = "groq" if has_creds else "fake"
    elif resolved_llm == "groq" and not has_creds:
        resolved_llm = "fake"

    session = AgentSession(spare_lead_time=req.lead_time, preventive_duration=req.d_pm, horizon_W=60)
    if req.is_fixture:
        session.set_fixture(17, 0, 28.0, 21.0, 35.0)

    fallback_triggered = False
    fallback_reason: Optional[str] = None

    try:
        # Error simulation hooks for testing resilience
        if req.simulate_error == "timeout" or req.timeout_seconds <= 0.05:
            raise TimeoutError("Execution timeout: LLM call exceeded 120s limit.")
        if req.simulate_error == "429":
            raise RuntimeError("429 Too Many Requests: Rate limit reached [simulated]")

        app_graph = build_predictive_maintenance_graph(
            session=session,
            llm_type=resolved_llm,
            simulate_429_count=sim_429,
            inject_invalid_cycles=inject_invalid,
        )

        initial_state: AgenticState = {
            "engine_id": int(req.engine_id),
            "current_cycle": cur_c,
            "inputs": {
                "lead_time": int(req.lead_time),
                "technician_cycles": req.technician_cycles,
                "cost_params": {
                    "c_pm": req.c_pm,
                    "c_fail": req.c_fail,
                    "c_down": req.c_down,
                    "c_part": req.c_spare,
                },
                "age": 120 if req.is_fixture else cur_c,
            },
            "prognosis": None,
            "feasible_windows": None,
            "candidate_windows": None,
            "part_arrival_cycle": None,
            "risk_profile": None,
            "cost_table": None,
            "proposed_cycle": None,
            "best_cost_rate": None,
            "escalated": False,
            "retries": 0,
            "messages": [],
            "trace": [],
            "validated": False,
            "fallback": False,
            "fallback_reason": None,
            "validation_rejected": False,
            "validation_status": None,
            "reservations_done": False,
            "supervisor_next_node": None,
            "rationale_source": None,
            "start_time": time.time(),
            "final_recommendation": None,
        }

        seen_trace_idx = 0
        final_state: Optional[Dict[str, Any]] = None
        enforced_by_map: Dict[str, str] = {}

        # Stream LangGraph chunks with timeout
        stream_iter = app_graph.astream(initial_state)
        start_t = time.time()

        while True:
            elapsed = time.time() - start_t
            if elapsed > req.timeout_seconds:
                raise asyncio.TimeoutError(f"Graph execution exceeded {req.timeout_seconds}s timeout.")

            try:
                chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=max(1.0, req.timeout_seconds - elapsed))
            except StopAsyncIteration:
                break

            for node_name, node_output in chunk.items():
                yield make_event("step_started", {"node": node_name, "timestamp": time.time()})

                if isinstance(node_output, dict):
                    # Inspect trace updates emitted by this node
                    trace_list = node_output.get("trace", [])
                    new_traces = trace_list[seen_trace_idx:]
                    seen_trace_idx = len(trace_list)

                    for t_entry in new_traces:
                        node_t = t_entry.get("node", node_name)
                        if "tool" in t_entry:
                            tool_name = t_entry["tool"]
                            enforce_attr = t_entry.get("enforced_by", "agent")
                            enforced_by_map[tool_name] = enforce_attr

                            yield make_event("tool_call", {
                                "node": node_t,
                                "tool": tool_name,
                                "args": t_entry.get("args", {}),
                            })
                            yield make_event("tool_result", {
                                "node": node_t,
                                "tool": tool_name,
                                "result": t_entry.get("result", {}),
                                "enforced_by": enforce_attr,
                            })

                        if node_t == "validator":
                            yield make_event("validator", {
                                "status": t_entry.get("validation"),
                                "proposed_cycle": t_entry.get("proposed_cycle"),
                                "reason": t_entry.get("reason"),
                                "fallback": bool(t_entry.get("fallback", False)),
                            })
                            if t_entry.get("fallback"):
                                fallback_triggered = True
                                fallback_reason = t_entry.get("reason", "Validator max retries exceeded.")
                                yield make_event("fallback", {
                                    "fallback": True,
                                    "reason": fallback_reason,
                                })

                        if node_t == "escalation":
                            yield make_event("validator", {
                                "status": "ESCALATION_TRIGGERED",
                                "chosen_cycle": t_entry.get("chosen_cycle"),
                                "reason": t_entry.get("reason"),
                            })

                    if "final_recommendation" in node_output and node_output["final_recommendation"]:
                        final_state = node_output

        # Final recommendation assembly
        rule_rec = rule_res.get("rec") or {}
        rule_chosen = rule_rec.get("chosen_cycle")

        if final_state and final_state.get("final_recommendation"):
            rec_data = final_state["final_recommendation"]
            if rec_data.get("fallback") or fallback_triggered:
                fallback_triggered = True
                fb_reason = rec_data.get("fallback_reason") or fallback_reason or "Validator rejected proposal twice."
                # When fallback occurs, emit fallback event if not already emitted
                if not any(e.get("event") == "fallback" for e in recorded_events):
                    yield make_event("fallback", {"fallback": True, "reason": fb_reason})

                fallback_rec = dict(rule_dec)
                fallback_rec["fallback"] = True
                fallback_rec["fallback_reason"] = fb_reason
                fallback_rec["rationale_source"] = "rule-based"
                fallback_rec["chosen_cycle"] = rule_dec["recommendation"]
                rec_data = fallback_rec
                rat_source = "rule-based"
            else:
                rat_source = final_state.get("rationale_source", "template")

            graph_chosen = rec_data.get("chosen_cycle") or rec_data.get("recommendation")
            comp_result = {
                "rule_based_chosen_cycle": rule_chosen,
                "graph_chosen_cycle": graph_chosen,
                "agreed": (graph_chosen == rule_chosen),
                "fallback_triggered": fallback_triggered,
            }

            yield make_event("final", {
                "recommendation": rec_data,
                "rationale_source": rat_source,
                "enforced_by_per_step": enforced_by_map,
                "rule_based_comparison": comp_result,
            })
        else:
            # Fallback to rule-based result if report was somehow omitted
            fallback_triggered = True
            fallback_reason = "Incomplete graph execution: defaulting to deterministic coordinator."
            yield make_event("fallback", {
                "fallback": True,
                "reason": fallback_reason,
            })
            fallback_rec = dict(rule_dec)
            fallback_rec["fallback"] = True
            fallback_rec["fallback_reason"] = fallback_reason
            fallback_rec["rationale_source"] = "rule-based"
            fallback_rec["chosen_cycle"] = rule_dec["recommendation"]

            yield make_event("final", {
                "recommendation": fallback_rec,
                "rationale_source": "rule-based",
                "enforced_by_per_step": enforced_by_map,
                "rule_based_comparison": {"agreed": True, "fallback": True},
            })

    except Exception as exc:
        fallback_triggered = True
        err_msg = sanitize_key_from_text(str(exc))
        yield make_event("fallback", {
            "fallback": True,
            "reason": f"Execution error: {err_msg}. Reverting to rule-based decision.",
        })

        fallback_rec = dict(rule_dec)
        fallback_rec["fallback"] = True
        fallback_rec["fallback_reason"] = f"Execution error: {err_msg}"
        fallback_rec["rationale_source"] = "rule-based"
        fallback_rec["chosen_cycle"] = rule_dec["recommendation"]

        yield make_event("final", {
            "recommendation": fallback_rec,
            "rationale_source": "rule-based",
            "enforced_by_per_step": {"fallback": "graph_error"},
            "rule_based_comparison": {"agreed": True, "fallback": True},
        })

    # Save replay file when in recording mode: ONLY when run succeeded without fallback
    can_save = (resolved_llm == "groq" and has_creds) or req.allow_fake_recording
    if record_mode and (not fallback_triggered) and can_save and recorded_events:
        canon_inp = canonicalize_replay_inputs(
            engine_id=req.engine_id,
            current_cycle=cur_c,
            lead_time=req.lead_time,
            technician_cycles=req.technician_cycles,
            c_pm=req.c_pm,
            c_fail=req.c_fail,
            c_down=req.c_down,
            c_spare=req.c_spare,
            d_pm=req.d_pm,
            d_fail=req.d_fail,
            is_fixture=req.is_fixture,
        )
        h = compute_replay_hash(canon_inp)
        save_file = REPLAYS_DIR / get_replay_filename(canon_inp)

        final_rec = rec_data if (final_state and final_state.get("final_recommendation")) else {}
        recording_payload = {
            "model": os.environ.get("GROQ_MODEL", "groq") if resolved_llm == "groq" else "fake-predictive-maintenance-chat",
            "timestamp": time.time(),
            "engine_id": req.engine_id,
            "current_cycle": cur_c,
            "inputs": canon_inp,
            "hash": h,
            "recommendation": final_rec,
            "events": recorded_events,
        }
        try:
            with open(save_file, "w", encoding="utf-8") as f:
                json.dump(recording_payload, f, indent=2)
        except Exception:
            pass


@app.post("/api/agentic/stream", summary="Stream LangGraph Execution via Server-Sent Events (SSE)")
async def stream_agentic(req: AgenticRunRequest) -> EventSourceResponse:
    """Run LangGraph multi-agent pipeline and stream execution steps, tool calls, and final decision."""
    return EventSourceResponse(_agentic_event_generator(req, record_mode=False))


@app.post("/api/agentic/record", summary="Run, Stream, and Save Replay Recording")
async def record_agentic(req: AgenticRunRequest) -> EventSourceResponse:
    """
    Run LangGraph pipeline, stream SSE events, and save recording.
    Keyed by every decision input: engine_id, current_cycle, lead_time, sorted technician_cycles, and cost settings.
    Saves ONLY when using the real LLM (Groq) without fallback (or when allow_fake_recording=True in tests).
    If fake model is passed without test hook or active credentials are missing, returns HTTP 400.
    """
    has_creds = bool(os.environ.get("GROQ_API_KEY", "").strip() and os.environ.get("GROQ_MODEL", "").strip())
    resolved_llm = req.llm_type if req.llm_type else ("groq" if has_creds else "fake")

    if not req.allow_fake_recording:
        if resolved_llm == "fake" or not has_creds:
            raise HTTPException(
                status_code=400,
                detail="Recording requires the real LLM (Groq) with active credentials. Fake model cannot be recorded.",
            )

    return EventSourceResponse(_agentic_event_generator(req, record_mode=True))


@app.get("/api/agentic/replays", summary="List Available Saved Agentic Recordings")
def list_agentic_replays(
    engine: Optional[int] = Query(default=None, ge=1, le=100, description="Optional engine filter"),
    cycle: Optional[int] = Query(default=None, ge=0, le=500, description="Optional cycle filter"),
    lead_time: Optional[int] = Query(default=None, ge=1, le=30, description="Optional lead time filter"),
    technicians: Optional[str] = Query(default=None, description="Comma-separated technician cycles, e.g. '16,22'"),
    hash: Optional[str] = Query(default=None, description="Optional hash filter"),
) -> List[Dict[str, Any]]:
    """
    Return list of existing recordings from outputs/demo_replays/*.json.
    Each item exposes full decision inputs, canonical hash, recommendation, and filename.
    Supports optional exact filtering by inputs or hash.
    """
    if hasattr(engine, "default"): engine = None
    if hasattr(cycle, "default"): cycle = None
    if hasattr(lead_time, "default"): lead_time = None
    if hasattr(technicians, "default"): technicians = None
    if hasattr(hash, "default"): hash = None

    if not REPLAYS_DIR.exists():
        return []
    records = []
    for p in sorted(REPLAYS_DIR.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                content = json.load(f)
            inp = content.get("inputs", {})
            rec = content.get("recommendation", {})
            eng_val = content.get("engine_id", inp.get("engine_id"))
            cyc_val = content.get("current_cycle", inp.get("current_cycle"))
            h_val = content.get("hash")
            if not h_val and inp:
                h_val = compute_replay_hash(inp)

            item = {
                "filename": p.name,
                "engine_id": eng_val,
                "current_cycle": cyc_val,
                "inputs": inp,
                "hash": h_val,
                "recommendation": rec,
                "chosen_cycle": rec.get("chosen_cycle") or rec.get("recommendation"),
                "model": content.get("model"),
                "timestamp": content.get("timestamp"),
            }

            # Optional exact filtering
            if hash and item.get("hash") != hash:
                continue
            if engine is not None and item.get("engine_id") != engine:
                continue
            if cycle is not None and item.get("current_cycle") != cycle:
                continue
            if lead_time is not None and inp.get("lead_time") != lead_time:
                continue
            if technicians is not None:
                try:
                    target_tech = sorted([int(x.strip()) for x in technicians.split(",") if x.strip()])
                    if inp.get("technician_cycles") != target_tech:
                        continue
                except Exception:
                    pass

            records.append(item)
        except Exception:
            continue
    return records


@app.get("/api/agentic/replay", summary="Replay a Saved Multi-Agent Execution")
async def replay_agentic(
    engine: Optional[int] = Query(default=None, ge=1, le=100, description="Engine identifier"),
    cycle: Optional[int] = Query(default=None, ge=0, le=500, description="Operating flight cycle"),
    lead_time: int = Query(default=8, ge=1, le=30, description="Spare parts delivery lead time"),
    technician_cycles: Optional[str] = Query(default=None, description="Comma-separated technician cycles, e.g. '16,22'"),
    c_pm: float = Query(default=2000.0, description="Preventive overhaul cost"),
    c_fail: float = Query(default=10000.0, description="Failure penalty cost"),
    c_down: float = Query(default=100.0, description="Downtime cost per cycle"),
    c_spare: float = Query(default=300.0, description="Spare acquisition cost"),
    d_pm: int = Query(default=2, description="Preventive overhaul duration"),
    d_fail: int = Query(default=6, description="Failure repair duration"),
    is_fixture: bool = Query(default=False, description="Canonical fixture flag"),
    hash: Optional[str] = Query(default=None, description="Direct input hash lookup"),
    delay: float = Query(default=1.0, ge=0.0, le=5.0, description="Delay between replayed steps in seconds (compressed)"),
) -> EventSourceResponse:
    """
    Stream a previously saved agentic run from outputs/demo_replays/*.json.
    Strictly verifies matching full decision inputs (or direct hash).
    Never falls back to a recording with different inputs.
    Emits events with replay=true and step timing compressed to about 1 s per step.
    """
    if hasattr(engine, "default"): engine = None
    if hasattr(cycle, "default"): cycle = None
    if hasattr(lead_time, "default"): lead_time = 8
    if hasattr(technician_cycles, "default"): technician_cycles = None
    if hasattr(hash, "default"): hash = None
    if hasattr(delay, "default"): delay = 1.0

    target_file: Optional[Path] = None

    # 1. Lookup by direct hash
    if hash:
        candidates = list(REPLAYS_DIR.glob(f"*_{hash}.json"))
        if candidates:
            target_file = candidates[0]

    # 2. Lookup by exact canonical inputs
    if not target_file and engine is not None and cycle is not None:
        tech_list = [int(x.strip()) for x in technician_cycles.split(",") if x.strip()] if technician_cycles else [16, 22]
        canon_inp = canonicalize_replay_inputs(
            engine_id=engine,
            current_cycle=cycle,
            lead_time=lead_time,
            technician_cycles=tech_list,
            c_pm=c_pm,
            c_fail=c_fail,
            c_down=c_down,
            c_spare=c_spare,
            d_pm=d_pm,
            d_fail=d_fail,
            is_fixture=is_fixture,
        )
        h = compute_replay_hash(canon_inp)
        exact_file = REPLAYS_DIR / get_replay_filename(canon_inp)
        if exact_file.exists():
            target_file = exact_file
        else:
            matches = list(REPLAYS_DIR.glob(f"*_{h}.json"))
            if matches:
                target_file = matches[0]

    if not target_file or not target_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No replay recording found for exact inputs (engine={engine}, cycle={cycle}, "
                f"lead={lead_time}, technicians={technician_cycles}, hash={hash}). "
                f"Never falling back to different inputs. Run POST /api/agentic/record first."
            ),
        )

    with open(target_file, "r", encoding="utf-8") as f:
        file_content = json.load(f)

    if isinstance(file_content, dict) and "events" in file_content:
        events_data = file_content["events"]
    else:
        events_data = file_content

    async def replay_generator() -> AsyncGenerator[Dict[str, Any], None]:
        for item in events_data:
            ev_type = item.get("event", "message")
            ev_data = item.get("data", {})
            if isinstance(ev_data, dict):
                ev_data["replay"] = True
            elif isinstance(ev_data, str):
                try:
                    parsed = json.loads(ev_data)
                    parsed["replay"] = True
                    ev_data = parsed
                except Exception:
                    pass

            yield {
                "event": ev_type,
                "data": json.dumps(ev_data),
            }
            if delay > 0:
                await asyncio.sleep(delay)

    return EventSourceResponse(replay_generator())


# =============================================================================
# BENCHMARK RESULTS & SENSITIVITY
# =============================================================================

@app.get("/api/results", summary="Policy Economics Benchmark Results")
def get_results(
    scenario: str = Query(default="B", description="Capacity scenario: 'A', 'B', or 'C'"),
) -> Dict[str, Any]:
    """
    Retrieve benchmark economics for Scenario A, B, or C from outputs/results_final.json.
    All cost differences and percentage savings are computed dynamically from data, never typed.
    """
    norm_s = str(scenario).strip().lower()
    if norm_s not in ["a", "b", "c", "scenario_a", "scenario_b", "scenario_c"]:
        raise HTTPException(
            status_code=422,
            detail=f"Scenario '{scenario}' is invalid. Allowed: 'A', 'B', 'C'."
        )
    try:
        return get_policy_results(scenario=scenario)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/api/sensitivity", summary="Phase 7 Sensitivity Sweeps")
def get_sensitivity() -> Dict[str, Any]:
    """
    Retrieve Phase 7 sensitivity analysis results (lead times swept 4..16, failure penalties 10k..40k).
    All cost differences and savings % are computed dynamically from phase7_results.json, never typed.
    """
    return get_sensitivity_data()


# =============================================================================
# STATIC ASSETS & ROOT PLACEHOLDER
# =============================================================================

STATIC_DIR = PROJECT_ROOT / "web" / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", include_in_schema=False)
def get_root():
    """Serve the static landing page."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"message": "Predictive Maintenance Operations API. Visit /docs for Swagger documentation."})
