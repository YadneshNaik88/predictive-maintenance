"""
scratch/record_demos.py

Pre-records multi-agent operational executions for the canonical demo scenarios
using the live Groq LLM backend so that offline and resilient replays exist.

Demonstrates:
- Scenario 1 (e017_fixture): Section 14 E-017 Benchmark Fixture -> Records to 17_0_<hash>.json
- Scenario 2 (e024_c060): Engine 24 @ cycle 60 -> Outside planning horizon (no LLM, no recording)
- Scenario 3 (e024_c186): Engine 24 @ cycle 186, lead=8, tech=[16, 22] -> Records to 24_186_<hashA>.json
- Scenario 4 (e024_tech100): Engine 24 @ cycle 186, tech=[100] -> Escalation to cycle 286 -> Records to 24_186_<hashB>.json
- Scenario 5 (e024_slow_part): Engine 24 @ cycle 186, lead=20, tech=[16, 22] -> Escalation to cycle 208 -> Records to 24_186_<hashC>.json

Rule enforcement:
- Saves recordings ONLY when using the real LLM (not fake model) and when execution succeeds without fallback.
- Recordings are keyed by full decision inputs (engine, cycle, lead_time, sorted tech_cycles, costs) using distinct hashes.
"""

import os
import sys
import json
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(override=False)

from fastapi.testclient import TestClient
from web.api import (
    app,
    REPLAYS_DIR,
    canonicalize_replay_inputs,
    compute_replay_hash,
    get_replay_filename,
)


SCENARIOS = [
    {
        "id": "e017_fixture",
        "name": "Section 14 E-017 Benchmark Fixture",
        "payload": {
            "engine_id": 17,
            "current_cycle": 0,
            "lead_time": 8,
            "technician_cycles": [16, 22],
            "llm_type": "groq",
            "is_fixture": True,
        },
    },
    {
        "id": "e024_c060",
        "name": "Engine #24 at Cycle 60 (Outside Planning Horizon)",
        "payload": {
            "engine_id": 24,
            "current_cycle": 60,
            "lead_time": 8,
            "technician_cycles": [16, 22],
            "llm_type": "groq",
            "is_fixture": False,
        },
    },
    {
        "id": "e024_c186",
        "name": "Engine #24 at Cycle 186 (Critical/Normal Urgency)",
        "payload": {
            "engine_id": 24,
            "current_cycle": 186,
            "lead_time": 8,
            "technician_cycles": [16, 22],
            "llm_type": "groq",
            "is_fixture": False,
        },
    },
    {
        "id": "e024_tech100",
        "name": "Engine #24 with Technicians=[100] (Shop Escalation)",
        "payload": {
            "engine_id": 24,
            "current_cycle": 186,
            "lead_time": 8,
            "technician_cycles": [100],
            "llm_type": "groq",
            "is_fixture": False,
        },
    },
    {
        "id": "e024_slow_part",
        "name": "Engine #24 Spare Part Too Slow (Lead L=20)",
        "payload": {
            "engine_id": 24,
            "current_cycle": 186,
            "lead_time": 20,
            "technician_cycles": [16, 22],
            "llm_type": "groq",
            "is_fixture": False,
        },
    },
]


def run_recording():
    has_api_key = bool(os.environ.get("GROQ_API_KEY", "").strip())
    model_name = os.environ.get("GROQ_MODEL", "").strip()

    print("=" * 80)
    print("PREDICTIVE MAINTENANCE DEMO SCENARIO RECORDING UTILITY")
    print("=" * 80)
    print(f"Target Directory: {REPLAYS_DIR}")
    print(f"Active Groq Model: {model_name if model_name else '(NOT SET)'}")
    print(f"Groq API Key Configured: {'Yes' if has_api_key else 'No'}")
    print("=" * 80)

    if not has_api_key:
        print("[ERROR] GROQ_API_KEY is not configured in .env.")
        print("Recording requires active real LLM credentials to capture live executions.")
        sys.exit(1)

    client = TestClient(app)
    results = []

    for sc in SCENARIOS:
        sc_id = sc["id"]
        sc_name = sc["name"]
        payload = sc["payload"]

        canon_inp = canonicalize_replay_inputs(
            engine_id=payload["engine_id"],
            current_cycle=payload["current_cycle"],
            lead_time=payload["lead_time"],
            technician_cycles=payload["technician_cycles"],
            is_fixture=payload.get("is_fixture", False),
        )
        h = compute_replay_hash(canon_inp)
        target_fn = get_replay_filename(canon_inp)
        target_path = REPLAYS_DIR / target_fn

        print(f"\n[SCENARIO] {sc_id} : {sc_name}")
        print(f"  Inputs: engine={payload['engine_id']}, cycle={payload['current_cycle']}, "
              f"lead={payload['lead_time']}, tech={payload['technician_cycles']}, fixture={payload.get('is_fixture', False)}")
        print(f"  Target Filename: {target_fn} (hash={h})")

        mtime_before = target_path.stat().st_mtime if target_path.exists() else None

        t0 = time.time()
        fallback_occurred = False
        outside_horizon = False
        last_event_data = {}
        events_count = 0

        try:
            resp = client.post("/api/agentic/record", json=payload)
            elapsed = time.time() - t0

            if resp.status_code != 200:
                print(f"  [HTTP {resp.status_code}] Failed: {resp.text}")
                results.append({
                    "id": sc_id,
                    "name": sc_name,
                    "status": f"HTTP {resp.status_code}",
                    "saved": False,
                    "reason": resp.text,
                })
                continue

            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
                if line.startswith("event: fallback"):
                    fallback_occurred = True
                if line.startswith("data: "):
                    events_count += 1
                    try:
                        parsed = json.loads(line[6:])
                        if isinstance(parsed, dict):
                            if parsed.get("outside_planning_horizon"):
                                outside_horizon = True
                            if "recommendation" in parsed or "reason" in parsed:
                                last_event_data = parsed
                    except Exception:
                        pass

            # Check if target file was newly written or updated
            saved_now = False
            file_meta = {}
            if target_path.exists():
                mtime_after = target_path.stat().st_mtime
                if mtime_before is None or mtime_after > mtime_before:
                    saved_now = True
                    try:
                        with open(target_path, "r", encoding="utf-8") as f:
                            saved_content = json.load(f)
                            rec_meta = saved_content.get("recommendation", {})
                            chosen_cyc = rec_meta.get("chosen_cycle") or rec_meta.get("recommendation")
                            file_meta = {
                                "model": saved_content.get("model"),
                                "timestamp": saved_content.get("timestamp"),
                                "events": len(saved_content.get("events", [])),
                                "chosen_cycle": chosen_cyc,
                            }
                    except Exception:
                        pass

            status_summary = "OK"
            if outside_horizon:
                status_summary = "Outside Planning Horizon (No LLM)"
            elif fallback_occurred:
                status_summary = "Escalation / Fallback Triggered"

            print(f"  Status: {status_summary} | Elapsed: {elapsed:.2f}s | Events Streamed: {events_count}")
            if saved_now:
                print(f"  -> RECORDING SAVED: {target_fn}")
                print(f"     Model: {file_meta.get('model')} | Rec Cycle: {file_meta.get('chosen_cycle')} | Events: {file_meta.get('events')} | File Size: {target_path.stat().st_size} bytes")
            else:
                print(f"  -> NO RECORDING SAVED (saved_now=False; fallback={fallback_occurred}, outside={outside_horizon})")

            results.append({
                "id": sc_id,
                "name": sc_name,
                "target_file": target_fn,
                "saved_now": saved_now,
                "status": status_summary,
                "elapsed": elapsed,
                "file_meta": file_meta,
            })

        except Exception as exc:
            print(f"  [ERROR] {exc}")
            results.append({
                "id": sc_id,
                "name": sc_name,
                "status": f"Error: {exc}",
                "saved_now": False,
            })

    # Summary Table
    print("\n" + "=" * 90)
    print("RECORDING RUN SUMMARY")
    print("=" * 90)
    print(f"{'Scenario ID':<16} {'Saved?':<8} {'Rec Cycle':<12} {'File':<26} {'Status'}")
    print("-" * 90)
    saved_files = []
    for r in results:
        is_saved = "YES" if r.get("saved_now") else "NO"
        fn = r.get("target_file", "-") if r.get("saved_now") else "-"
        chosen = str(r.get("file_meta", {}).get("chosen_cycle", "-")) if r.get("saved_now") else "-"
        st = r.get("status", "")
        print(f"{r['id']:<16} {is_saved:<8} {chosen:<12} {fn:<26} {st}")
        if r.get("saved_now"):
            saved_files.append((fn, r.get("file_meta", {}).get("chosen_cycle"), r.get("file_meta", {}).get("model")))

    print("=" * 90)
    print("Saved Real-LLM Recordings (outputs/demo_replays/):")
    for fn, cyc, mdl in saved_files:
        print(f"  - {fn} -> Recommends Cycle {cyc} (Model: {mdl})")
    print("=" * 90)


if __name__ == "__main__":
    run_recording()
