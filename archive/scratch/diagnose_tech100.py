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
from web.api import app

def main():
    client = TestClient(app)
    payload = {
        "engine_id": 24,
        "current_cycle": 186,
        "technician_cycles": [100],
        "lead_time": 8,
        "llm_type": "groq",
        "is_fixture": False,
        "timeout_seconds": 130.0,
    }
    print("Sending request for e024_tech100...")
    t0 = time.time()
    resp = client.post("/api/agentic/stream", json=payload)
    elapsed = time.time() - t0
    print(f"Response status: {resp.status_code}, elapsed: {elapsed:.2f}s")
    
    event_idx = 0
    current_event_type = None
    for line in resp.iter_lines():
        if not line:
            continue
        line = line if isinstance(line, str) else line.decode("utf-8")
        if line.startswith("event: "):
            current_event_type = line[7:].strip()
        elif line.startswith("data: ") and current_event_type:
            event_idx += 1
            try:
                data = json.loads(line[6:])
            except Exception:
                data = line[6:]
            
            # Format compactly
            if current_event_type == "step_started":
                print(f"[{event_idx:03d}] STEP_STARTED: node={data.get('node')}")
            elif current_event_type == "tool_call":
                print(f"[{event_idx:03d}] TOOL_CALL: node={data.get('node')} tool={data.get('tool')} args={data.get('args')}")
            elif current_event_type == "tool_result":
                res = data.get('result')
                res_str = str(res)[:80] + "..." if len(str(res)) > 80 else str(res)
                print(f"[{event_idx:03d}] TOOL_RESULT: node={data.get('node')} tool={data.get('tool')} enforced_by={data.get('enforced_by')} result={res_str}")
            elif current_event_type == "validator":
                print(f"[{event_idx:03d}] VALIDATOR: status={data.get('status')} proposed={data.get('proposed_cycle')} fallback={data.get('fallback')} reason={data.get('reason')}")
            elif current_event_type == "fallback":
                print(f"[{event_idx:03d}] FALLBACK: reason={data.get('reason')}")
            elif current_event_type == "final":
                rec = data.get("recommendation", {})
                print(f"[{event_idx:03d}] FINAL: rec={rec.get('chosen_cycle')} fallback={rec.get('fallback')} reason={rec.get('reason')}")
            else:
                print(f"[{event_idx:03d}] {current_event_type.upper()}: {data}")

if __name__ == "__main__":
    main()
