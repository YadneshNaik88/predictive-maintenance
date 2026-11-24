"""
tests/test_web_smoke.py

Automated Playwright smoke test suite for the Fleet AI Operations frontend.
Validates each of the 6 operations sections, accessibility headers, domain tooltips,
simulation demo banner, and captures full-page visual screenshots:
  - start_here.png
  - fleet_console.png
  - decision_console.png
  - policy_comparison.png
  - sensitivity.png
  - how_it_works.png
"""

import sys
import time
import socket
import threading
import urllib.request
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.api import app
import uvicorn

SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "web_screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def get_free_port() -> int:
    """Find an available local TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def live_server_url():
    """Start uvicorn server running FastAPI backend on an ephemeral port in background thread."""
    port = get_free_port()
    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config=config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Poll until server is responding
    base_url = f"http://127.0.0.1:{port}"
    healthy = False
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=1) as resp:
                if resp.status == 200:
                    healthy = True
                    break
        except Exception:
            time.sleep(0.1)

    if not healthy:
        pytest.fail(f"Uvicorn server failed to boot on port {port}")

    yield base_url
    server.should_exit = True


def save_screenshot_duo(page, filename: str):
    """Save screenshot both to outputs/web_screenshots/ and outputs/."""
    p1 = SCREENSHOTS_DIR / filename
    p2 = OUTPUTS_DIR / filename
    page.screenshot(path=str(p1), full_page=True)
    page.screenshot(path=str(p2), full_page=True)
    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 1000


def test_web_frontend_sections_and_screenshots(live_server_url):
    """End-to-end smoke test validating all 6 sections and capturing 6 screenshots."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 960})
        page = context.new_page()

        # Navigate to homepage
        page.on("console", lambda msg: print(f"PAGE CONSOLE [{msg.type}]: {msg.text}"))
        page.on("pageerror", lambda err: print(f"PAGE ERROR: {err}"))
        response = page.goto(live_server_url, wait_until="load", timeout=45000)
        page.wait_for_selector(".control-header", timeout=15000)
        assert response.status == 200

        # 1. Verify Permanent Demo Banner
        banner = page.locator(".demo-banner")
        assert banner.is_visible()
        banner_text = banner.inner_text()
        assert "NASA C-MAPSS" in banner_text
        assert "costs are simulation parameters, not real airline costs" in banner_text

        # Verify zero occurrences of "conformal" across page and presence of empirical binned-residual phrase
        page_html = page.content().lower()
        assert "conformal" not in page_html
        assert "empirical binned-residual interval (from out-of-fold errors)" in page_html

        # =====================================================================
        # Section 1: Start Here
        # =====================================================================
        tab1_btn = page.locator("#tab-btn-start")
        tab1_btn.click()
        page.wait_for_timeout(300)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-start .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-start .explainer-box >> text=How to read it").is_visible()

        # Verify domain tooltips exist
        tooltips = page.locator(".term-tooltip")
        assert tooltips.count() >= 5

        # Screenshot 1
        save_screenshot_duo(page, "start_here.png")

        # =====================================================================
        # Section 2: Fleet Console
        # =====================================================================
        tab2_btn = page.locator("#tab-btn-fleet")
        tab2_btn.click()
        page.wait_for_function("document.getElementById('kpi-count-critical').innerText !== '--'", timeout=10000)
        page.wait_for_selector("#fleet-table-body tr td", timeout=8000)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-fleet .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-fleet .explainer-box >> text=How to read it").is_visible()

        # Verify urgent KPI counts: Critical + Planned + OK strictly sum to 100
        c_crit = int(page.locator("#kpi-count-critical").inner_text())
        c_plan = int(page.locator("#kpi-count-planned").inner_text())
        c_ok = int(page.locator("#kpi-count-ok").inner_text())
        assert (c_crit + c_plan + c_ok) == 100

        # Verify separate "of which escalated" label exists
        assert page.locator("text=of which escalated").is_visible()
        c_esc = int(page.locator("#kpi-count-escalated").inner_text())
        assert c_esc >= 0

        # Verify age-stagger toggle tooltip explains its purpose
        stagger_label = page.locator("label[for='fleet-stagger-check']")
        assert stagger_label.is_visible()
        tooltip_text = stagger_label.get_attribute("data-tooltip") or ""
        assert len(tooltip_text) > 10
        assert "asynchronously" in tooltip_text.lower() or "stagger" in tooltip_text.lower()

        # Verify summary line
        sum_line = page.locator("#fleet-summary-line").inner_text()
        assert "Verified" in sum_line

        # Screenshot 2
        save_screenshot_duo(page, "fleet_console.png")

        # =====================================================================
        # Section 3: Decision Console
        # =====================================================================
        tab3_btn = page.locator("#tab-btn-decision")
        tab3_btn.click()
        page.wait_for_function("document.getElementById('kpi-rec-cycle').innerText !== '--'", timeout=10000)
        page.wait_for_selector("#candidate-table-body tr", timeout=8000)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-decision .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-decision .explainer-box >> text=How to read it").is_visible()

        # Verify controls
        assert page.locator("#decision-engine-select").is_visible()
        assert page.locator("#decision-cycle-slider").is_visible()
        assert page.locator("#decision-lead-slider").is_visible()
        assert page.locator("#tech-chips-container").is_visible()

        # Verify "Replay of a recorded run" button exists
        replay_btn = page.locator("#btn-replay-agentic")
        assert replay_btn.is_visible()
        assert "Replay of a recorded run" in replay_btn.inner_text()

        # Verify replay button enabled/disabled state based on recording existence
        page.wait_for_timeout(300)
        from web.api import list_agentic_replays
        replay_wrapper = page.locator("#btn-replay-container")
        matching = list_agentic_replays(engine=24, cycle=186, lead_time=8, technicians="16,22")
        if matching:
            assert not replay_btn.is_disabled()
            assert "Replay recorded run for engine 24" in (replay_wrapper.get_attribute("title") or "")
        else:
            assert replay_btn.is_disabled()
            assert "No recording exists for engine" in (replay_wrapper.get_attribute("data-tooltip") or "")

        # Verify ground truth tag
        eval_tag = page.locator(".eval-only-tag")
        assert eval_tag.is_visible()
        assert "evaluation only" in eval_tag.inner_text().lower()

        # Verify Rationale text is loaded
        rat_text = page.locator("#decision-rationale-text").inner_text()
        assert len(rat_text) > 10

        # Verify Timeline visual markers
        assert page.locator("#timeline-bar-container .timeline-marker.now").is_visible()
        assert page.locator("#timeline-bar-container .timeline-marker.spare").is_visible()

        # Verify outside planning horizon handling on cycle 60
        preset_early = page.locator("#tab-decision button:has-text('Too Early to Plan')")
        preset_early.click()
        page.wait_for_function("document.getElementById('box-outside-horizon').style.display !== 'none'", timeout=8000)
        assert page.locator("#box-outside-horizon").is_visible()
        assert "no maintenance needed yet" in page.locator("#outside-horizon-text").inner_text().lower()
        # On cycle 60 where no recording exists, verify replay button is disabled with tooltip
        assert replay_btn.is_disabled()
        assert "No recording exists for engine" in (replay_wrapper.get_attribute("data-tooltip") or "")

        # Switch back to normal preset
        preset_normal = page.locator("#tab-decision button:has-text('Normal Case')")
        preset_normal.click()
        page.wait_for_function("document.getElementById('box-inside-horizon').style.display !== 'none'", timeout=8000)
        assert page.locator("#box-inside-horizon").is_visible()

        # Screenshot 3
        save_screenshot_duo(page, "decision_console.png")

        # =====================================================================
        # Section 4: Policy Comparison
        # =====================================================================
        tab4_btn = page.locator("#tab-btn-policy")
        tab4_btn.click()
        page.wait_for_function("document.getElementById('policy-kpi-cost').innerText !== '$--'", timeout=10000)
        page.wait_for_selector("#policy-benchmark-table-body tr", timeout=8000)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-policy .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-policy .explainer-box >> text=How to read it").is_visible()

        # Verify Scenario A caveat notice
        caveat = page.locator("#scen-a-caveat")
        assert caveat.is_visible()
        caveat_text = caveat.inner_text().lower()
        assert "scenario a (constant capacity of 4 technicians, zero congestion" in caveat_text

        # Verify savings cards loaded
        agent_cost_text = page.locator("#policy-kpi-cost").inner_text()
        assert "$" in agent_cost_text

        # Screenshot 4
        save_screenshot_duo(page, "policy_comparison.png")

        # =====================================================================
        # Section 5: Sensitivity
        # =====================================================================
        tab5_btn = page.locator("#tab-btn-sensitivity")
        tab5_btn.click()
        page.wait_for_selector("#table-body-sensitivity-lead tr", timeout=8000)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-sensitivity .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-sensitivity .explainer-box >> text=How to read it").is_visible()

        # Verify sweep rows populated
        lead_rows = page.locator("#table-body-sensitivity-lead tr")
        assert lead_rows.count() >= 4

        penalty_rows = page.locator("#table-body-sensitivity-penalty tr")
        assert penalty_rows.count() >= 3

        # Screenshot 5
        save_screenshot_duo(page, "sensitivity.png")

        # =====================================================================
        # Section 6: How It Works
        # =====================================================================
        tab6_btn = page.locator("#tab-btn-howitworks")
        tab6_btn.click()
        page.wait_for_timeout(300)

        # Verify "What am I looking at?" and "How to read it"
        assert page.locator("#tab-howitworks .explainer-box >> text=What am I looking at?").is_visible()
        assert page.locator("#tab-howitworks .explainer-box >> text=How to read it").is_visible()

        # Verify renewal reward formula
        assert page.locator("#tab-howitworks >> text=Renewal Reward Optimization Formula").is_visible()
        assert page.locator("#tab-howitworks >> text=C(s) / E(s)").is_visible()

        # Verify zero leakage table
        assert page.locator("#tab-howitworks >> text=Zero-Leakage Information Rules").first.is_visible()

        # Screenshot 6
        save_screenshot_duo(page, "how_it_works.png")

        browser.close()
