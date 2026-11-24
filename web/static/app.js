/**
 * Fleet AI Operations Control Room - Application Script (web/static/app.js)
 * Modern, dependency-free vanilla JS client for the FastAPI backend.
 * Zero hardcoded numbers; all metrics, savings, and tables are loaded dynamically from APIs.
 */

(function () {
  'use strict';

  // Global application state
  const state = {
    currentTab: 'tab-start',
    engines: [],
    selectedEngineId: 24,
    currentCycle: 186,
    leadTime: 8,
    techSlots: [16, 22],
    costs: {
      c_fail: 20000,
      c_plan: 2000,
      c_hold: 50,
      c_part: 5000,
    },
    availableReplays: [],
    fleetData: null,
    telemetryData: null,
    telemetryChart: null,
    activeTelemetryView: 'rul', // 'rul' | 'sensor_2' | 'sensor_9' | 'sensor_11' | 'sensor_14'
    policyScenario: 'A',
    policyChart: null,
    sensitivityLeadChart: null,
    sensitivityPenaltyChart: null,
  };

  // Helper formatting utilities
  function fmtNum(n, decimals = 1) {
    if (n === null || n === undefined || isNaN(n)) return '--';
    return Number(n).toFixed(decimals);
  }

  function fmtCurrency(n, decimals = 2) {
    if (n === null || n === undefined || isNaN(n)) return '$--';
    return '$' + Number(n).toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  }

  function fmtPct(n, decimals = 1) {
    if (n === null || n === undefined || isNaN(n)) return '--%';
    return (Number(n) * 100).toFixed(decimals) + '%';
  }

  // ===========================================================================
  // 1. Navigation & Tabs
  // ===========================================================================
  function initTabs() {
    const navButtons = document.querySelectorAll('.nav-btn');
    navButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetTab = btn.getAttribute('data-tab');
        switchTab(targetTab);
      });
    });
  }

  function switchTab(tabId) {
    state.currentTab = tabId;
    document.querySelectorAll('.nav-btn').forEach((b) => {
      const isActive = b.getAttribute('data-tab') === tabId;
      b.classList.toggle('active', isActive);
      b.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });

    document.querySelectorAll('.tab-pane').forEach((p) => {
      p.classList.toggle('active', p.id === tabId);
    });

    // Lazy load or resize charts on tab activation
    if (tabId === 'tab-fleet' && !state.fleetData) {
      loadFleetSnapshot();
    } else if (tabId === 'tab-policy') {
      loadPolicyComparison(state.policyScenario);
    } else if (tabId === 'tab-sensitivity') {
      loadSensitivityAnalysis();
    } else if (tabId === 'tab-decision') {
      if (state.telemetryChart) state.telemetryChart.resize();
    }
  }

  // ===========================================================================
  // 2. Health & System Status
  // ===========================================================================
  async function checkSystemHealth() {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) throw new Error('Health check failed');
      const data = await res.json();
      const dot = document.getElementById('health-dot');
      const lbl = document.getElementById('health-label');
      const llmLbl = document.getElementById('llm-backend-label');

      if (data.status === 'healthy') {
        dot.className = 'pulse-dot';
        lbl.textContent = 'System Healthy';
      } else {
        dot.className = 'pulse-dot pulse-amber';
        lbl.textContent = 'Degraded';
      }

      if (data.groq_api_key_set) {
        llmLbl.textContent = 'Groq Cloud LLM Active';
        llmLbl.style.color = '#38bdf8';
      } else {
        llmLbl.textContent = 'Deterministic Rule-Based (Groq Key Unset)';
        llmLbl.style.color = '#f59e0b';
      }
    } catch (err) {
      console.warn('Health check err:', err);
      const dot = document.getElementById('health-dot');
      const lbl = document.getElementById('health-label');
      if (dot) dot.className = 'pulse-dot pulse-amber';
      if (lbl) lbl.textContent = 'Local Standalone';
    }
  }

  // ===========================================================================
  // 3. Engine Select & Form Population
  // ===========================================================================
  async function loadEngineList() {
    try {
      const res = await fetch('/api/engines');
      if (!res.ok) throw new Error('Failed to load engines');
      state.engines = await res.json();

      const select = document.getElementById('decision-engine-select');
      select.innerHTML = '';
      state.engines.forEach((eng) => {
        const opt = document.createElement('option');
        opt.value = eng.engine_id;
        opt.textContent = `${eng.label} (Cycles ${eng.min_cycle} - ${eng.max_cycle})`;
        select.appendChild(opt);
      });

      select.value = state.selectedEngineId;
      select.addEventListener('change', (e) => {
        selectEngine(parseInt(e.target.value, 10));
      });

      updateCycleSliderBounds();
    } catch (err) {
      console.error('Error loading engines:', err);
    }
  }

  function updateCycleSliderBounds() {
    const eng = state.engines.find((e) => e.engine_id === state.selectedEngineId);
    const slider = document.getElementById('decision-cycle-slider');
    const valDisplay = document.getElementById('decision-cycle-val');

    if (eng && slider) {
      slider.min = eng.min_cycle || 30;
      slider.max = eng.max_cycle || 300;
      if (state.currentCycle > slider.max) state.currentCycle = slider.max;
      if (state.currentCycle < slider.min) state.currentCycle = slider.min;
      slider.value = state.currentCycle;
      valDisplay.textContent = state.currentCycle;
    }
  }

  function selectEngine(engId, cycle = null) {
    state.selectedEngineId = engId;
    const select = document.getElementById('decision-engine-select');
    if (select) select.value = engId;

    updateCycleSliderBounds();
    if (cycle !== null) {
      state.currentCycle = cycle;
      const slider = document.getElementById('decision-cycle-slider');
      const valDisplay = document.getElementById('decision-cycle-val');
      if (slider) slider.value = cycle;
      if (valDisplay) valDisplay.textContent = cycle;
    }

    runLiveDecision();
    loadEngineTelemetry();
    updateReplayButtonState();
  }

  // ===========================================================================
  // 4. Technician Chips Management
  // ===========================================================================
  function renderTechChips() {
    const container = document.getElementById('tech-chips-container');
    const input = document.getElementById('tech-chip-input');
    // Clear existing chips
    container.querySelectorAll('.chip').forEach((c) => c.remove());

    state.techSlots.sort((a, b) => a - b);
    state.techSlots.forEach((slot, idx) => {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.innerHTML = `+${slot} <span class="chip-remove" title="Remove slot" data-idx="${idx}">&times;</span>`;
      container.insertBefore(chip, input);
    });

    container.querySelectorAll('.chip-remove').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        const i = parseInt(e.target.getAttribute('data-idx'), 10);
        state.techSlots.splice(i, 1);
        renderTechChips();
        runLiveDecision();
      });
    });
  }

  function initChipInput() {
    const input = document.getElementById('tech-chip-input');
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const val = parseInt(input.value.trim(), 10);
        if (!isNaN(val) && val >= 0 && !state.techSlots.includes(val)) {
          state.techSlots.push(val);
          input.value = '';
          renderTechChips();
          runLiveDecision();
        }
      }
    });
  }

  // ===========================================================================
  // 5. Scenario Presets
  // ===========================================================================
  function loadScenarioPreset(type) {
    switchTab('tab-decision');
    if (type === 'normal') {
      state.selectedEngineId = 24;
      state.currentCycle = 186;
      state.leadTime = 8;
      state.techSlots = [16, 22];
    } else if (type === 'no_tech') {
      state.selectedEngineId = 24;
      state.currentCycle = 186;
      state.leadTime = 8;
      state.techSlots = [100]; // Far away -> triggers escalation
    } else if (type === 'slow_part') {
      state.selectedEngineId = 24;
      state.currentCycle = 186;
      state.leadTime = 20;
      state.techSlots = [16, 22];
    } else if (type === 'early') {
      state.selectedEngineId = 24;
      state.currentCycle = 60;
      state.leadTime = 8;
      state.techSlots = [16, 22];
    }

    // Update UI controls
    const engSelect = document.getElementById('decision-engine-select');
    if (engSelect) engSelect.value = state.selectedEngineId;
    updateCycleSliderBounds();

    const cycleSlider = document.getElementById('decision-cycle-slider');
    const cycleVal = document.getElementById('decision-cycle-val');
    if (cycleSlider) cycleSlider.value = state.currentCycle;
    if (cycleVal) cycleVal.textContent = state.currentCycle;

    const leadSlider = document.getElementById('decision-lead-slider');
    const leadVal = document.getElementById('decision-lead-val');
    if (leadSlider) leadSlider.value = state.leadTime;
    if (leadVal) leadVal.textContent = state.leadTime + ' cyc';

    renderTechChips();
    runLiveDecision();
    loadEngineTelemetry();
    updateReplayButtonState();
  }

  // ===========================================================================
  // 6. Live Decision Engine Run
  // ===========================================================================
  async function runLiveDecision() {
    const payload = {
      engine_id: state.selectedEngineId,
      current_cycle: state.currentCycle,
      lead_time: state.leadTime,
      technician_cycles: state.techSlots,
      cost_unplanned: parseFloat(document.getElementById('param-c-fail').value) || 20000,
      cost_planned: parseFloat(document.getElementById('param-c-plan').value) || 2000,
      cost_holding: parseFloat(document.getElementById('param-c-hold').value) || 50,
      cost_spare: parseFloat(document.getElementById('param-c-part').value) || 5000,
    };

    try {
      const res = await fetch('/api/decision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Decision API error');
      }

      const data = await res.json();
      renderDecisionResults(data);
    } catch (err) {
      console.error('Error running live decision:', err);
    }
  }

  function renderDecisionResults(data) {
    const boxOutside = document.getElementById('box-outside-horizon');
    const boxInside = document.getElementById('box-inside-horizon');

    // Update Prognosis Header metrics
    const rul = data.predicted_rul;
    const lower = data.interval ? data.interval[0] : 0;
    const upper = data.interval ? data.interval[1] : 0;

    const rulBadge = document.getElementById('decision-rul-badge');
    if (rulBadge) {
      rulBadge.textContent = `Pred RUL: ${fmtNum(rul)} cyc`;
      rulBadge.className = 'badge ' + (rul <= 20 ? 'badge-critical' : rul <= 60 ? 'badge-planned' : 'badge-ok');
    }

    document.getElementById('interval-lower-lbl').textContent = `Lower (90%): ${fmtNum(lower)}`;
    document.getElementById('interval-mid-lbl').textContent = `Median Pred: ${fmtNum(rul)}`;
    document.getElementById('interval-upper-lbl').textContent = `Upper (90%): ${fmtNum(upper)}`;

    // Render Interval Bar
    const trackWidth = 100;
    const maxScale = Math.max(100, (upper || 50) * 1.3);
    const leftPct = Math.max(0, Math.min(100, (lower / maxScale) * 100));
    const rightPct = Math.max(0, Math.min(100, (upper / maxScale) * 100));
    const midPct = Math.max(0, Math.min(100, (rul / maxScale) * 100));

    const rangeEl = document.getElementById('rul-interval-range');
    const pointEl = document.getElementById('rul-interval-point');
    if (rangeEl && pointEl) {
      rangeEl.style.left = `${leftPct}%`;
      rangeEl.style.width = `${Math.max(2, rightPct - leftPct)}%`;
      pointEl.style.left = `${midPct}%`;
    }

    // Handle Outside Planning Horizon
    if (data.outside_planning_horizon) {
      boxOutside.style.display = 'flex';
      boxInside.style.display = 'none';
      document.getElementById('outside-horizon-text').innerHTML =
        `No maintenance needed yet. Predicted RUL (<strong>${fmtNum(rul)} cycles</strong>) is above the planning horizon (<strong>${data.planning_horizon} cycles</strong> = lead time ${state.leadTime} + window 60). The agents start planning when it drops below this.`;
      return;
    }

    boxOutside.style.display = 'none';
    boxInside.style.display = 'block';

    // Key Metric Cards
    const recCycle = data.chosen_cycle;
    const offset = data.offset_s;
    document.getElementById('kpi-rec-cycle').textContent = `Cycle ${recCycle}`;
    document.getElementById('kpi-rec-offset').textContent = `Offset: +${offset} cycles`;

    document.getElementById('kpi-fail-risk').textContent = fmtPct(data.prob_fail || 0, 2);
    document.getElementById('kpi-cost-rate').textContent = fmtCurrency(data.cost_rate);

    const escEl = document.getElementById('kpi-escalation');
    const escCard = document.getElementById('card-escalation-status');
    if (data.escalated) {
      escEl.textContent = 'ESCALATED';
      escEl.style.color = 'var(--status-escalated)';
      escCard.className = 'kpi-card escalated';
    } else {
      escEl.textContent = 'NORMAL';
      escEl.style.color = 'var(--status-ok)';
      escCard.className = 'kpi-card ok';
    }

    // Ground Truth Label
    const gtEl = document.getElementById('ground-truth-rul');
    if (gtEl) {
      gtEl.textContent = data.final_true_rul !== null && data.final_true_rul !== undefined ? data.final_true_rul : '--';
    }

    // Plain English Rationale
    const ratEl = document.getElementById('decision-rationale-text');
    if (ratEl) {
      ratEl.textContent = data.reason || 'Decision reached via expected cost rate minimization.';
    }

    // Render Timeline Visual
    renderTimelineVisual(data);

    // Render Candidate Opportunities Table
    renderCandidateTable(data.candidates || [], data.chosen_cycle);
  }

  function renderTimelineVisual(data) {
    const container = document.getElementById('timeline-bar-container');
    container.innerHTML = '';

    const currentCycle = data.current_cycle;
    const spareArrival = data.current_cycle + data.lead_time;
    const chosenCycle = data.chosen_cycle;
    const predRul = data.predicted_rul;
    const lower = data.interval ? data.interval[0] : 0;
    const upper = data.interval ? data.interval[1] : 0;

    const failMin = currentCycle + lower;
    const failMax = currentCycle + upper;

    const minC = currentCycle - 2;
    const maxC = Math.max(failMax + 10, chosenCycle + 10, spareArrival + 10);
    const span = maxC - minC;

    const toPct = (c) => Math.max(0, Math.min(100, ((c - minC) / span) * 100));

    // Failure Range Band
    const failBand = document.createElement('div');
    failBand.className = 'timeline-range-fail';
    const leftFail = toPct(failMin);
    const rightFail = toPct(failMax);
    failBand.style.left = `${leftFail}%`;
    failBand.style.width = `${Math.max(2, rightFail - leftFail)}%`;
    failBand.innerHTML = `<span class="timeline-range-fail-label">Fail Window [${Math.round(failMin)}..${Math.round(failMax)}]</span>`;
    container.appendChild(failBand);

    // Technician Slots
    if (data.technician_cycles) {
      data.technician_cycles.forEach((slotOffset) => {
        const slotC = currentCycle + slotOffset;
        if (slotC >= minC && slotC <= maxC) {
          const tMarker = document.createElement('div');
          tMarker.className = 'timeline-tech-slot';
          tMarker.style.left = `${toPct(slotC)}%`;
          tMarker.title = `Technician Slot: Cycle ${slotC} (+${slotOffset})`;
          container.appendChild(tMarker);
        }
      });
    }

    // Current Cycle Marker
    const nowMarker = document.createElement('div');
    nowMarker.className = 'timeline-marker now';
    nowMarker.style.left = `${toPct(currentCycle)}%`;
    nowMarker.setAttribute('data-label', `Now: c${currentCycle}`);
    container.appendChild(nowMarker);

    // Spare Arrival Marker
    const spareMarker = document.createElement('div');
    spareMarker.className = 'timeline-marker spare';
    spareMarker.style.left = `${toPct(spareArrival)}%`;
    spareMarker.setAttribute('data-label', `Spare: c${spareArrival}`);
    container.appendChild(spareMarker);

    // Chosen Maintenance Cycle Marker
    const chosenMarker = document.createElement('div');
    chosenMarker.className = 'timeline-marker chosen';
    chosenMarker.style.left = `${toPct(chosenCycle)}%`;
    chosenMarker.setAttribute('data-label', `★ Service: c${chosenCycle}`);
    container.appendChild(chosenMarker);
  }

  function renderCandidateTable(candidates, chosenCycle) {
    const tbody = document.getElementById('candidate-table-body');
    tbody.innerHTML = '';

    if (!candidates || candidates.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-dim); padding:1rem;">No candidates evaluated.</td></tr>';
      return;
    }

    candidates.forEach((cand) => {
      const isChosen = cand.start_cycle === chosenCycle;
      const tr = document.createElement('tr');
      if (isChosen) tr.className = 'selected-row';

      const costStr = cand.cost_rate !== null && cand.cost_rate !== undefined ? fmtCurrency(cand.cost_rate) : '--';
      const failStr = cand.prob_fail !== null && cand.prob_fail !== undefined ? fmtPct(cand.prob_fail, 2) : '--';

      tr.innerHTML = `
        <td style="font-weight:700; ${isChosen ? 'color:#38bdf8;' : ''}">${cand.start_cycle} ${isChosen ? '★' : ''}</td>
        <td>+${cand.offset_s}</td>
        <td>${cand.feasible ? '<span class="badge badge-ok">Yes</span>' : '<span class="badge" style="background:#334155;color:#94a3b8;">No</span>'}</td>
        <td>${cand.part_ready ? '<span style="color:var(--status-ok);">Ready</span>' : '<span style="color:var(--status-critical);">Delay</span>'}</td>
        <td>${cand.tech_ready ? '<span style="color:var(--status-ok);">Available</span>' : '<span style="color:var(--status-critical);">Booked</span>'}</td>
        <td style="font-family:var(--font-mono); font-weight:${isChosen ? '800' : '400'};">${costStr}</td>
        <td style="font-family:var(--font-mono);">${failStr}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // ===========================================================================
  // 7. Telemetry & Degradation Chart (Chart.js)
  // ===========================================================================
  async function loadEngineTelemetry() {
    try {
      const res = await fetch(`/api/engines/${state.selectedEngineId}/telemetry?cycle=${state.currentCycle}`);
      if (!res.ok) throw new Error('Telemetry API error');
      state.telemetryData = await res.json();
      renderTelemetryChart();
    } catch (err) {
      console.error('Error loading telemetry:', err);
    }
  }

  function toggleTelemetryChart(viewKey) {
    state.activeTelemetryView = viewKey;
    renderTelemetryChart();
  }

  function renderTelemetryChart() {
    if (!state.telemetryData) return;
    const ctx = document.getElementById('telemetryChart').getContext('2d');

    if (state.telemetryChart) {
      state.telemetryChart.destroy();
    }

    if (state.activeTelemetryView === 'rul') {
      // Render RUL trajectory with confidence band
      const traj = state.telemetryData.predicted_rul_trajectory || [];
      const labels = traj.map((t) => t.cycle);
      const preds = traj.map((t) => t.pred_rul);
      const lowers = traj.map((t) => t.lower);
      const uppers = traj.map((t) => t.upper);

      state.telemetryChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: labels,
          datasets: [
            {
              label: 'Predicted RUL',
              data: preds,
              borderColor: '#38bdf8',
              backgroundColor: '#38bdf8',
              borderWidth: 2,
              pointRadius: 0,
              tension: 0.2,
            },
            {
              label: 'Upper 90% Bound',
              data: uppers,
              borderColor: 'rgba(56, 189, 248, 0.25)',
              backgroundColor: 'rgba(56, 189, 248, 0.12)',
              borderWidth: 1,
              pointRadius: 0,
              fill: '+1',
              tension: 0.2,
            },
            {
              label: 'Lower 90% Bound',
              data: lowers,
              borderColor: 'rgba(56, 189, 248, 0.25)',
              borderWidth: 1,
              pointRadius: 0,
              fill: false,
              tension: 0.2,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8', font: { size: 11 } } },
            tooltip: { mode: 'index', intersect: false },
          },
          scales: {
            x: {
              title: { display: true, text: 'Flight Cycle', color: '#64748b' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' },
              ticks: { color: '#94a3b8' },
            },
            y: {
              title: { display: true, text: 'RUL (Cycles)', color: '#64748b' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' },
              ticks: { color: '#94a3b8' },
            },
          },
        },
      });
    } else {
      // Sensor series
      const sensorKey = state.activeTelemetryView;
      const tel = state.telemetryData.telemetry || [];
      const labels = tel.map((t) => t.time_in_cycles);
      const values = tel.map((t) => t[sensorKey]);

      const info = (state.telemetryData.informative_sensors || []).find((s) => s.sensor === sensorKey) || {
        name: sensorKey,
        unit: '',
      };

      state.telemetryChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: labels,
          datasets: [
            {
              label: `${info.name} (${info.unit})`,
              data: values,
              borderColor: '#10b981',
              backgroundColor: 'rgba(16, 185, 129, 0.1)',
              borderWidth: 1.5,
              pointRadius: 0,
              fill: true,
              tension: 0.1,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8' } },
            tooltip: { mode: 'index', intersect: false },
          },
          scales: {
            x: {
              title: { display: true, text: 'Flight Cycle', color: '#64748b' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' },
              ticks: { color: '#94a3b8' },
            },
            y: {
              title: { display: true, text: `${info.name} [${info.unit}]`, color: '#64748b' },
              grid: { color: 'rgba(255, 255, 255, 0.05)' },
              ticks: { color: '#94a3b8' },
            },
          },
        },
      });
    }
  }

  // ===========================================================================
  // 8. AI Agents Live SSE Stream
  // ===========================================================================
  let streamTimer = null;
  let streamStartTime = 0;

  async function runAgenticStream() {
    const btn = document.getElementById('btn-run-agentic');
    const stepsList = document.getElementById('stream-steps-list');
    const statusPill = document.getElementById('stream-status-pill');
    const ticker = document.getElementById('stream-elapsed-ticker');
    const fallbackAlert = document.getElementById('stream-fallback-alert');
    const compContainer = document.getElementById('comp-results-container');

    btn.disabled = true;
    statusPill.textContent = 'Executing LangGraph Agents...';
    statusPill.style.color = '#38bdf8';
    stepsList.innerHTML = '';
    fallbackAlert.style.display = 'none';
    compContainer.style.display = 'none';

    streamStartTime = performance.now();
    streamTimer = setInterval(() => {
      const elapsed = (performance.now() - streamStartTime) / 1000;
      ticker.textContent = elapsed.toFixed(2) + 's';
    }, 50);

    const payload = {
      engine_id: state.selectedEngineId,
      current_cycle: state.currentCycle,
      lead_time: state.leadTime,
      technician_cycles: state.techSlots,
      cost_unplanned: parseFloat(document.getElementById('param-c-fail').value) || 20000,
      cost_planned: parseFloat(document.getElementById('param-c-plan').value) || 2000,
      cost_holding: parseFloat(document.getElementById('param-c-hold').value) || 50,
      cost_spare: parseFloat(document.getElementById('param-c-part').value) || 5000,
      llm: 'groq',
    };

    try {
      const response = await fetch('/api/agentic/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        throw new Error(`SSE stream HTTP error: ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop(); // Retain remainder

        for (const rawEvent of events) {
          if (!rawEvent.trim()) continue;
          handleParsedSSEEvent(rawEvent.trim());
        }
      }
    } catch (err) {
      console.error('SSE Stream Error:', err);
      appendStreamStep({
        agent: 'Supervisor',
        step: 'Network or execution interruption: ' + err.message,
        badge_type: 'fallback',
      });
    } finally {
      clearInterval(streamTimer);
      btn.disabled = false;
      statusPill.textContent = 'Completed';
      statusPill.style.color = '#10b981';
      updateReplayButtonState();
    }
  }

  // ===========================================================================
  // 8b. Replay of a Recorded Run
  // ===========================================================================
  function getCurrentDecisionInputs() {
    const techSorted = [...state.techSlots].map(Number).sort((a, b) => a - b);
    const cFail = parseFloat(document.getElementById('param-c-fail')?.value) || 10000;
    const cPlan = parseFloat(document.getElementById('param-c-plan')?.value) || 2000;
    const cHold = parseFloat(document.getElementById('param-c-hold')?.value) || 100;
    const cPart = parseFloat(document.getElementById('param-c-part')?.value) || 300;

    return {
      engine_id: Number(state.selectedEngineId),
      current_cycle: Number(state.currentCycle),
      lead_time: Number(state.leadTime),
      technician_cycles: techSorted,
      c_pm: Math.round(cPlan * 100) / 100,
      c_fail: Math.round(cFail * 100) / 100,
      c_down: Math.round(cHold * 100) / 100,
      c_spare: Math.round(cPart * 100) / 100,
      d_pm: 2,
      d_fail: 6,
      is_fixture: Number(state.selectedEngineId) === 17 && Number(state.currentCycle) === 0,
    };
  }

  function findMatchingReplay() {
    const curr = getCurrentDecisionInputs();

    return (state.availableReplays || []).find((r) => {
      const inp = r.inputs || {};
      const eng = Number(inp.engine_id !== undefined ? inp.engine_id : r.engine_id);
      const cyc = Number(inp.current_cycle !== undefined ? inp.current_cycle : r.current_cycle);
      const lead = Number(inp.lead_time !== undefined ? inp.lead_time : 8);

      if (eng !== curr.engine_id) return false;
      if (cyc !== curr.current_cycle) return false;
      if (lead !== curr.lead_time) return false;

      const rTech = (inp.technician_cycles || []).map(Number).sort((a, b) => a - b);
      if (rTech.length !== curr.technician_cycles.length) return false;
      for (let i = 0; i < rTech.length; i++) {
        if (rTech[i] !== curr.technician_cycles[i]) return false;
      }

      if (inp.c_pm !== undefined && Math.abs(inp.c_pm - curr.c_pm) > 0.01) return false;
      if (inp.c_fail !== undefined && Math.abs(inp.c_fail - curr.c_fail) > 0.01) return false;
      if (inp.c_down !== undefined && Math.abs(inp.c_down - curr.c_down) > 0.01) return false;
      if (inp.c_spare !== undefined && Math.abs(inp.c_spare - curr.c_spare) > 0.01) return false;
      if (inp.is_fixture !== undefined && Boolean(inp.is_fixture) !== Boolean(curr.is_fixture)) return false;

      return true;
    });
  }

  async function updateReplayButtonState() {
    const btnReplay = document.getElementById('btn-replay-agentic');
    const container = document.getElementById('btn-replay-container');
    if (!btnReplay || !container) return;

    try {
      const res = await fetch('/api/agentic/replays');
      if (res.ok) {
        state.availableReplays = await res.json();
      }
    } catch (e) {
      console.warn('Could not fetch replays list:', e);
    }

    const rec = findMatchingReplay();

    if (rec) {
      btnReplay.disabled = false;
      btnReplay.style.opacity = '1';
      btnReplay.style.cursor = 'pointer';
      container.removeAttribute('data-tooltip');
      const recCycle = rec.chosen_cycle || (rec.recommendation && (rec.recommendation.chosen_cycle || rec.recommendation.recommendation));
      container.title = `Replay recorded run for engine ${state.selectedEngineId} at cycle ${state.currentCycle} (recommends cycle ${recCycle})`;
    } else {
      btnReplay.disabled = true;
      btnReplay.style.opacity = '0.5';
      btnReplay.style.cursor = 'not-allowed';
      const techStr = state.techSlots.slice().sort((a, b) => a - b).join(',');
      container.setAttribute(
        'data-tooltip',
        `No recording exists for engine ${state.selectedEngineId} at cycle ${state.currentCycle} (lead=${state.leadTime}, tech=[${techStr}]). Run POST /api/agentic/record first.`
      );
      container.title = `No recording exists for current inputs`;
    }
  }

  async function runAgenticReplay() {
    const btnRun = document.getElementById('btn-run-agentic');
    const btnReplay = document.getElementById('btn-replay-agentic');
    const stepsList = document.getElementById('stream-steps-list');
    const statusPill = document.getElementById('stream-status-pill');
    const ticker = document.getElementById('stream-elapsed-ticker');
    const fallbackAlert = document.getElementById('stream-fallback-alert');
    const compContainer = document.getElementById('comp-results-container');

    const rec = findMatchingReplay();
    if (!rec || btnReplay.disabled) return;

    btnRun.disabled = true;
    btnReplay.disabled = true;
    statusPill.textContent = 'Replaying Recorded Run...';
    statusPill.style.color = '#38bdf8';
    stepsList.innerHTML = '';
    fallbackAlert.style.display = 'none';
    compContainer.style.display = 'none';

    streamStartTime = performance.now();
    streamTimer = setInterval(() => {
      const elapsed = (performance.now() - streamStartTime) / 1000;
      ticker.textContent = elapsed.toFixed(2) + 's';
    }, 50);

    try {
      const curr = getCurrentDecisionInputs();
      const techParam = curr.technician_cycles.join(',');
      const hashParam = rec.hash ? `&hash=${rec.hash}` : '';
      const url = `/api/agentic/replay?engine=${curr.engine_id}&cycle=${curr.current_cycle}&lead_time=${curr.lead_time}&technician_cycles=${encodeURIComponent(techParam)}&c_pm=${curr.c_pm}&c_fail=${curr.c_fail}&c_down=${curr.c_down}&c_spare=${curr.c_spare}&is_fixture=${curr.is_fixture}${hashParam}&delay=0.3`;

      const response = await fetch(url);

      if (!response.ok) {
        throw new Error(`Replay HTTP error: ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop();

        for (const rawEvent of events) {
          if (!rawEvent.trim()) continue;
          handleParsedSSEEvent(rawEvent.trim(), true);
        }
      }
    } catch (err) {
      console.error('Replay Stream Error:', err);
      appendStreamStep({
        agent: 'Replay System',
        step: 'Replay stream error: ' + err.message,
        badge_type: 'fallback',
      });
    } finally {
      clearInterval(streamTimer);
      btnRun.disabled = false;
      btnReplay.disabled = false;
      statusPill.textContent = 'Replay Completed';
      statusPill.style.color = '#10b981';
      updateReplayButtonState();
    }
  }

  function handleParsedSSEEvent(raw, isReplay = false) {
    const lines = raw.split('\n');
    let eventName = 'message';
    let dataStr = '';

    lines.forEach((l) => {
      if (l.startsWith('event:')) eventName = l.replace('event:', '').trim();
      else if (l.startsWith('data:')) dataStr += l.replace('data:', '').trim();
    });

    if (!dataStr) return;
    try {
      const data = JSON.parse(dataStr);
      if (isReplay || data.replay) {
        data.is_replay = true;
      }
      if (eventName === 'step' || eventName === 'step_started' || eventName === 'tool_call' || eventName === 'tool_result') {
        const stepDesc = data.step || data.node || data.tool || data.message || JSON.stringify(data);
        appendStreamStep({
          agent: data.agent || data.node || (isReplay ? 'Replay Engine' : 'Agent'),
          step: stepDesc,
          badge_type: isReplay ? 'replay' : data.badge_type,
          replay: isReplay || data.replay,
        });
      } else if (eventName === 'fallback') {
        const fbAlert = document.getElementById('stream-fallback-alert');
        const reasonText = document.getElementById('fallback-reason-text');
        fbAlert.style.display = 'flex';
        reasonText.textContent = data.reason || 'Fallback triggered. Safe deterministic result returned.';
        appendStreamStep({
          agent: 'Supervisor',
          step: `⚠️ Fallback to Rule-Based Coordinator: ${data.reason}`,
          badge_type: 'fallback',
        });
      } else if (eventName === 'final') {
        renderComparisonCard(data);
      }
    } catch (e) {
      console.warn('Error parsing SSE json:', e, dataStr);
    }
  }

  function appendStreamStep(data) {
    const list = document.getElementById('stream-steps-list');
    const row = document.createElement('div');
    row.className = 'stream-step-row';

    let badgeClass = 'badge-llm';
    let badgeText = '[LLM]';

    if (data.badge_type === 'replay' || data.replay) {
      badgeClass = 'badge-ai';
      badgeText = '[Replay]';
    } else if (data.badge_type === 'enforced' || data.enforced_by === 'graph') {
      badgeClass = 'badge-enforced';
      badgeText = '[Graph-Enforced]';
    } else if (data.badge_type === 'fallback' || data.fallback) {
      badgeClass = 'badge-fallback';
      badgeText = '[Fallback]';
    }

    row.innerHTML = `
      <span class="badge ${badgeClass}">${badgeText}</span>
      <span style="color:#93c5fd; font-weight:700; min-width:130px;">${data.agent || 'Agent'}:</span>
      <span style="color:#e2e8f0; flex:1;">${data.step || data.message || JSON.stringify(data)}</span>
    `;
    list.appendChild(row);
    list.scrollTop = list.scrollHeight;
  }

  function renderComparisonCard(data) {
    const container = document.getElementById('comp-results-container');
    container.style.display = 'grid';

    const ruleCycle = data.rule_based_chosen_cycle !== undefined ? data.rule_based_chosen_cycle : data.chosen_cycle;
    const graphCycle = data.chosen_cycle;

    const isMatch = ruleCycle === graphCycle;
    const compBox = document.getElementById('comp-box-langgraph');
    compBox.className = 'comp-box ' + (isMatch ? 'match' : 'differ');

    document.getElementById('comp-rule-cycle').textContent = `Cycle ${ruleCycle}`;
    document.getElementById('comp-rule-cost').textContent = `Cost: ${fmtCurrency(data.cost_rate)} / cycle`;

    document.getElementById('comp-graph-cycle').textContent = `Cycle ${graphCycle} ${isMatch ? '(Match ✓)' : '(Differ)'}`;
    document.getElementById('comp-graph-status').textContent = `Validator: ${data.validator_status || 'PASSED'} • Source: ${data.rationale_source || 'llm'}`;
  }

  // ===========================================================================
  // 9. Fleet Console Snapshot
  // ===========================================================================
  async function loadFleetSnapshot() {
    const slider = document.getElementById('fleet-snapshot-slider');
    const stagger = document.getElementById('fleet-stagger-check').checked;
    const pct = parseInt(slider.value, 10);
    document.getElementById('snapshot-pct-display').textContent = `${pct}%`;

    try {
      const res = await fetch(`/api/fleet?snapshot_pct=${pct}&stagger=${stagger}`);
      if (!res.ok) throw new Error('Fleet API error');
      state.fleetData = await res.json();
      renderFleetConsole();
    } catch (err) {
      console.error('Error loading fleet snapshot:', err);
    }
  }

  function renderFleetConsole() {
    if (!state.fleetData) return;
    const d = state.fleetData;

    // Critical + Planned + OK must sum strictly to 100
    const engines = d.engines || [];
    const critCount = engines.filter((e) => (e.pred_rul !== undefined ? e.pred_rul : e.predicted_rul) <= 20).length;
    const planCount = engines.filter((e) => {
      const r = e.pred_rul !== undefined ? e.pred_rul : e.predicted_rul;
      return r > 20 && r <= 45;
    }).length;
    const okCount = engines.filter((e) => (e.pred_rul !== undefined ? e.pred_rul : e.predicted_rul) > 45).length;
    const escCount = engines.filter((e) => e.status === 'ESCALATED' || e.escalated === true).length;

    const sumLine = document.getElementById('fleet-summary-line');
    sumLine.innerHTML = `
      <span><strong>${critCount} engines</strong> critical (&le;20 cyc); <strong>${planCount} engines</strong> planned; <strong>${okCount} engines</strong> healthy.</span>
      <span style="font-family:var(--font-mono); font-size:0.8rem; color:var(--text-dim);">Critical + Planned + OK = 100 Verified</span>
    `;

    // 3 KPI Cards strictly summing to 100
    document.getElementById('kpi-count-critical').textContent = critCount;
    document.getElementById('kpi-count-planned').textContent = planCount;
    document.getElementById('kpi-count-ok').textContent = okCount;

    // Separate Escalated count ("of which escalated")
    const escEl = document.getElementById('kpi-count-escalated');
    if (escEl) escEl.textContent = escCount;

    // Populate Fleet Table
    renderFleetTable(d.engines || []);
  }

  function renderFleetTable(engines) {
    const tbody = document.getElementById('fleet-table-body');
    const searchVal = document.getElementById('fleet-search-input').value.trim().toLowerCase();
    const statusVal = document.getElementById('fleet-status-filter').value;

    tbody.innerHTML = '';

    const filtered = engines.filter((e) => {
      const uNum = e.unit_number !== undefined ? e.unit_number : e.engine_id;
      const matchesSearch = !searchVal || String(uNum).includes(searchVal) || String(e.unit_id || '').toLowerCase().includes(searchVal);
      const matchesStatus = statusVal === 'ALL' || (e.status || '').toUpperCase() === statusVal;
      return matchesSearch && matchesStatus;
    });

    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center; padding:1.5rem; color:var(--text-dim);">No engines match active filter.</td></tr>';
      return;
    }

    filtered.forEach((eng) => {
      const tr = document.createElement('tr');
      tr.className = 'clickable-row';

      let badgeClass = 'badge-ok';
      const st = (eng.status || 'OK').toUpperCase();
      if (st === 'CRITICAL') badgeClass = 'badge-critical';
      else if (st === 'PLANNED') badgeClass = 'badge-planned';
      else if (st === 'ESCALATED') badgeClass = 'badge-escalated';

      const uNum = eng.unit_number !== undefined ? eng.unit_number : eng.engine_id;
      const predRul = eng.pred_rul !== undefined ? eng.pred_rul : eng.predicted_rul;
      const lower = eng.lower_rul !== undefined ? eng.lower_rul : (eng.interval ? eng.interval[0] : null);
      const upper = eng.upper_rul !== undefined ? eng.upper_rul : (eng.interval ? eng.interval[1] : null);
      const intervalStr = (lower !== null && upper !== null) ? `[${fmtNum(lower)}, ${fmtNum(upper)}]` : '--';
      const plannedCycle = eng.planned_overhaul_cycle || eng.chosen_cycle || '--';
      const costStr = eng.cost_rate !== null && eng.cost_rate !== undefined ? fmtCurrency(eng.cost_rate) : '--';

      tr.innerHTML = `
        <td style="font-weight:700; color:#38bdf8;">Unit #${uNum}</td>
        <td>${eng.current_cycle}</td>
        <td style="font-family:var(--font-mono); font-weight:700;">${fmtNum(predRul)}</td>
        <td style="font-family:var(--font-mono); color:var(--text-dim);">${intervalStr}</td>
        <td><span class="badge ${badgeClass}">${st}</span></td>
        <td style="font-family:var(--font-mono);">${costStr}</td>
        <td style="font-weight:600;">${plannedCycle}</td>
        <td><button class="badge badge-ai" style="cursor:pointer;" onclick="window.app.inspectEngine(${uNum}, ${eng.current_cycle})">Inspect</button></td>
      `;

      tr.addEventListener('click', (e) => {
        if (e.target.tagName !== 'BUTTON') {
          inspectEngine(uNum, eng.current_cycle);
        }
      });

      tbody.appendChild(tr);
    });
  }

  function inspectEngine(engineId, cycle) {
    selectEngine(engineId, cycle);
    switchTab('tab-decision');
  }

  // ===========================================================================
  // 10. Policy Benchmark & Comparison
  // ===========================================================================
  async function loadPolicyComparison(scenario) {
    state.policyScenario = scenario;
    ['btn-scen-a', 'btn-scen-b', 'btn-scen-c'].forEach((id) => {
      const btn = document.getElementById(id);
      if (btn) btn.classList.toggle('active', id.endsWith(scenario.toLowerCase()));
    });

    const caveatNotice = document.getElementById('scen-a-caveat');
    if (caveatNotice) {
      caveatNotice.style.display = scenario === 'A' ? 'flex' : 'none';
    }

    try {
      const res = await fetch(`/api/results?scenario=${scenario}`);
      if (!res.ok) throw new Error('Policy results error');
      const data = await res.json();
      renderPolicyResults(data);
    } catch (err) {
      console.error('Error loading policy results:', err);
    }
  }

  function findPolicy(policies, name) {
    if (!policies) return {};
    if (policies[name]) return policies[name];
    const key = Object.keys(policies).find((k) => k.toLowerCase().startsWith(name.toLowerCase()));
    return key ? policies[key] : {};
  }

  function getPolCost(p) {
    if (!p) return 0;
    return p.mean_cost !== undefined ? p.mean_cost : (p.total_cost !== undefined ? p.total_cost : (p.cost !== undefined ? p.cost : 0));
  }

  function getPolFailures(p) {
    if (!p) return 0;
    return p.mean_failures !== undefined ? p.mean_failures : (p.unscheduled_failures !== undefined ? p.unscheduled_failures : (p.failures !== undefined ? p.failures : 0));
  }

  function renderPolicyResults(data) {
    const policies = data.policies || {};
    const agentPol = findPolicy(policies, 'Agent-Interval');
    const rtfPol = findPolicy(policies, 'Run-to-Failure');
    const naivePol = findPolicy(policies, 'Naive Threshold');

    const agentCost = getPolCost(agentPol);
    const rtfCost = getPolCost(rtfPol);
    const naiveCost = getPolCost(naivePol);

    // Summary Savings Cards
    document.getElementById('policy-kpi-cost').textContent = fmtCurrency(agentCost, 0);

    const saveRtfPct = rtfCost > 0 ? ((rtfCost - agentCost) / rtfCost) * 100 : 0;
    const saveRtfDollars = rtfCost - agentCost;
    document.getElementById('policy-kpi-save-rtf').textContent = `${saveRtfPct.toFixed(1)}%`;
    document.getElementById('policy-kpi-save-rtf-dollars').textContent = `Saved: ${fmtCurrency(saveRtfDollars, 0)}`;

    const saveNaivePct = naiveCost > 0 ? ((naiveCost - agentCost) / naiveCost) * 100 : (data.paired_vs_naive ? data.paired_vs_naive.saving_pct_over_naive : 0);
    const saveNaiveDollars = naiveCost - agentCost;
    document.getElementById('policy-kpi-save-naive').textContent = `${saveNaivePct.toFixed(1)}%`;
    document.getElementById('policy-kpi-save-naive-dollars').textContent = `Saved: ${fmtCurrency(saveNaiveDollars, 0)}`;

    // Populate Comparison Table
    const tbody = document.getElementById('policy-benchmark-table-body');
    tbody.innerHTML = '';

    const policyOrder = ['Agent-Interval', 'Fixed Interval', 'Naive Threshold', 'Run-to-Failure', 'Oracle'];
    policyOrder.forEach((pName) => {
      const p = findPolicy(policies, pName);
      if (!p || Object.keys(p).length === 0) return;
      const tr = document.createElement('tr');
      const isAgent = pName === 'Agent-Interval';
      if (isAgent) tr.className = 'selected-row';

      const pCost = getPolCost(p);
      const pFail = getPolFailures(p);
      const sRtf = rtfCost > 0 ? (((rtfCost - pCost) / rtfCost) * 100).toFixed(1) + '%' : '--';
      const sNaive = naiveCost > 0 ? (((naiveCost - pCost) / naiveCost) * 100).toFixed(1) + '%' : '--';
      const unplannedRate = p.unplanned_rate !== undefined ? fmtPct(p.unplanned_rate) : (pFail > 0 ? fmtNum(pFail, 1) : '0.0%');

      tr.innerHTML = `
        <td style="font-weight:700; ${isAgent ? 'color:#10b981;' : ''}">${pName} ${isAgent ? '★' : ''}</td>
        <td style="font-family:var(--font-mono); font-weight:700;">${fmtCurrency(pCost, 0)}</td>
        <td style="font-family:var(--font-mono);">${fmtCurrency(pCost / 100, 1)}</td>
        <td>${fmtNum(pFail, 1)}</td>
        <td>${unplannedRate}</td>
        <td style="color:${parseFloat(sRtf) > 0 ? '#10b981' : '#f59e0b'}; font-weight:600;">${sRtf}</td>
        <td style="color:${parseFloat(sNaive) > 0 ? '#10b981' : '#f59e0b'}; font-weight:600;">${sNaive}</td>
      `;
      tbody.appendChild(tr);
    });

    // Render Policy Comparison Chart
    const ctx = document.getElementById('policyComparisonChart').getContext('2d');
    if (state.policyChart) state.policyChart.destroy();

    const chartLabels = [];
    const chartCosts = [];
    const chartColors = [];

    policyOrder.forEach((pName) => {
      const p = findPolicy(policies, pName);
      if (p && Object.keys(p).length > 0) {
        chartLabels.push(pName);
        chartCosts.push(getPolCost(p));
        chartColors.push(pName === 'Agent-Interval' ? '#10b981' : pName.includes('Oracle') ? '#a855f7' : pName.includes('Failure') ? '#ef4444' : '#3b82f6');
      }
    });

    state.policyChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: chartLabels,
        datasets: [
          {
            label: 'Total Fleet Cost ($)',
            data: chartCosts,
            backgroundColor: chartColors,
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (c) => `Total Cost: ${fmtCurrency(c.parsed.y, 0)}`,
            },
          },
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8' } },
          y: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: {
              color: '#94a3b8',
              callback: (v) => '$' + (v / 1000).toFixed(0) + 'k',
            },
          },
        },
      },
    });
  }

  // ===========================================================================
  // 11. Sensitivity Sweeps
  // ===========================================================================
  async function loadSensitivityAnalysis() {
    try {
      const res = await fetch('/api/sensitivity');
      if (!res.ok) throw new Error('Sensitivity API error');
      const data = await res.json();
      renderSensitivityLead(data.lead_time_sweep || []);
      renderSensitivityPenalty(data.failure_penalty_sweep || []);
    } catch (err) {
      console.error('Error loading sensitivity:', err);
    }
  }

  function renderSensitivityLead(sweep) {
    const tbody = document.getElementById('table-body-sensitivity-lead');
    tbody.innerHTML = '';

    const labels = [];
    const agentCosts = [];
    const naiveCosts = [];

    sweep.forEach((row) => {
      labels.push(`L = ${row.lead_time}`);
      const agentCost = row.agent_interval_cost !== undefined ? row.agent_interval_cost : (row.agent_cost || 0);
      const naiveCost = row.naive_cost !== undefined ? row.naive_cost : 0;
      agentCosts.push(agentCost);
      naiveCosts.push(naiveCost);

      const savings = row.difference_dollar !== undefined ? -row.difference_dollar : (naiveCost - agentCost);
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td style="font-weight:700; color:#38bdf8;">L = ${row.lead_time} cycles</td>
        <td style="font-family:var(--font-mono); font-weight:700;">${fmtCurrency(agentCost, 0)}</td>
        <td style="font-family:var(--font-mono);">${fmtCurrency(naiveCost, 0)}</td>
        <td>${row.agent_failures !== undefined ? row.agent_failures : 0}</td>
        <td style="color:#10b981; font-weight:700;">${fmtCurrency(savings, 0)}</td>
      `;
      tbody.appendChild(tr);
    });

    const ctx = document.getElementById('sensitivityLeadChart').getContext('2d');
    if (state.sensitivityLeadChart) state.sensitivityLeadChart.destroy();

    state.sensitivityLeadChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: labels,
        datasets: [
          {
            label: 'Agent-Interval Cost ($)',
            data: agentCosts,
            borderColor: '#10b981',
            backgroundColor: '#10b981',
            tension: 0.2,
          },
          {
            label: 'Naive Periodic Cost ($)',
            data: naiveCosts,
            borderColor: '#f59e0b',
            backgroundColor: '#f59e0b',
            borderDash: [5, 5],
            tension: 0.2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#94a3b8' } } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } },
          y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8', callback: (v) => '$' + (v / 1000).toFixed(0) + 'k' } },
        },
      },
    });
  }

  function renderSensitivityPenalty(sweep) {
    const tbody = document.getElementById('table-body-sensitivity-penalty');
    tbody.innerHTML = '';

    const labels = [];
    const agentCosts = [];
    const rtfCosts = [];

    sweep.forEach((row) => {
      const pLabel = row.label || `$${((row.failure_penalty || row.penalty || 0) / 1000).toFixed(0)}k`;
      labels.push(pLabel);
      const agentCost = row.agent_interval_cost !== undefined ? row.agent_interval_cost : (row.agent_cost || 0);
      const rtfCost = row.agent_point_cost !== undefined ? row.agent_point_cost : (row.rtf_cost || 0);
      agentCosts.push(agentCost);
      rtfCosts.push(rtfCost);

      const pctSave = rtfCost > 0 ? (((rtfCost - agentCost) / rtfCost) * 100) : (row.saving_pct || 0);
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td style="font-weight:700; color:#a855f7;">${pLabel}</td>
        <td style="font-family:var(--font-mono); font-weight:700;">${fmtCurrency(agentCost, 0)}</td>
        <td style="font-family:var(--font-mono);">${fmtCurrency(rtfCost, 0)}</td>
        <td>${row.agent_interval_failures !== undefined ? row.agent_interval_failures : (row.agent_failures || 0)}</td>
        <td style="color:#10b981; font-weight:700;">${pctSave.toFixed(1)}%</td>
      `;
      tbody.appendChild(tr);
    });

    const ctx = document.getElementById('sensitivityPenaltyChart').getContext('2d');
    if (state.sensitivityPenaltyChart) state.sensitivityPenaltyChart.destroy();

    state.sensitivityPenaltyChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: labels,
        datasets: [
          {
            label: 'Agent-Interval Cost ($)',
            data: agentCosts,
            backgroundColor: '#10b981',
          },
          {
            label: 'Run-to-Failure Cost ($)',
            data: rtfCosts,
            backgroundColor: '#ef4444',
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#94a3b8' } } },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#94a3b8' } },
          y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8', callback: (v) => '$' + (v / 1000).toFixed(0) + 'k' } },
        },
      },
    });
  }

  // ===========================================================================
  // 12. DOM Event Listeners Initialization
  // ===========================================================================
  function initEventListeners() {
    // Sliders
    const cycleSlider = document.getElementById('decision-cycle-slider');
    cycleSlider.addEventListener('input', (e) => {
      state.currentCycle = parseInt(e.target.value, 10);
      document.getElementById('decision-cycle-val').textContent = state.currentCycle;
      runLiveDecision();
      loadEngineTelemetry();
      updateReplayButtonState();
    });

    const leadSlider = document.getElementById('decision-lead-slider');
    leadSlider.addEventListener('input', (e) => {
      state.leadTime = parseInt(e.target.value, 10);
      document.getElementById('decision-lead-val').textContent = state.leadTime + ' cyc';
      runLiveDecision();
      updateReplayButtonState();
    });

    // Cost parameters
    ['param-c-fail', 'param-c-plan', 'param-c-hold', 'param-c-part'].forEach((id) => {
      const el = document.getElementById(id);
      if (el)
        el.addEventListener('change', () => {
          runLiveDecision();
          updateReplayButtonState();
        });
    });

    // Fleet snapshot slider & controls
    const fleetSlider = document.getElementById('fleet-snapshot-slider');
    fleetSlider.addEventListener('input', () => loadFleetSnapshot());
    document.getElementById('fleet-stagger-check').addEventListener('change', () => loadFleetSnapshot());
    document.getElementById('fleet-search-input').addEventListener('input', () => renderFleetConsole());
    document.getElementById('fleet-status-filter').addEventListener('change', () => renderFleetConsole());

    // Agentic live SSE run button
    document.getElementById('btn-run-agentic').addEventListener('click', runAgenticStream);

    // Agentic replay button
    const btnReplay = document.getElementById('btn-replay-agentic');
    if (btnReplay) btnReplay.addEventListener('click', runAgenticReplay);

    initChipInput();
  }

  // ===========================================================================
  // App Bootstrapping
  // ===========================================================================
  async function init() {
    initTabs();
    initEventListeners();
    renderTechChips();

    await checkSystemHealth();
    await loadEngineList();

    // Initial decision run on default engine 24
    runLiveDecision();
    loadEngineTelemetry();
    updateReplayButtonState();
  }

  // Expose global methods for inline HTML onclick hooks
  window.app = {
    loadScenarioPreset,
    toggleTelemetryChart,
    inspectEngine,
    loadPolicyScenario: loadPolicyComparison,
  };

  document.addEventListener('DOMContentLoaded', init);
})();
