/**
 * AI-Powered Adaptive & Predictive Ventilation Support System
 * Interactive Clinical Telemetry & Dashboard Logic
 */

const INITIAL_DASHBOARD_STATE = {
  currentStayId: null,
  currentPatientData: null,
  requestedDiagnosisSubjectId: null,
  diagnosisLoading: false,
  diagnosisReport: null,
  activeTab: "monitor",
  autonomousMode: false,
  alertSoundEnabled: false,
  activeAlarm: null,
  alarmBannerDismissed: false,
  isLoadingPatient: false,
  lastUpdatedAt: null,
  wsStatus: "disconnected",
  wsReconnectAttempts: 0,
  wsLastFrameAt: null,
  apiError: null,
  lastApiEndpoint: null,
  charts: {
    timeseriesChart: null,
    rocChart: null,
    featureImportanceChart: null,
    simSpo2Chart: null,
    simDpChart: null,
    simDualAxisChart: null,
  },
};

/**
 * Centralized, observable client-side state container for real-time telemetry,
 * active patient stay selection, chart instances, and clinician supervision flags.
 */
function createTelemetryStore(initialState = INITIAL_DASHBOARD_STATE) {
  let state = {
    ...initialState,
    charts: { ...(initialState.charts || {}) },
  };
  const listeners = new Set();

  function getState() {
    return Object.freeze({
      ...state,
      charts: Object.freeze({ ...state.charts }),
    });
  }

  function setState(partialUpdate) {
    if (!partialUpdate || typeof partialUpdate !== "object") {
      return getState();
    }
    const prevState = getState();
    const nextCharts = partialUpdate.charts
      ? { ...state.charts, ...partialUpdate.charts }
      : { ...state.charts };

    state = {
      ...state,
      ...partialUpdate,
      charts: nextCharts,
    };

    const nextState = getState();
    listeners.forEach(listener => {
      try {
        listener(nextState, prevState);
      } catch (err) {
        console.error("TelemetryStore subscriber error:", err);
      }
    });
    return nextState;
  }

  function subscribe(listener) {
    if (typeof listener !== "function") {
      throw new TypeError("TelemetryStore.subscribe expects a function listener.");
    }
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  function resetPatientState() {
    const activeChart = state.charts && state.charts.timeseriesChart;
    if (activeChart && typeof activeChart.destroy === "function") {
      activeChart.destroy();
    }
    return setState({
      currentStayId: null,
      currentPatientData: null,
      isLoadingPatient: false,
      lastUpdatedAt: null,
      charts: { timeseriesChart: null },
    });
  }

  return {
    getState,
    setState,
    subscribe,
    resetPatientState,
  };
}

const TelemetryStore = {
  create: createTelemetryStore,
};
const dashboardState = createTelemetryStore(INITIAL_DASHBOARD_STATE);

// Initialize on page load
if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    initLiveClock();
    loadPatients();
    loadDiagnosisSubjects();
    loadBenchmarks();
    loadSimulation();
    connectTelemetryWebSocket();
  });
}

function initLiveClock() {
  const clockEl = document.getElementById("live-clock");
  setInterval(() => {
    const now = new Date();
    clockEl.innerText = now.toISOString().replace("T", " ").substring(0, 19) + " UTC";
  }, 1000);
}

function switchTab(tabId) {
  dashboardState.setState({ activeTab: tabId });
  document.querySelectorAll(".tab-pane").forEach(pane => pane.classList.remove("active"));
  document.querySelectorAll(".nav-tab-btn").forEach(btn => btn.classList.remove("active"));

  const targetPane = document.getElementById(`pane-${tabId}`);
  const targetBtn = document.getElementById(`tab-btn-${tabId}`);
  if (targetPane) targetPane.classList.add("active");
  if (targetBtn) targetBtn.classList.add("active");
}

const TOAST_COOLDOWN_MS = 15000;
const toastCooldownMap = new Map();
const toastQueue = [];
let toastHideTimer = null;

function showToast(message, severity = "normal", durationMs = 3500) {
  const toast = document.getElementById("toast");
  const msgEl = document.getElementById("toast-message");
  if (!toast || !msgEl) return;

  const validSeverities = new Set(["normal", "warning", "critical", "supervised"]);
  const normalizedSeverity = validSeverities.has(severity) ? severity : "normal";
  const timeoutDuration = typeof durationMs === "number" && durationMs > 0 ? durationMs : 3500;

  if (toastHideTimer) {
    clearTimeout(toastHideTimer);
    toastHideTimer = null;
  }

  msgEl.innerText = message;
  toast.className = `toast-notification toast-${normalizedSeverity} show`;

  if (normalizedSeverity === "critical") {
    toast.setAttribute("role", "alert");
    toast.setAttribute("aria-live", "assertive");
  } else {
    toast.setAttribute("role", "status");
    toast.setAttribute("aria-live", "polite");
  }

  toastHideTimer = setTimeout(() => {
    toast.classList.remove("show");
    toastHideTimer = null;
    if (toastQueue.length > 0) {
      const nextToast = toastQueue.shift();
      showToast(nextToast.message, nextToast.severity, nextToast.durationMs);
    }
  }, timeoutDuration);
}

/**
 * Evaluates clinical telemetry metrics against safety thresholds and triggers
 * deduplicated toast alerts with anti-spam cooldown protection.
 */
function evaluateThresholdToast(telemetry, nowMs = Date.now()) {
  if (!telemetry || typeof telemetry !== "object") return null;

  const spo2 = telemetry.spo2 != null ? parseFloat(telemetry.spo2) : null;
  const dp = telemetry.driving_pressure != null ? parseFloat(telemetry.driving_pressure) : null;
  const rox = telemetry.rox_index != null ? parseFloat(telemetry.rox_index) : null;
  const plateau = telemetry.plateau_pressure != null ? parseFloat(telemetry.plateau_pressure) : null;

  let alert = null;
  if (spo2 !== null && !Number.isNaN(spo2) && spo2 < 90.0) {
    alert = {
      key: "spo2_critical",
      severity: "critical",
      durationMs: 5000,
      message: `CRITICAL: Hypoxemia detected (SpO2 ${spo2.toFixed(1)}% < 90%).`,
    };
  } else if (plateau !== null && !Number.isNaN(plateau) && plateau > 30.0) {
    alert = {
      key: "plateau_critical",
      severity: "critical",
      durationMs: 5000,
      message: `CRITICAL: Barotrauma risk (Plateau Pressure ${plateau.toFixed(1)} cmH2O > 30).`,
    };
  } else if (rox !== null && !Number.isNaN(rox) && rox < 4.88) {
    alert = {
      key: "rox_critical",
      severity: "critical",
      durationMs: 5000,
      message: `CRITICAL: High intubation risk (ROX Index ${rox.toFixed(2)} < 4.88).`,
    };
  } else if (dp !== null && !Number.isNaN(dp) && dp > 14.0) {
    alert = {
      key: "dp_warning",
      severity: dp > 18.0 ? "critical" : "warning",
      durationMs: dp > 18.0 ? 5000 : 4000,
      message: `${dp > 18.0 ? "CRITICAL" : "WARNING"}: Elevated Driving Pressure (${dp.toFixed(1)} cmH2O > 14).`,
    };
  } else if (spo2 !== null && !Number.isNaN(spo2) && spo2 < 94.0) {
    alert = {
      key: "spo2_warning",
      severity: "warning",
      durationMs: 4000,
      message: `WARNING: Borderline oxygenation (SpO2 ${spo2.toFixed(1)}% < 94%).`,
    };
  }

  if (!alert) return null;

  const lastTriggered = toastCooldownMap.get(alert.key);
  if (lastTriggered != null && (nowMs - lastTriggered) < TOAST_COOLDOWN_MS) {
    return null;
  }

  toastCooldownMap.set(alert.key, nowMs);
  showToast(alert.message, alert.severity, alert.durationMs);
  return alert;
}

// -------------------------------------------------------------
// Centralized FastAPI REST Client Helpers
// -------------------------------------------------------------
const DEFAULT_API_TIMEOUT_MS = 10000;

const REST_ENDPOINTS = Object.freeze({
  patients: "/api/patients",
  patientTelemetry: (stayId) => `/api/patient/${encodeURIComponent(String(stayId))}`,
  recommendations: "/api/adaptive/recommend",
  benchmark: "/api/benchmark",
  actionLog: "/api/action/log",
  simulationRun: "/api/simulation/run",
  diagnosisPatients: "/api/diagnosis-patients",
  patientDiagnosis: (subjectId) => `/api/patient-diagnosis/${encodeURIComponent(String(subjectId))}`,
});

async function fetchJsonWithTimeout(url, options = {}) {
  const { timeoutMs = DEFAULT_API_TIMEOUT_MS, ...fetchOptions } = options || {};
  const hasAbort = typeof AbortController !== "undefined";
  const controller = hasAbort ? new AbortController() : null;
  let timerId = null;

  if (controller && Number.isFinite(timeoutMs) && timeoutMs > 0) {
    timerId = setTimeout(() => controller.abort(), timeoutMs);
  }

  try {
    const res = await fetch(url, {
      ...fetchOptions,
      ...(controller ? { signal: controller.signal } : {}),
    });
    if (!res || !res.ok) {
      const statusCode = res && res.status != null ? res.status : "NETWORK";
      throw new Error(`Request failed (${statusCode}) for ${url}`);
    }
    const payload = await res.json();
    dashboardState.setState({
      apiError: null,
      lastApiEndpoint: url,
      lastUpdatedAt: new Date().toISOString(),
    });
    return payload;
  } catch (err) {
    const message = err && err.name === "AbortError"
      ? `Request timed out after ${timeoutMs}ms for ${url}`
      : (err && err.message ? err.message : `Request error for ${url}`);
    dashboardState.setState({
      apiError: message,
      lastApiEndpoint: url,
    });
    throw new Error(message);
  } finally {
    if (timerId !== null) {
      clearTimeout(timerId);
    }
  }
}

async function fetchPatientsList() {
  return fetchJsonWithTimeout(REST_ENDPOINTS.patients);
}

async function fetchPatientTelemetry(stayId) {
  if (!stayId) {
    throw new Error("stayId is required to fetch patient telemetry.");
  }
  return fetchJsonWithTimeout(REST_ENDPOINTS.patientTelemetry(stayId));
}

async function fetchAdaptiveRecommendation(payload) {
  return fetchJsonWithTimeout(REST_ENDPOINTS.recommendations, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

async function fetchBenchmarkMetrics() {
  return fetchJsonWithTimeout(REST_ENDPOINTS.benchmark);
}

async function postClinicianActionLog(payload) {
  return fetchJsonWithTimeout(REST_ENDPOINTS.actionLog, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

async function postSimulationRun(payload) {
  return fetchJsonWithTimeout(REST_ENDPOINTS.simulationRun, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

// -------------------------------------------------------------
// MODULE 1: Patient Data Loading & Telemetry Rendering
// -------------------------------------------------------------
async function loadPatients() {
  try {
    const data = await fetchPatientsList();
    const select = document.getElementById("patient-select");
    select.innerHTML = "";

    (data.patients || []).forEach(p => {
      const opt = document.createElement("option");
      opt.value = p.stay_id;
      const statusIcon = p.experienced_deterioration ? "[HIGH RISK]" : "[STABLE]";
      opt.innerText = `${statusIcon} Stay #${p.stay_id} | Subj #${p.subject_id} (${p.age}y, ${p.gender}) - ${p.primary_diagnoses} [Peak Risk: ${(p.max_risk * 100).toFixed(0)}%]`;
      select.appendChild(opt);
    });

    if (data.patients && data.patients.length > 0) {
      select.value = data.patients[0].stay_id;
      onPatientChange(data.patients[0].stay_id);
    }
  } catch (err) {
    console.error("Error loading patients:", err);
  }
}

async function onPatientChange(stayId) {
  if (!stayId) {
    dashboardState.resetPatientState();
    return;
  }
  const requestedStayId = String(stayId);
  dashboardState.setState({
    currentStayId: requestedStayId,
    isLoadingPatient: true,
  });

  try {
    const data = await fetchPatientTelemetry(requestedStayId);

    // Guard against stale asynchronous responses when user switches stays rapidly
    if (String(dashboardState.getState().currentStayId) !== requestedStayId) {
      return;
    }

    dashboardState.setState({
      currentPatientData: data,
      isLoadingPatient: false,
      lastUpdatedAt: new Date().toISOString(),
    });

    renderPatientDemographics(data.demographics);
    renderLongitudinalTelemetry(data.timeseries);
  } catch (err) {
    if (String(dashboardState.getState().currentStayId) === requestedStayId) {
      dashboardState.setState({ isLoadingPatient: false });
    }
    console.error("Error fetching patient details:", err);
  }
}

function renderPatientDemographics(demo) {
  document.getElementById("badge-patient-id").innerText = `Subject ID: ${demo.subject_id}`;
  document.getElementById("badge-age-gender").innerText = `${demo.age} Yrs | ${demo.gender === 'M' ? 'Male' : 'Female'}`;
  document.getElementById("badge-pbw").innerText = `PBW: ${demo.pbw_kg.toFixed(1)} kg`;

  const diags = [];
  if (demo.has_ards) diags.push("ARDS");
  if (demo.has_respiratory_failure) diags.push("Resp Failure");
  if (demo.has_pneumonia) diags.push("Pneumonia");
  if (demo.has_copd) diags.push("COPD");
  if (demo.has_sepsis) diags.push("Sepsis");

  document.getElementById("badge-diagnoses").innerText = diags.length > 0 ? diags.join(", ") : "ICU Admission";
}

function renderLongitudinalTelemetry(ts) {
  if (!ts || ts.length === 0) return;

  // Most recent or peak deteriorated step to showcase clinical decision support
  const deterioratedSteps = ts.filter(r => r.instant_deterioration === 1 || r.target_deterioration_lead === 1);
  const currentStep = deterioratedSteps.length > 0 ? deterioratedSteps[0] : ts[ts.length - 1];

  // 1. Update Telemetry Tiles
  const spo2 = currentStep.spo2 != null ? currentStep.spo2.toFixed(1) : "95.0";
  const fio2 = currentStep.fio2 != null ? currentStep.fio2.toFixed(2) : "0.35";
  const peep = currentStep.peep != null ? currentStep.peep.toFixed(1) : "5.0";
  const dp = currentStep.driving_pressure != null ? currentStep.driving_pressure.toFixed(1) : "11.0";
  const vt = currentStep.tidal_volume != null ? Math.round(currentStep.tidal_volume) : 450;
  const rr = currentStep.respiratory_rate != null ? Math.round(currentStep.respiratory_rate) : 18;
  const rox = currentStep.rox_index != null ? currentStep.rox_index.toFixed(1) : "14.2";
  const mapVal = currentStep.mean_arterial_pressure != null ? Math.round(currentStep.mean_arterial_pressure) : 75;

  document.getElementById("val-spo2").innerHTML = `${spo2} <span class="tile-unit">%</span>`;
  document.getElementById("val-fio2").innerHTML = `${fio2} <span class="tile-unit"></span>`;
  document.getElementById("val-peep").innerHTML = `${peep} <span class="tile-unit">cmH2O</span>`;
  
  const dpEl = document.getElementById("val-dp");
  dpEl.innerHTML = `${dp} <span class="tile-unit">cmH2O</span>`;
  dpEl.style.color = parseFloat(dp) > 14.0 ? "var(--accent-crimson)" : "var(--accent-emerald)";

  const patientState = dashboardState.getState().currentPatientData;
  const pbwKg = patientState && patientState.demographics ? patientState.demographics.pbw_kg : 70.0;
  const isArdsOrCopd = patientState && patientState.demographics
    ? (patientState.demographics.has_ards || patientState.demographics.has_copd)
    : false;

  document.getElementById("val-vt").innerHTML = `${vt} <span class="tile-unit">mL</span>`;
  document.getElementById("val-vt-kg").innerText = `${(vt / pbwKg).toFixed(1)} mL/kg PBW`;
  document.getElementById("val-rr").innerHTML = `${rr} <span class="tile-unit">bpm</span>`;
  document.getElementById("val-rox").innerHTML = `${rox} <span class="tile-unit"></span>`;
  document.getElementById("val-map").innerHTML = `${mapVal} <span class="tile-unit">mmHg</span>`;

  // 2. Evaluate Telemetry Threshold Warnings
  const computedPlateau = currentStep.plateau_pressure != null
    ? currentStep.plateau_pressure
    : (parseFloat(peep) + parseFloat(dp));
  evaluateThresholdToast({
    spo2: parseFloat(spo2),
    driving_pressure: parseFloat(dp),
    rox_index: parseFloat(rox),
    plateau_pressure: computedPlateau,
  });

  // 3. Predictive Risk Gauge & Early Warning Lead-Time Banner
  const risk = currentStep.predicted_risk_xgb != null ? currentStep.predicted_risk_xgb : 0.20;
  updateRiskGauge(risk);
  updateLeadTimeBadge(risk, ts, currentIdx);

  // 3b. Dynamic High-Risk Visual Alarm Banner & Opt-In Web Audio Chime
  evaluateVisualAlarmBanner({
    spo2: parseFloat(spo2),
    driving_pressure: parseFloat(dp),
    rox_index: parseFloat(rox),
    plateau_pressure: computedPlateau,
  }, risk);

  // 3. Clinical Risk Drivers
  renderRiskDrivers(currentStep);

  // 4. Longitudinal Timeseries Chart
  renderChart(ts);

  // 5. Query Adaptive Recommendation
  fetchRecommendation({
    fio2: parseFloat(fio2),
    peep: parseFloat(peep),
    tidal_volume_ml: parseFloat(vt),
    respiratory_rate: parseInt(rr),
    spo2: parseFloat(spo2),
    driving_pressure: parseFloat(dp),
    plateau_pressure: currentStep.plateau_pressure || (parseFloat(peep) + parseFloat(dp)),
    ph: currentStep.ph || 7.40,
    paco2: currentStep.paco2 || 40.0,
    pbw_kg: pbwKg,
    predicted_risk: risk,
    is_ards_or_copd: isArdsOrCopd
  });
}

const RISK_GAUGE_CIRCUMFERENCE = 314.15;

/**
 * Clamps an incoming probability value to the closed interval [0, 1].
 * Invalid, NaN, or non-finite inputs default safely to 0.0.
 */
function clampRiskProbability(risk) {
  const numeric = typeof risk === "number" ? risk : parseFloat(risk);
  if (!Number.isFinite(numeric)) {
    return 0.0;
  }
  return Math.min(1.0, Math.max(0.0, numeric));
}

/**
 * Computes the SVG stroke-dashoffset for a clamped risk probability in [0, 1].
 */
function computeRiskDashOffset(clampedRisk, circumference = RISK_GAUGE_CIRCUMFERENCE) {
  const safeRisk = clampRiskProbability(clampedRisk);
  return Number((circumference - (circumference * safeRisk)).toFixed(2));
}

/**
 * Maps a clamped risk probability to clinical severity tier metadata.
 */
function getRiskGaugeTier(clampedRisk) {
  const safeRisk = clampRiskProbability(clampedRisk);
  if (safeRisk < 0.25) {
    return {
      label: "NORMAL",
      color: "var(--badge-normal-text)",
      badgeClass: "badge badge-normal",
    };
  }
  if (safeRisk < 0.50) {
    return {
      label: "GUARDED",
      color: "#3b82f6",
      badgeClass: "badge badge-supervised",
    };
  }
  if (safeRisk < 0.75) {
    return {
      label: "HIGH RISK",
      color: "var(--badge-warning-text)",
      badgeClass: "badge badge-warning",
    };
  }
  return {
    label: "CRITICAL DETERIORATION",
    color: "var(--badge-critical-text)",
    badgeClass: "badge badge-critical",
  };
}

function updateRiskGauge(risk) {
  const clampedRisk = clampRiskProbability(risk);
  const percent = Math.round(clampedRisk * 100);
  const tier = getRiskGaugeTier(clampedRisk);
  const offset = computeRiskDashOffset(clampedRisk);

  const displayEl = document.getElementById("risk-score-display");
  const badgeEl = document.getElementById("risk-level-badge");
  const circleEl = document.getElementById("risk-circle-prog");

  if (displayEl) {
    displayEl.innerText = `${percent}%`;
    displayEl.style.color = tier.color;
  }

  if (circleEl) {
    circleEl.style.strokeDashoffset = offset;
    circleEl.style.stroke = tier.color;
    const svgEl = typeof circleEl.closest === "function"
      ? circleEl.closest("svg")
      : document.querySelector(".risk-svg");
    if (svgEl) {
      svgEl.setAttribute("role", "progressbar");
      svgEl.setAttribute("aria-valuemin", "0");
      svgEl.setAttribute("aria-valuemax", "100");
      svgEl.setAttribute("aria-valuenow", String(percent));
      svgEl.setAttribute(
        "aria-label",
        `Predicted respiratory deterioration risk: ${percent}% (${tier.label})`
      );
    }
  }

  if (badgeEl) {
    badgeEl.className = tier.badgeClass;
    badgeEl.innerText = tier.label;
  }

  if (typeof dashboardState !== "undefined" && dashboardState && typeof dashboardState.setState === "function") {
    dashboardState.setState({
      currentRisk: clampedRisk,
      currentRiskTier: tier.label,
    });
  }

  return {
    risk: clampedRisk,
    percent,
    offset,
    tier: tier.label,
  };
}

function renderRiskDrivers(step) {
  const container = document.getElementById("patient-risk-drivers");
  container.innerHTML = "";

  const drivers = [];
  if (step.sf_ratio && step.sf_ratio < 220) {
    drivers.push({ name: "SpO2/FiO2 Ratio Decline", val: `${step.sf_ratio.toFixed(0)} (Target > 300)`, severity: "high" });
  }
  if (step.driving_pressure && step.driving_pressure > 14) {
    drivers.push({ name: "Driving Pressure Strain", val: `${step.driving_pressure.toFixed(1)} cmH2O (>14.0)`, severity: "high" });
  }
  if (step.fio2 && step.fio2 >= 0.50) {
    drivers.push({ name: "Elevated Oxygen Fraction", val: `FiO2 ${(step.fio2 * 100).toFixed(0)}%`, severity: "medium" });
  }
  if (step.rox_index && step.rox_index < 4.88) {
    drivers.push({ name: "Low ROX Index", val: `${step.rox_index.toFixed(2)} (<4.88 exhaustion)`, severity: "high" });
  }
  if (step.lactate && step.lactate > 2.0) {
    drivers.push({ name: "Elevated Arterial Lactate", val: `${step.lactate.toFixed(1)} mmol/L`, severity: "medium" });
  }

  if (drivers.length === 0) {
    drivers.push({ name: "Physiological Metrics in Range", val: "Optimal oxygenation & mechanics", severity: "normal" });
  }

  drivers.forEach(d => {
    const row = document.createElement("div");
    row.style.display = "flex";
    row.style.justifyContent = "space-between";
    const color = d.severity === "high" ? "#f87171" : d.severity === "medium" ? "#fbbf24" : "#34d399";
    row.innerHTML = `<span style="color: var(--text-secondary);">${d.name}:</span><strong style="color: ${color}; font-family: var(--font-mono);">${d.val}</strong>`;
    container.appendChild(row);
  });
}

/**
 * Safely maps a clinical observation to a finite number (with optional scaling)
 * or null when missing/non-finite so Chart.js renders gaps cleanly.
 */
function mapFiniteSeriesValue(value, scale = 1.0) {
  if (value === null || value === undefined || value === "") {
    return null;
  }
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return null;
  }
  return Number((numeric * scale).toFixed(2));
}

/**
 * Builds the dual-axis Chart.js configuration for longitudinal multi-parameter
 * vitals rendering (SpO2, FiO2, PEEP, and Driving Pressure).
 */
function buildTimeseriesChartConfig(timeseries) {
  const rows = Array.isArray(timeseries) ? timeseries : [];
  const labels = rows.map((r, idx) => `Hr ${r && r.hour_from_intime != null ? r.hour_from_intime : idx}`);
  const spo2Data = rows.map(r => mapFiniteSeriesValue(r ? r.spo2 : null));
  const fio2Percent = rows.map(r => mapFiniteSeriesValue(r ? r.fio2 : null, 100));
  const peepData = rows.map(r => mapFiniteSeriesValue(r ? r.peep : null));
  const dpData = rows.map(r => mapFiniteSeriesValue(r ? r.driving_pressure : null));

  return {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "SpO2 (%)",
          data: spo2Data,
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.08)",
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true
        },
        {
          label: "FiO2 (%)",
          data: fio2Percent,
          borderColor: "#60a5fa",
          borderWidth: 1.75,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.2,
          spanGaps: true
        },
        {
          label: "PEEP (cmH2O)",
          data: peepData,
          borderColor: "#a78bfa",
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.15,
          spanGaps: true
        },
        {
          label: "Driving Pressure (cmH2O)",
          data: dpData,
          borderColor: "#f87171",
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.2,
          spanGaps: true
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: {
            color: "#94a3b8",
            font: { size: 11 },
            usePointStyle: true,
            pointStyle: "line",
            boxWidth: 22,
            padding: 16
          }
        },
        tooltip: { mode: "index", intersect: false }
      },
      scales: {
        x: {
          ticks: { color: "#8494ab", maxTicksLimit: 9, maxRotation: 0 },
          grid: { display: false },
          border: { color: "rgba(255,255,255,0.08)" }
        },
        y: {
          position: "left",
          min: 60,
          max: 100,
          ticks: { color: "#38bdf8", stepSize: 10 },
          grid: { color: "rgba(255,255,255,0.05)" },
          border: { display: false },
          title: { display: true, text: "Oxygenation (%)", color: "#38bdf8" }
        },
        y1: {
          position: "right",
          min: 0,
          max: 30,
          ticks: { color: "#f87171", stepSize: 5 },
          grid: { drawOnChartArea: false },
          border: { display: false },
          title: { display: true, text: "Pressures (cmH2O)", color: "#f87171" }
        }
      }
    }
  };
}

function renderChart(timeseries) {
  const canvasEl = document.getElementById("patient-timeseries-chart");
  if (!canvasEl) return null;
  const ctx = canvasEl.getContext("2d");

  const durationTagEl = document.getElementById("monitoring-duration-tag");
  if (durationTagEl && Array.isArray(timeseries) && timeseries.length > 0) {
    const firstHr = timeseries[0] && timeseries[0].hour_from_intime != null ? timeseries[0].hour_from_intime : 0;
    const lastRow = timeseries[timeseries.length - 1];
    const lastHr = lastRow && lastRow.hour_from_intime != null ? lastRow.hour_from_intime : timeseries.length - 1;
    durationTagEl.innerText = `Showing Hr ${firstHr} to Hr ${lastHr} (${timeseries.length}h)`;
  }

  const existingTimeseriesChart = dashboardState.getState().charts.timeseriesChart;
  if (existingTimeseriesChart && typeof existingTimeseriesChart.destroy === "function") {
    existingTimeseriesChart.destroy();
  }

  const config = buildTimeseriesChartConfig(timeseries);
  const nextTimeseriesChart = new Chart(ctx, config);

  dashboardState.setState({
    charts: { timeseriesChart: nextTimeseriesChart },
  });
  return nextTimeseriesChart;
}

// -------------------------------------------------------------
// MODULE 2: Adaptive Recommendations & Safety Constraints
// -------------------------------------------------------------
async function fetchRecommendation(payload) {
  try {
    const data = await fetchAdaptiveRecommendation(payload);
    const rec = data.recommendation;

    // Update settings comparison table
    document.getElementById("rec-curr-fio2").innerText = rec.current_settings.fio2.toFixed(2);
    document.getElementById("rec-prop-fio2").innerText = rec.proposed_settings.fio2.toFixed(2);
    formatDelta("rec-delta-fio2", rec.setting_deltas.delta_fio2, "");

    document.getElementById("rec-curr-peep").innerText = rec.current_settings.peep.toFixed(1);
    document.getElementById("rec-prop-peep").innerText = rec.proposed_settings.peep.toFixed(1);
    formatDelta("rec-delta-peep", rec.setting_deltas.delta_peep, "");

    document.getElementById("rec-curr-vt").innerText = Math.round(rec.current_settings.tidal_volume_ml);
    document.getElementById("rec-prop-vt").innerText = Math.round(rec.proposed_settings.tidal_volume_ml);
    formatDelta("rec-delta-vt", rec.setting_deltas.delta_tidal_volume_ml, "");

    document.getElementById("rec-curr-rr").innerText = rec.current_settings.respiratory_rate;
    document.getElementById("rec-prop-rr").innerText = rec.proposed_settings.respiratory_rate;
    formatDelta("rec-delta-rr", rec.setting_deltas.delta_respiratory_rate, "");

    // Safety checks
    updateCheckIcon("chk-plateau", rec.safety_checks.plateau_limit_respected);
    updateCheckIcon("chk-driving", rec.proposed_settings.driving_pressure ? rec.proposed_settings.driving_pressure <= 14 : true);
    updateCheckIcon("chk-vt", rec.safety_checks.vt_per_kg_safe);
    updateCheckIcon("chk-step", rec.safety_checks.max_step_fio2_passed && rec.safety_checks.max_step_peep_passed);

    // Rationale
    document.getElementById("rec-rationale-box").innerHTML = rec.clinical_rationale.map(r => `• ${r}`).join("<br>");

  } catch (err) {
    console.error("Error fetching recommendation:", err);
  }
}

function formatDelta(elId, val, unit) {
  const el = document.getElementById(elId);
  if (val > 0) {
    el.className = "delta-badge delta-pos";
    el.innerText = `+${val}${unit}`;
  } else if (val < 0) {
    el.className = "delta-badge delta-neg";
    el.innerText = `${val}${unit}`;
  } else {
    el.className = "delta-badge delta-zero";
    el.innerText = `0${unit}`;
  }
}

function updateCheckIcon(elId, passed) {
  const el = document.getElementById(elId);
  if (passed) {
    el.className = "check-icon check-pass";
    el.innerHTML = "&check;";
  } else {
    el.className = "check-icon check-fail";
    el.innerHTML = "&times;";
  }
}

let pendingMigrationContext = null;
let lastModalTriggerEl = null;

function collectMigrationComparison() {
  const readText = (id, fallback = "--") => {
    const el = document.getElementById(id);
    return el && el.innerText != null ? String(el.innerText).trim() : fallback;
  };
  return [
    { parameter: "FiO2", current: readText("rec-curr-fio2", "0.35"), proposed: readText("rec-prop-fio2", "0.35") },
    { parameter: "PEEP (cmH2O)", current: readText("rec-curr-peep", "5.0"), proposed: readText("rec-prop-peep", "5.0") },
    { parameter: "Tidal Volume (mL)", current: readText("rec-curr-vt", "450"), proposed: readText("rec-prop-vt", "450") },
    { parameter: "Resp Rate (bpm)", current: readText("rec-curr-rr", "18"), proposed: readText("rec-prop-rr", "18") },
  ];
}

function evaluateModalSafetyStatus() {
  const checkIds = ["chk-plateau", "chk-driving", "chk-vt", "chk-step"];
  const hasFailure = checkIds.some(id => {
    const el = document.getElementById(id);
    return el && el.className && el.className.includes("check-fail");
  });
  return {
    passed: !hasFailure,
    label: hasFailure ? "GUARDRAIL WARNING" : "ALL GUARDRAILS PASSED",
    badgeClass: hasFailure ? "badge badge-critical" : "badge badge-normal",
  };
}

function handleConfirmModalKeydown(event) {
  if (!event) return;
  if (event.key === "Escape") {
    closeConfirmationModal();
  }
}

function openConfirmationModal(actionType) {
  const activeStayId = dashboardState.getState().currentStayId;
  const rows = collectMigrationComparison();
  const safetyStatus = evaluateModalSafetyStatus();

  const propFio2 = parseFloat(rows[0].proposed);
  const propPeep = parseFloat(rows[1].proposed);
  const propVt = parseFloat(rows[2].proposed);
  const propRr = parseInt(rows[3].proposed, 10);

  pendingMigrationContext = {
    stayId: activeStayId,
    actionType: actionType || "APPROVE",
    appliedSettings: {
      fio2: Number.isFinite(propFio2) ? propFio2 : 0.35,
      peep: Number.isFinite(propPeep) ? propPeep : 5.0,
      tidal_volume_ml: Number.isFinite(propVt) ? propVt : 450,
      respiratory_rate: Number.isFinite(propRr) ? propRr : 18,
    },
    rows,
    safetyStatus,
  };

  const modalEl = document.getElementById("clinician-confirm-modal");
  const tbodyEl = document.getElementById("confirm-modal-settings-body");
  const safetyBadgeEl = document.getElementById("confirm-modal-safety-badge");
  const titleEl = document.getElementById("confirm-modal-title");

  if (titleEl) {
    titleEl.innerText = actionType === "OVERRIDE"
      ? "Confirm Clinician Override Migration"
      : "Confirm Ventilator Setting Migration";
  }

  if (safetyBadgeEl) {
    safetyBadgeEl.className = safetyStatus.badgeClass;
    safetyBadgeEl.innerText = safetyStatus.label;
  }

  if (tbodyEl) {
    tbodyEl.innerHTML = "";
    rows.forEach(item => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${escapeHtml(item.parameter)}</td>
        <td>${escapeHtml(item.current)}</td>
        <td style="color: var(--accent-cyan); font-weight: 700;">${escapeHtml(item.proposed)}</td>
      `;
      tbodyEl.appendChild(tr);
    });
  }

  lastModalTriggerEl = typeof document !== "undefined" ? document.activeElement : null;
  if (modalEl) {
    modalEl.classList.remove("modal-hidden");
    modalEl.setAttribute("aria-hidden", "false");
  }
  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("keydown", handleConfirmModalKeydown);
  }
  const applyBtn = document.getElementById("btn-confirm-apply");
  if (applyBtn && typeof applyBtn.focus === "function") {
    applyBtn.focus();
  }
  return pendingMigrationContext;
}

function closeConfirmationModal() {
  const modalEl = document.getElementById("clinician-confirm-modal");
  if (modalEl) {
    modalEl.classList.add("modal-hidden");
    modalEl.setAttribute("aria-hidden", "true");
  }
  pendingMigrationContext = null;
  if (typeof document !== "undefined" && typeof document.removeEventListener === "function") {
    document.removeEventListener("keydown", handleConfirmModalKeydown);
  }
  if (lastModalTriggerEl && typeof lastModalTriggerEl.focus === "function") {
    lastModalTriggerEl.focus();
  }
  lastModalTriggerEl = null;
}

async function executeSettingMigration(migrationCtx) {
  if (!migrationCtx || !migrationCtx.stayId) return null;
  try {
    const result = await postClinicianActionLog({
      stay_id: parseInt(migrationCtx.stayId, 10),
      action_type: migrationCtx.actionType,
      applied_settings: migrationCtx.appliedSettings,
      clinician_notes: `Clinician confirmed ${migrationCtx.actionType} at bed station.`,
    });
    showToast(result.message || "Ventilator setting migration logged.");
    return result;
  } catch (err) {
    console.error("Error logging action:", err);
    return null;
  }
}

async function confirmPendingMigration() {
  const ctx = pendingMigrationContext;
  closeConfirmationModal();
  if (!ctx) return null;
  return executeSettingMigration(ctx);
}

async function applyRecommendation(actionType) {
  const activeStayId = dashboardState.getState().currentStayId;
  if (!activeStayId) return null;
  return openConfirmationModal(actionType);
}

function toggleAutonomousMode() {
  const nextAutonomous = !dashboardState.getState().autonomousMode;
  dashboardState.setState({ autonomousMode: nextAutonomous });
  const statusEl = document.getElementById("auto-mode-status");
  if (nextAutonomous) {
    statusEl.innerText = "ACTIVE (SIM)";
    statusEl.style.color = "var(--accent-cyan)";
    showToast("Autonomous research mode enabled in controlled sandbox.");
  } else {
    statusEl.innerText = "OFF";
    statusEl.style.color = "var(--accent-emerald)";
    showToast("Autonomous mode disabled. Clinician sign-off required.");
  }
}

function openModifyModal() {
  showToast("Modify Settings Panel: Clinician parameter slider active.");
}

// -------------------------------------------------------------
// MODULE 3: Benchmarks & Explainability
// -------------------------------------------------------------
const BENCHMARK_PREFERRED_ORDER = [
  "Logistic Regression",
  "Random Forest",
  "LightGBM",
  "XGBoost",
];

const BENCHMARK_CURVE_PALETTE = {
  "XGBoost": { color: "#00f2fe", width: 2.5, dash: [] },
  "LightGBM": { color: "#3b82f6", width: 2, dash: [] },
  "Random Forest": { color: "#10b981", width: 1.75, dash: [3, 3] },
  "Logistic Regression": { color: "#94a3b8", width: 1.5, dash: [5, 5] },
};

function formatBenchmarkMetric(value, decimals = 4, asPercent = false) {
  const num = typeof value === "number" ? value : parseFloat(value);
  if (!Number.isFinite(num)) {
    return "--";
  }
  if (asPercent) {
    return `${(num * 100).toFixed(decimals)}%`;
  }
  return num.toFixed(decimals);
}

function formatMetricWithStd(value, stdValue, decimals = 4) {
  const base = formatBenchmarkMetric(value, decimals, false);
  if (base === "--") {
    return base;
  }
  const stdNum = typeof stdValue === "number" ? stdValue : parseFloat(stdValue);
  if (!Number.isFinite(stdNum)) {
    return base;
  }
  return `${base} &plusmn; ${stdNum.toFixed(decimals)}`;
}

function getAvailableBenchmarkModels(data) {
  if (!data || typeof data !== "object") {
    return [];
  }
  const seen = new Set();
  const ordered = [];

  BENCHMARK_PREFERRED_ORDER.forEach(name => {
    const entry = data[name];
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      seen.add(name);
      ordered.push(name);
    }
  });

  Object.keys(data).forEach(key => {
    if (seen.has(key)) return;
    const entry = data[key];
    if (
      entry &&
      typeof entry === "object" &&
      !Array.isArray(entry) &&
      (entry.auroc != null || entry.auprc != null || entry.f1 != null || entry.brier != null)
    ) {
      ordered.push(key);
    }
  });

  return ordered;
}

function findTopBenchmarkModel(data, modelNames = null) {
  const candidates = Array.isArray(modelNames) ? modelNames : getAvailableBenchmarkModels(data);
  let bestName = null;
  let bestAuroc = -Infinity;

  candidates.forEach(name => {
    const m = data && data[name];
    const score = m && m.auroc != null ? parseFloat(m.auroc) : NaN;
    if (Number.isFinite(score) && score > bestAuroc) {
      bestAuroc = score;
      bestName = name;
    }
  });

  return bestName;
}

function cleanupBenchmarkCharts() {
  const charts = (dashboardState.getState().charts) || {};
  if (charts.rocChart && typeof charts.rocChart.destroy === "function") {
    charts.rocChart.destroy();
  }
  if (charts.featureImportanceChart && typeof charts.featureImportanceChart.destroy === "function") {
    charts.featureImportanceChart.destroy();
  }
  dashboardState.setState({
    charts: {
      rocChart: null,
      featureImportanceChart: null,
    },
  });
}

function renderBenchmarkFallback(message = "Benchmark metrics unavailable.") {
  const tbody = document.getElementById("benchmark-table-body");
  if (tbody) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-muted); padding: 1rem;">${escapeHtml(message)}</td></tr>`;
  }
  const featContainer = document.getElementById("feature-importance-bars");
  if (featContainer) {
    featContainer.innerHTML = `<div style="color: var(--text-muted); font-size: 0.85rem;">${escapeHtml(message)}</div>`;
  }
  cleanupBenchmarkCharts();
}

function renderBenchmarkTable(data) {
  const tbody = document.getElementById("benchmark-table-body");
  if (!tbody) return [];

  tbody.innerHTML = "";
  const models = getAvailableBenchmarkModels(data);
  if (models.length === 0) {
    renderBenchmarkFallback("No benchmark model metrics returned by /api/benchmark.");
    return [];
  }

  const topModel = findTopBenchmarkModel(data, models);

  models.forEach(mName => {
    const m = data[mName] || {};
    const row = document.createElement("tr");
    const isBest = mName === topModel;
    const bestBadge = isBest ? ' <span class="badge badge-cyan" style="margin-left: 0.35rem; font-size: 0.65rem;">TOP</span>' : "";
    const aurocTxt = formatMetricWithStd(m.auroc, m.auroc_std, 4);
    const auprcTxt = formatMetricWithStd(m.auprc, m.auprc_std, 4);
    const sensTxt = formatBenchmarkMetric(m.sensitivity, 1, true);
    const specTxt = formatBenchmarkMetric(m.specificity, 1, true);
    const precTxt = formatBenchmarkMetric(m.precision, 1, true);
    const f1Txt = formatBenchmarkMetric(m.f1, 4, false);
    const brierRaw = m.brier_calibrated != null ? m.brier_calibrated : m.brier;
    const brierTxt = formatBenchmarkMetric(brierRaw, 4, false);
    const calSuffix = m.brier_calibrated != null ? ' <span style="font-size: 0.68rem; color: var(--text-muted);">(cal)</span>' : "";

    row.innerHTML = `
      <td style="font-weight: 600; color: #fff;">${escapeHtml(mName)}${bestBadge}</td>
      <td class="${isBest ? "highlight-best" : ""}">${aurocTxt}</td>
      <td class="${isBest ? "highlight-best" : ""}">${auprcTxt}</td>
      <td>${sensTxt}</td>
      <td class="${isBest ? "highlight-best" : ""}">${specTxt}</td>
      <td>${precTxt}</td>
      <td>${f1Txt}</td>
      <td>${brierTxt}${calSuffix}</td>
    `;
    tbody.appendChild(row);
  });

  return models;
}

async function loadBenchmarks() {
  try {
    const data = await fetchBenchmarkMetrics();
    const models = getAvailableBenchmarkModels(data);
    if (models.length === 0) {
      renderBenchmarkFallback("No benchmark model metrics available.");
      return null;
    }

    renderBenchmarkTable(data);
    renderRocChart(data);
    renderFeatureImportance(data.top_features);
    return data;
  } catch (err) {
    console.error("Error loading benchmark:", err);
    renderBenchmarkFallback("Unable to load benchmark metrics from /api/benchmark.");
    return null;
  }
}

function renderRocChart(data) {
  const existingRocChart = dashboardState.getState().charts.rocChart;
  if (existingRocChart && typeof existingRocChart.destroy === "function") {
    existingRocChart.destroy();
  }
  dashboardState.setState({ charts: { rocChart: null } });

  const canvas = document.getElementById("roc-chart");
  if (!canvas || typeof canvas.getContext !== "function") return null;
  const ctx = canvas.getContext("2d");
  if (!ctx || typeof Chart === "undefined") return null;

  const models = getAvailableBenchmarkModels(data);
  const datasets = [];
  models.forEach((mName, idx) => {
    const m = data[mName];
    const roc = m && m.roc_curve;
    if (!roc || !Array.isArray(roc.fpr) || !Array.isArray(roc.tpr)) return;
    const style = BENCHMARK_CURVE_PALETTE[mName] || {
      color: idx % 2 === 0 ? "#38bdf8" : "#a78bfa",
      width: 1.75,
      dash: [],
    };
    const aucTxt = formatBenchmarkMetric(m.auroc, 4, false);
    datasets.push({
      label: `${mName} (AUC = ${aucTxt})`,
      data: roc.fpr.map((x, i) => ({ x: x, y: roc.tpr[i] })),
      borderColor: style.color,
      borderWidth: style.width,
      borderDash: style.dash,
      tension: 0.1,
    });
  });

  const nextRocChart = new Chart(ctx, {
    type: "line",
    data: { datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 10 } } },
      },
      scales: {
        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate (1 - Specificity)", color: "#64748b" }, ticks: { color: "#64748b" } },
        y: { type: "linear", min: 0, max: 1, title: { display: true, text: "True Positive Rate (Sensitivity)", color: "#64748b" }, ticks: { color: "#64748b" } },
      },
    },
  });

  dashboardState.setState({
    charts: { rocChart: nextRocChart },
  });
  return nextRocChart;
}

function renderFeatureImportance(features) {
  const existingFeatChart = dashboardState.getState().charts.featureImportanceChart;
  if (existingFeatChart && typeof existingFeatChart.destroy === "function") {
    existingFeatChart.destroy();
  }
  dashboardState.setState({ charts: { featureImportanceChart: null } });

  const container = document.getElementById("feature-importance-bars");
  if (!container) return;
  container.innerHTML = "";
  if (!Array.isArray(features) || features.length === 0) {
    container.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">No feature importance data available.</div>';
    return;
  }

  const maxImp = Math.max(
    ...features.map(f => (f && Number.isFinite(Number(f.importance)) ? Number(f.importance) : 0)),
    1e-9
  );

  features.slice(0, 10).forEach(f => {
    const impVal = f && Number.isFinite(Number(f.importance)) ? Number(f.importance) : 0;
    const featLabel = f && f.feature != null ? String(f.feature) : "unknown";
    const row = document.createElement("div");
    row.className = "feature-bar-row";
    const percent = Math.min(100, Math.max(0, (impVal / maxImp) * 100)).toFixed(0);
    row.innerHTML = `
      <div class="feature-name" title="${escapeHtml(featLabel)}">${escapeHtml(featLabel)}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width: ${percent}%;"></div>
      </div>
      <div class="bar-value">${impVal.toFixed(3)}</div>
    `;
    container.appendChild(row);
  });
}

// -------------------------------------------------------------
// MODULE 4: Physiological Respiratory Simulator
// -------------------------------------------------------------
async function loadSimulation() {
  await runLiveSimulation();
}

async function runLiveSimulation() {
  const durationEl = document.getElementById("slider-duration");
  const duration = durationEl ? parseInt(durationEl.value, 10) : 24;

  try {
    const data = await postSimulationRun({ total_steps: duration });

    renderSimulationCharts(data);
    renderSimulationSummary(data.summary);
    showToast("Simulation execution completed.");
  } catch (err) {
    console.error("Error executing simulation:", err);
  }
}

function _buildSimulationDualAxisOptions(yTitle, yMin, yMax, yColor, y1Title, y1Min, y1Max, y1Color) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        labels: {
          color: "#94a3b8",
          font: { size: 11 },
          usePointStyle: true,
          pointStyle: "line",
          boxWidth: 22,
          padding: 14,
        },
      },
      tooltip: { mode: "index", intersect: false },
    },
    scales: {
      x: {
        ticks: { color: "#8494ab", maxTicksLimit: 12, maxRotation: 0 },
        grid: { display: false },
        border: { color: "rgba(255,255,255,0.08)" },
      },
      y: {
        position: "left",
        min: yMin,
        max: yMax,
        ticks: { color: yColor },
        grid: { color: "rgba(255,255,255,0.05)" },
        border: { display: false },
        title: { display: true, text: yTitle, color: yColor },
      },
      y1: {
        position: "right",
        min: y1Min,
        max: y1Max,
        ticks: { color: y1Color },
        grid: { drawOnChartArea: false },
        border: { display: false },
        title: { display: true, text: y1Title, color: y1Color },
      },
    },
  };
}

function _extractSimulationLabels(data) {
  const fixedRows = data && Array.isArray(data.fixed_history) ? data.fixed_history : [];
  const adaptiveRows = data && Array.isArray(data.adaptive_history) ? data.adaptive_history : [];
  const source = fixedRows.length >= adaptiveRows.length ? fixedRows : adaptiveRows;
  return source.map((r, idx) => `Hr ${r && r.hour != null ? r.hour : idx}`);
}

/**
 * Builds the combined 4-parameter Chart.js dual-axis configuration comparing
 * Fixed vs AI Adaptive simulation trajectories across SpO2/FiO2 (left axis y)
 * and PEEP/Driving Pressure (right axis y1).
 */
function buildSimulationDualAxisConfig(data) {
  const fixedRows = data && Array.isArray(data.fixed_history) ? data.fixed_history : [];
  const adaptiveRows = data && Array.isArray(data.adaptive_history) ? data.adaptive_history : [];
  const labels = _extractSimulationLabels(data);

  return {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "AI-Adaptive SpO2 (%)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.spo2 : null)),
          borderColor: "#10b981",
          borderWidth: 2.5,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "Fixed Settings SpO2 (%)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.spo2 : null)),
          borderColor: "#ef4444",
          borderWidth: 2,
          borderDash: [5, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive FiO2 (%)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.fio2 : null, 100)),
          borderColor: "#38bdf8",
          borderWidth: 1.75,
          borderDash: [3, 3],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.2,
          spanGaps: true,
        },
        {
          label: "Fixed Settings FiO2 (%)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.fio2 : null, 100)),
          borderColor: "#fb923c",
          borderWidth: 1.5,
          borderDash: [3, 3],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.2,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive Driving Pressure (cmH2O)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.driving_pressure : null)),
          borderColor: "#34d399",
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.2,
          spanGaps: true,
        },
        {
          label: "Fixed Settings Driving Pressure (cmH2O)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.driving_pressure : null)),
          borderColor: "#f87171",
          borderWidth: 2,
          borderDash: [5, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.2,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive PEEP (cmH2O)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.peep : null)),
          borderColor: "#a78bfa",
          borderWidth: 1.75,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.15,
          spanGaps: true,
        },
        {
          label: "Fixed Settings PEEP (cmH2O)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.peep : null)),
          borderColor: "#94a3b8",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.15,
          spanGaps: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      ..._buildSimulationDualAxisOptions(
        "Oxygenation & FiO2 (%)",
        20,
        100,
        "#38bdf8",
        "PEEP & Driving Pressure (cmH2O)",
        0,
        30,
        "#f87171"
      ),
    },
  };
}

/**
 * Builds dual-axis Chart.js configuration for SpO2 (%) vs FiO2 (%) across
 * Fixed Standard vs AI-Adaptive ventilator arms.
 */
function buildSimulationOxygenationChartConfig(data) {
  const fixedRows = data && Array.isArray(data.fixed_history) ? data.fixed_history : [];
  const adaptiveRows = data && Array.isArray(data.adaptive_history) ? data.adaptive_history : [];
  const labels = _extractSimulationLabels(data);

  return {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Fixed Settings Arm (SpO2 %)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.spo2 : null)),
          borderColor: "#ef4444",
          borderWidth: 2.25,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive Arm (SpO2 %)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.spo2 : null)),
          borderColor: "#10b981",
          borderWidth: 2.5,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "Fixed Settings Arm (FiO2 %)",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.fio2 : null, 100)),
          borderColor: "#fb923c",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.2,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive Arm (FiO2 %)",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.fio2 : null, 100)),
          borderColor: "#38bdf8",
          borderWidth: 1.75,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.2,
          spanGaps: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      ..._buildSimulationDualAxisOptions(
        "SpO2 (%)",
        75,
        100,
        "#10b981",
        "FiO2 (%)",
        20,
        100,
        "#38bdf8"
      ),
    },
  };
}

/**
 * Builds dual-axis Chart.js configuration for Driving Pressure vs PEEP across
 * Fixed Standard vs AI-Adaptive ventilator arms.
 */
function buildSimulationPressureChartConfig(data) {
  const fixedRows = data && Array.isArray(data.fixed_history) ? data.fixed_history : [];
  const adaptiveRows = data && Array.isArray(data.adaptive_history) ? data.adaptive_history : [];
  const labels = _extractSimulationLabels(data);

  return {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Fixed Settings Driving Pressure",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.driving_pressure : null)),
          borderColor: "#ef4444",
          borderWidth: 2.25,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive Driving Pressure",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.vitals ? r.vitals.driving_pressure : null)),
          borderColor: "#10b981",
          borderWidth: 2.5,
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y",
          tension: 0.25,
          spanGaps: true,
        },
        {
          label: "Fixed Settings PEEP",
          data: fixedRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.peep : null)),
          borderColor: "#94a3b8",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.15,
          spanGaps: true,
        },
        {
          label: "AI-Adaptive PEEP",
          data: adaptiveRows.map(r => mapFiniteSeriesValue(r && r.settings ? r.settings.peep : null)),
          borderColor: "#a78bfa",
          borderWidth: 1.75,
          borderDash: [4, 4],
          pointRadius: 0,
          pointHoverRadius: 4,
          yAxisID: "y1",
          tension: 0.15,
          spanGaps: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      ..._buildSimulationDualAxisOptions(
        "Driving Pressure (cmH2O)",
        0,
        26,
        "#f87171",
        "PEEP (cmH2O)",
        0,
        26,
        "#a78bfa"
      ),
    },
  };
}

/**
 * Destroys any active Chart.js simulation chart instances registered in
 * TelemetryStore before re-rendering updated trajectories.
 */
function cleanupSimulationCharts() {
  const charts = (dashboardState.getState().charts) || {};
  ["simSpo2Chart", "simDpChart", "simDualAxisChart"].forEach(key => {
    if (charts[key] && typeof charts[key].destroy === "function") {
      charts[key].destroy();
    }
  });
  return dashboardState.setState({
    charts: {
      simSpo2Chart: null,
      simDpChart: null,
      simDualAxisChart: null,
    },
  });
}

function renderSimulationCharts(data) {
  cleanupSimulationCharts();

  const spo2Canvas = document.getElementById("sim-spo2-chart");
  const dpCanvas = document.getElementById("sim-dp-chart");
  const dualCanvas = document.getElementById("sim-dual-axis-chart");

  const nextSimSpo2Chart = spo2Canvas
    ? new Chart(spo2Canvas.getContext("2d"), buildSimulationOxygenationChartConfig(data))
    : null;

  const nextSimDpChart = dpCanvas
    ? new Chart(dpCanvas.getContext("2d"), buildSimulationPressureChartConfig(data))
    : null;

  const nextSimDualAxisChart = dualCanvas
    ? new Chart(dualCanvas.getContext("2d"), buildSimulationDualAxisConfig(data))
    : null;

  dashboardState.setState({
    charts: {
      simSpo2Chart: nextSimSpo2Chart,
      simDpChart: nextSimDpChart,
      simDualAxisChart: nextSimDualAxisChart,
    },
  });

  return {
    simSpo2Chart: nextSimSpo2Chart,
    simDpChart: nextSimDpChart,
    simDualAxisChart: nextSimDualAxisChart,
  };
}

function renderSimulationSummary(summary) {
  if (!summary || !summary.fixed_strategy || !summary.adaptive_strategy) {
    return;
  }
  const f = summary.fixed_strategy;
  const a = summary.adaptive_strategy;

  const fixedMinSpo2El = document.getElementById("sim-fixed-min-spo2");
  const fixedMaxDpEl = document.getElementById("sim-fixed-max-dp");
  const fixedStrainEl = document.getElementById("sim-fixed-strain-hrs");
  const adaptMinSpo2El = document.getElementById("sim-adapt-min-spo2");
  const adaptMaxDpEl = document.getElementById("sim-adapt-max-dp");
  const adaptHypoxEl = document.getElementById("sim-adapt-hypox-hrs");

  if (fixedMinSpo2El) fixedMinSpo2El.innerText = `${f.min_spo2}%`;
  if (fixedMaxDpEl) fixedMaxDpEl.innerText = `${f.max_driving_pressure} cmH2O`;
  if (fixedStrainEl) fixedStrainEl.innerText = `${f.hours_in_high_driving_pressure} Hours`;

  if (adaptMinSpo2El) adaptMinSpo2El.innerText = `${a.min_spo2}%`;
  if (adaptMaxDpEl) adaptMaxDpEl.innerText = `${a.max_driving_pressure} cmH2O`;
  if (adaptHypoxEl) adaptHypoxEl.innerText = `${a.hours_in_hypoxemia} Hours`;
}

function updateSimSeverity(val) {
  const label = document.getElementById("sim-severity-val");
  if (!label) return;
  if (val < 0.5) label.innerText = "Mild Lung Injury";
  else if (val < 0.8) label.innerText = "Moderate ARDS";
  else label.innerText = "Acute Severe ARDS";
}

/**
 * Toggles opt-in Web Audio API clinical alert synthesis (muted by default).
 */
function toggleAlertSound() {
  const nextEnabled = !dashboardState.getState().alertSoundEnabled;
  dashboardState.setState({ alertSoundEnabled: nextEnabled });

  const btn = document.getElementById("btn-alert-sound-toggle");
  const label = document.getElementById("alert-sound-label");
  if (btn) {
    btn.setAttribute("aria-pressed", nextEnabled ? "true" : "false");
    btn.setAttribute(
      "aria-label",
      nextEnabled
        ? "Toggle clinical alert sound (currently enabled)"
        : "Toggle clinical alert sound (currently muted)"
    );
    btn.classList.toggle("sound-enabled", nextEnabled);
  }
  if (label) {
    label.innerText = nextEnabled ? "Audio: ON" : "Audio: MUTED";
  }
  if (nextEnabled) {
    playAlertTone("normal");
    showToast("Clinical alert audio enabled.", "supervised");
  } else {
    showToast("Clinical alert audio muted.", "normal");
  }
  return nextEnabled;
}

/**
 * Synthesizes a subtle clinical alert tone via Web Audio API only when
 * explicitly enabled by the clinician (no external audio assets).
 */
function playAlertTone(severity = "warning") {
  if (!dashboardState.getState().alertSoundEnabled) {
    return false;
  }
  const AudioCtx = typeof window !== "undefined"
    ? (window.AudioContext || window.webkitAudioContext)
    : null;
  if (!AudioCtx) {
    return false;
  }

  try {
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = severity === "critical" ? "triangle" : "sine";
    osc.frequency.setValueAtTime(severity === "critical" ? 880 : 660, ctx.currentTime);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.3);
    return true;
  } catch (err) {
    console.warn("Web Audio alert synthesis skipped:", err);
    return false;
  }
}

/**
 * Evaluates risk and telemetry thresholds to render or clear the visual alarm banner.
 */
function evaluateVisualAlarmBanner(telemetry, risk) {
  const safeRisk = clampRiskProbability(risk);
  const spo2 = telemetry && telemetry.spo2 != null ? parseFloat(telemetry.spo2) : null;
  const dp = telemetry && telemetry.driving_pressure != null ? parseFloat(telemetry.driving_pressure) : null;
  const rox = telemetry && telemetry.rox_index != null ? parseFloat(telemetry.rox_index) : null;
  const plateau = telemetry && telemetry.plateau_pressure != null ? parseFloat(telemetry.plateau_pressure) : null;

  let alarm = null;
  if (safeRisk >= 0.75 || (spo2 !== null && spo2 < 90.0) || (plateau !== null && plateau > 30.0) || (rox !== null && rox < 4.88)) {
    alarm = {
      key: "critical_deterioration",
      severity: "critical",
      badgeText: "CRITICAL ALARM",
      message: `High-risk respiratory deterioration alert (Risk ${Math.round(safeRisk * 100)}%, SpO2 ${spo2 != null ? spo2.toFixed(1) : "--"}%, DeltaP ${dp != null ? dp.toFixed(1) : "--"} cmH2O).`,
    };
  } else if (safeRisk >= 0.50 || (dp !== null && dp > 14.0)) {
    alarm = {
      key: "warning_threshold",
      severity: "warning",
      badgeText: "WARNING ALERT",
      message: `Elevated clinical risk or lung strain detected (Risk ${Math.round(safeRisk * 100)}%, DeltaP ${dp != null ? dp.toFixed(1) : "--"} cmH2O).`,
    };
  }

  const prevAlarm = dashboardState.getState().activeAlarm;
  const dismissed = dashboardState.getState().alarmBannerDismissed;

  if (!alarm) {
    dashboardState.setState({ activeAlarm: null, alarmBannerDismissed: false });
    renderAlarmBanner(null);
    return null;
  }

  const isNewAlarm = !prevAlarm || prevAlarm.key !== alarm.key;
  if (isNewAlarm) {
    dashboardState.setState({ activeAlarm: alarm, alarmBannerDismissed: false });
    renderAlarmBanner(alarm);
    playAlertTone(alarm.severity);
  } else if (!dismissed) {
    dashboardState.setState({ activeAlarm: alarm });
    renderAlarmBanner(alarm);
  }
  return alarm;
}

function renderAlarmBanner(alarm) {
  const banner = document.getElementById("clinical-alarm-banner");
  const severityEl = document.getElementById("alarm-banner-severity");
  const messageEl = document.getElementById("alarm-banner-message");
  if (!banner || !severityEl || !messageEl) return;

  if (!alarm) {
    banner.className = "alarm-banner alarm-hidden";
    return;
  }

  banner.className = `alarm-banner alarm-banner-${alarm.severity}`;
  severityEl.className = alarm.severity === "critical" ? "badge badge-critical" : "badge badge-warning";
  severityEl.innerText = alarm.badgeText;
  messageEl.innerText = alarm.message;
}

function dismissAlarmBanner() {
  dashboardState.setState({ alarmBannerDismissed: true });
  renderAlarmBanner(null);
}

// -------------------------------------------------------------
// MODULE 5: Patient-ID Respiratory Screening & Disease Breakdown
// -------------------------------------------------------------
function escapeHtml(text) {
  if (text == null) return "";
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function loadDiagnosisSubjects() {
  const datalist = document.getElementById("screening-subject-list");
  if (!datalist) return;
  try {
    const res = await fetch("/api/diagnosis-patients");
    if (!res.ok) return;
    const data = await res.json();
    datalist.innerHTML = "";
    (data.patients || []).forEach(p => {
      const opt = document.createElement("option");
      opt.value = String(p.subject_id);
      opt.label = `Subject ${p.subject_id} (${p.age}y ${p.gender}, ${p.stay_count} ICU stay${p.stay_count > 1 ? "s" : ""})`;
      datalist.appendChild(opt);
    });
  } catch (err) {
    console.error("Error loading diagnosis subjects:", err);
  }
}

async function analyzePatientById(presetSubjectId = null) {
  const inputEl = document.getElementById("screening-subject-input");
  const bannerEl = document.getElementById("screening-status-banner");
  const containerEl = document.getElementById("screening-results-container");
  if (!inputEl || !bannerEl || !containerEl) return;

  if (presetSubjectId !== null && presetSubjectId !== undefined) {
    inputEl.value = String(presetSubjectId);
  }
  const rawSubject = String(inputEl.value || "").trim();
  const parsedId = parseInt(rawSubject, 10);
  if (!rawSubject || Number.isNaN(parsedId)) {
    bannerEl.className = "screening-status-banner status-error";
    bannerEl.innerText = "Enter a valid numeric Patient Subject ID (for example: 10026255).";
    return;
  }

  const reqKey = String(parsedId);
  dashboardState.setState({
    requestedDiagnosisSubjectId: reqKey,
    diagnosisLoading: true,
  });

  bannerEl.className = "screening-status-banner status-loading";
  bannerEl.innerText = `Running leave-one-patient-out Stage 1-3 inference for Subject #${reqKey} (pure physiological vitals/ABGs/ventilator parameters)...`;

  try {
    const res = await fetch(`/api/patient-diagnosis/${parsedId}`);
    const payload = await res.json();

    if (String(dashboardState.getState().requestedDiagnosisSubjectId) !== reqKey) {
      return;
    }

    if (!res.ok) {
      dashboardState.setState({ diagnosisLoading: false });
      bannerEl.className = "screening-status-banner status-error";
      bannerEl.innerText = payload.detail || `Patient Subject ID ${reqKey} not found.`;
      containerEl.innerHTML = "";
      return;
    }

    dashboardState.setState({
      diagnosisLoading: false,
      diagnosisReport: payload,
      lastUpdatedAt: new Date().toISOString(),
    });
    bannerEl.className = "screening-status-banner status-ready";
    bannerEl.innerText = `Completed zero-leakage physiological screening across ${payload.stays_evaluated} ICU stay(s) for Subject #${payload.subject_id} using ${payload.feature_isolation.physiological_feature_count} physiological features.`;
    renderPatientDiagnosisReport(payload);
  } catch (err) {
    if (String(dashboardState.getState().requestedDiagnosisSubjectId) === reqKey) {
      dashboardState.setState({ diagnosisLoading: false });
    }
    bannerEl.className = "screening-status-banner status-error";
    bannerEl.innerText = "Error executing patient diagnosis request. Verify server logs.";
    console.error("Error in analyzePatientById:", err);
  }
}

function renderPatientDiagnosisReport(report) {
  const container = document.getElementById("screening-results-container");
  if (!container) return;
  container.innerHTML = "";

  (report.stays || []).forEach(st => {
    const s1 = st.stage1_respiratory_screening || {};
    const bd = st.stage1_disease_breakdown || {};
    const gt = st.mimic_ground_truth_comparison || {};
    const s2 = st.stage2_failure_risk || {};
    const recs = st.stage3_ventilator_recommendations || [];

    const detected = Boolean(s1.respiratory_issue_detected);
    const screenBadgeClass = detected ? "badge-critical" : "badge-normal";
    const screenLabel = detected ? "YES - RESPIRATORY ISSUE" : "NO - NON-RESPIRATORY";
    const verdictIsMatch = String(s1.verdict_vs_mimic_icd || "").startsWith("MATCH");
    const verdictBadgeClass = verdictIsMatch ? "badge-emerald" : "badge-amber";

    const driversHtml = (bd.clinical_drivers || [])
      .map(d => `<li>${escapeHtml(d)}</li>`)
      .join("");

    const condProbs = bd.conditional_respiratory_probabilities || {};
    const probBarsHtml = Object.entries(condProbs)
      .map(([cls, prob]) => {
        const pct = Math.max(0, Math.min(100, (prob * 100))).toFixed(1);
        return `
          <div class="screening-prob-row">
            <span class="screening-prob-label">${escapeHtml(cls)}</span>
            <div class="screening-prob-track">
              <div class="screening-prob-fill" style="width: ${pct}%;"></div>
            </div>
            <span class="screening-prob-val">${pct}%</span>
          </div>
        `;
      })
      .join("");

    const icds = gt.respiratory_and_thoracic_icds || [];
    const icdRowsHtml = icds.length > 0
      ? icds
          .map(rec => `
            <tr>
              <td><code>${escapeHtml(rec.icd_code)}</code></td>
              <td>${escapeHtml(rec.long_title)}</td>
              <td><span class="badge badge-cyan badge-sm">${escapeHtml(rec.category)}</span></td>
            </tr>
          `)
          .join("")
      : `<tr><td colspan="3" style="color: var(--text-muted);">No respiratory or thoracic ICD codes recorded (Non-Respiratory ICU stay).</td></tr>`;

    const ventRowsHtml = recs
      .map(v => {
        const cur = v.current_settings || {};
        const prop = v.proposed_settings || {};
        return `
          <div class="screening-vent-row">
            <div>
              <strong>${escapeHtml(v.case)}</strong> (@ ${escapeHtml(v.hour_from_intime)}h)
              <span class="badge badge-sm ${v.urgency_level === "CRITICAL" ? "badge-critical" : "badge-normal"}">${escapeHtml(v.urgency_level)}</span>
              <span class="badge badge-sm ${v.all_safety_passed ? "badge-emerald" : "badge-amber"}">Safety: ${v.all_safety_passed ? "PASS" : "CHECK"}</span>
            </div>
            <div class="screening-vent-settings">
              FiO2 <code>${Number(cur.fio2 || 0).toFixed(2)} -&gt; ${Number(prop.fio2 || 0).toFixed(2)}</code> |
              PEEP <code>${Number(cur.peep || 0).toFixed(1)} -&gt; ${Number(prop.peep || 0).toFixed(1)}</code> |
              Vt <code>${Math.round(cur.tidal_volume_ml || 0)} -&gt; ${Math.round(prop.tidal_volume_ml || 0)} mL</code>
            </div>
          </div>
        `;
      })
      .join("");

    const card = document.createElement("article");
    card.className = "glass-card screening-stay-card";
    card.innerHTML = `
      <div class="card-header">
        <h3 class="card-title">
          ICU Stay #${escapeHtml(st.stay_id)} (hadm_id=${escapeHtml(st.hadm_id)})
        </h3>
        <div class="patient-chips">
          <span class="badge badge-blue">${escapeHtml(st.age)}y | ${escapeHtml(st.gender)} | PBW ${escapeHtml(st.pbw_kg)} kg</span>
          <span class="badge badge-cyan">${escapeHtml(st.total_icu_hours)} ICU Hours</span>
        </div>
      </div>

      <div class="screening-steps-grid">
        <div class="screening-step-panel">
          <div class="screening-step-title">STEP 1: Pure-Physiology Screening</div>
          <div style="display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.5rem 0;">
            <span class="badge ${screenBadgeClass}">${screenLabel}</span>
            <span class="badge ${verdictBadgeClass}">${escapeHtml(s1.verdict_vs_mimic_icd)}</span>
          </div>
          <div class="screening-meta-line">
            Ensemble Screening Prob: <strong>${(Number(s1.ensemble_probability || 0) * 100).toFixed(1)}%</strong>
            (LR ${(Number(s1.logistic_regression_probability || 0) * 100).toFixed(1)}% |
            RF ${(Number(s1.random_forest_probability || 0) * 100).toFixed(1)}%)
          </div>
          <div class="screening-subhead">Clinical Mechanism Signature</div>
          <div class="screening-signature-text">${escapeHtml(bd.physiological_signature)}</div>
          <ul class="screening-drivers-list">${driversHtml}</ul>
        </div>

        <div class="screening-step-panel">
          <div class="screening-step-title">STEP 2: Etiology Breakdown vs MIMIC-IV ICDs</div>
          <div class="screening-meta-line">
            Predicted Respiratory Subtype: <strong style="color: var(--accent-cyan);">${escapeHtml(bd.predicted_respiratory_subtype)}</strong><br/>
            Held-Out MIMIC-IV Primary ICD: <strong>${escapeHtml(gt.gt_primary_category)}</strong>
          </div>
          <div class="screening-prob-bars">${probBarsHtml}</div>
          <table class="screening-icd-table">
            <thead>
              <tr><th>ICD Code</th><th>MIMIC-IV Diagnosis Title</th><th>Category</th></tr>
            </thead>
            <tbody>${icdRowsHtml}</tbody>
          </table>
          <div class="screening-staging-note">${escapeHtml(gt.staging_availability_note)}</div>
        </div>
      </div>

      <div class="screening-step-panel" style="margin-top: 1rem;">
        <div class="screening-step-title">
          STEP 3: Acute Failure Risk &amp; Bounded Adaptive Ventilator Guidance
          (Peak 4-6h Risk: ${(Number(s2.peak_deterioration_risk || 0) * 100).toFixed(1)}% @ hour ${escapeHtml(s2.peak_risk_hour)}h | GT Positive Hours: ${escapeHtml(s2.observed_gt_deterioration_hours)})
        </div>
        ${ventRowsHtml}
      </div>
    `;
    container.appendChild(card);
  });
}

function getLeadTimeUrgencyState(risk) {
  const safeRisk = clampRiskProbability(risk);
  if (safeRisk >= 0.75) {
    return {
      key: "CRITICAL",
      label: "IMMINENT WINDOW",
      bannerClass: "lead-time-critical",
      badgeClass: "badge-critical",
      accentColor: "var(--status-critical)",
    };
  }
  if (safeRisk >= 0.50) {
    return {
      key: "HIGH RISK",
      label: "ELEVATED ALERT",
      bannerClass: "lead-time-warning",
      badgeClass: "badge-warning",
      accentColor: "var(--status-warning)",
    };
  }
  if (safeRisk >= 0.25) {
    return {
      key: "GUARDED",
      label: "WATCH WINDOW",
      bannerClass: "lead-time-guarded",
      badgeClass: "badge-cyan",
      accentColor: "var(--accent-cyan)",
    };
  }
  return {
    key: "NORMAL",
    label: "STABLE WINDOW",
    bannerClass: "lead-time-normal",
    badgeClass: "badge-emerald",
    accentColor: "var(--status-normal)",
  };
}

function formatLeadTimeCountdown(totalMinutes) {
  const numeric = typeof totalMinutes === "number" ? totalMinutes : parseFloat(totalMinutes);
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return "0m";
  }
  const rounded = Math.round(numeric);
  if (rounded < 60) {
    return `${rounded}m`;
  }
  const hours = Math.floor(rounded / 60);
  const mins = rounded % 60;
  return `${hours}h ${String(mins).padStart(2, "0")}m`;
}

function computeEstimatedLeadTimeMinutes(risk, ts = null, currentIdx = 0) {
  const safeRisk = clampRiskProbability(risk);
  let estimatedMinutes = Math.round(230 - safeRisk * 190);
  if (safeRisk >= 0.75) {
    estimatedMinutes = Math.round(Math.max(15, (1.0 - safeRisk) * 240));
  } else if (safeRisk < 0.25) {
    estimatedMinutes = Math.round(230 + (0.25 - safeRisk) * 160);
  }

  if (Array.isArray(ts) && ts.length > 0) {
    const startIdx = Number.isFinite(currentIdx) && currentIdx >= 0 ? Math.floor(currentIdx) : 0;
    for (let i = startIdx + 1; i < ts.length; i += 1) {
      const step = ts[i];
      const stepRisk = step && step.predicted_risk_xgb != null
        ? clampRiskProbability(step.predicted_risk_xgb)
        : 0;
      if (stepRisk >= 0.50) {
        const horizonMinutes = (i - startIdx) * 60;
        if (horizonMinutes > 0 && horizonMinutes < estimatedMinutes) {
          estimatedMinutes = horizonMinutes;
        }
        break;
      }
    }
  }

  return Math.min(360, Math.max(15, estimatedMinutes));
}

function updateLeadTimeBadge(risk, ts = null, currentIdx = 0) {
  const bannerEl = document.getElementById("lead-time-banner");
  const badgeEl = document.getElementById("lead-time-urgency-badge");
  const countdownEl = document.getElementById("lead-time-countdown");
  const subtextEl = document.getElementById("lead-time-subtext");

  const safeRisk = clampRiskProbability(risk);
  const urgency = getLeadTimeUrgencyState(safeRisk);
  const leadMinutes = computeEstimatedLeadTimeMinutes(safeRisk, ts, currentIdx);
  const countdownText = formatLeadTimeCountdown(leadMinutes);
  const hoursText = `${(leadMinutes / 60).toFixed(2)} Hours Lead`;

  if (bannerEl) {
    bannerEl.className = `lead-time-banner ${urgency.bannerClass}`;
    bannerEl.setAttribute("aria-label", `Early warning lead-time: ${urgency.label}, ${countdownText}`);
  }
  if (badgeEl) {
    badgeEl.className = `badge ${urgency.badgeClass} lead-time-badge`;
    badgeEl.innerText = urgency.label;
  }
  if (countdownEl) {
    countdownEl.innerText = countdownText;
    countdownEl.style.color = urgency.accentColor;
  }
  if (subtextEl) {
    subtextEl.innerText = hoursText;
  }

  return {
    urgency,
    leadMinutes,
    countdownText,
    hoursText,
  };
}

// -------------------------------------------------------------
// WebSocket Real-Time Telemetry Streaming Client
// -------------------------------------------------------------
const WS_TELEMETRY_PATH = "/ws/telemetry";
const WS_BASE_BACKOFF_MS = 1000;
const WS_MAX_BACKOFF_MS = 30000;

let activeTelemetrySocket = null;
let wsReconnectTimer = null;
let wsManuallyClosed = false;

function buildTelemetryWebSocketUrl(loc = (typeof window !== "undefined" ? window.location : null)) {
  const wsProtocol = loc && loc.protocol === "https:" ? "wss:" : "ws:";
  const host = loc && loc.host ? loc.host : "localhost:8000";
  return `${wsProtocol}//${host}${WS_TELEMETRY_PATH}`;
}

function computeWsReconnectDelayMs(attempt, baseMs = WS_BASE_BACKOFF_MS, maxMs = WS_MAX_BACKOFF_MS) {
  const safeAttempt = Number.isFinite(Number(attempt)) ? Math.max(0, Math.floor(Number(attempt))) : 0;
  return Math.min(maxMs, baseMs * Math.pow(2, safeAttempt));
}

function applyTelemetryStreamFrame(frame) {
  if (!frame || typeof frame !== "object") {
    return { applied: false };
  }
  const state = dashboardState.getState();
  if (
    frame.stay_id != null &&
    state.currentStayId != null &&
    String(frame.stay_id) !== String(state.currentStayId)
  ) {
    return { applied: false };
  }

  const v = frame.vitals && typeof frame.vitals === "object" ? frame.vitals : frame;
  const setTileHtml = (id, htmlVal, colorVal = null) => {
    const el = typeof document !== "undefined" ? document.getElementById(id) : null;
    if (el) {
      el.innerHTML = htmlVal;
      if (colorVal) {
        el.style.color = colorVal;
      }
    }
  };

  const spo2Num = Number(v.spo2);
  const fio2Num = Number(v.fio2);
  const peepNum = Number(v.peep);
  const dpNum = Number(v.driving_pressure);
  const vtNum = Number(v.tidal_volume);
  const rrNum = Number(v.respiratory_rate);
  const roxNum = Number(v.rox_index);
  const mapNum = Number(v.mean_arterial_pressure);

  if (Number.isFinite(spo2Num)) setTileHtml("val-spo2", `${spo2Num.toFixed(1)} <span class="tile-unit">%</span>`);
  if (Number.isFinite(fio2Num)) setTileHtml("val-fio2", `${fio2Num.toFixed(2)} <span class="tile-unit"></span>`);
  if (Number.isFinite(peepNum)) setTileHtml("val-peep", `${peepNum.toFixed(1)} <span class="tile-unit">cmH2O</span>`);
  if (Number.isFinite(dpNum)) {
    const dpColor = dpNum > 14.0 ? "var(--accent-crimson)" : "var(--accent-emerald)";
    setTileHtml("val-dp", `${dpNum.toFixed(1)} <span class="tile-unit">cmH2O</span>`, dpColor);
  }
  if (Number.isFinite(vtNum)) {
    setTileHtml("val-vt", `${Math.round(vtNum)} <span class="tile-unit">mL</span>`);
    const vtKgEl = typeof document !== "undefined" ? document.getElementById("val-vt-kg") : null;
    const pbwKg = state.currentPatientData && state.currentPatientData.demographics
      ? state.currentPatientData.demographics.pbw_kg
      : 70.0;
    if (vtKgEl && Number.isFinite(pbwKg) && pbwKg > 0) {
      vtKgEl.innerText = `${(vtNum / pbwKg).toFixed(1)} mL/kg PBW`;
    }
  }
  if (Number.isFinite(rrNum)) setTileHtml("val-rr", `${Math.round(rrNum)} <span class="tile-unit">bpm</span>`);
  if (Number.isFinite(roxNum)) setTileHtml("val-rox", `${roxNum.toFixed(1)} <span class="tile-unit"></span>`);
  if (Number.isFinite(mapNum)) setTileHtml("val-map", `${Math.round(mapNum)} <span class="tile-unit">mmHg</span>`);

  const riskRaw = frame.predicted_risk_xgb != null ? frame.predicted_risk_xgb : frame.risk;
  const risk = clampRiskProbability(riskRaw != null ? riskRaw : 0.20);
  updateRiskGauge(risk);

  const computedPlateau = v.plateau_pressure != null
    ? Number(v.plateau_pressure)
    : (Number.isFinite(peepNum) && Number.isFinite(dpNum) ? peepNum + dpNum : null);

  const vitalsSnapshot = {
    spo2: Number.isFinite(spo2Num) ? spo2Num : 96,
    driving_pressure: Number.isFinite(dpNum) ? dpNum : 11,
    rox_index: Number.isFinite(roxNum) ? roxNum : 14,
    plateau_pressure: Number.isFinite(computedPlateau) ? computedPlateau : 16,
  };
  evaluateThresholdToast(vitalsSnapshot);
  evaluateVisualAlarmBanner(vitalsSnapshot, risk);

  const nowIso = new Date().toISOString();
  dashboardState.setState({
    wsLastFrameAt: nowIso,
    lastUpdatedAt: nowIso,
  });

  return { applied: true, risk };
}

function connectTelemetryWebSocket(urlOverride = null) {
  if (typeof WebSocket === "undefined") {
    dashboardState.setState({ wsStatus: "disconnected" });
    return null;
  }

  if (wsReconnectTimer !== null) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  if (activeTelemetrySocket && typeof activeTelemetrySocket.close === "function") {
    wsManuallyClosed = true;
    activeTelemetrySocket.close();
    activeTelemetrySocket = null;
  }

  wsManuallyClosed = false;
  const wsUrl = urlOverride || buildTelemetryWebSocketUrl();
  dashboardState.setState({ wsStatus: "connecting" });

  const socket = new WebSocket(wsUrl);
  activeTelemetrySocket = socket;

  socket.onopen = () => {
    dashboardState.setState({
      wsStatus: "connected",
      wsReconnectAttempts: 0,
    });
  };

  socket.onmessage = (event) => {
    try {
      const frame = event && typeof event.data === "string"
        ? JSON.parse(event.data)
        : (event ? event.data : null);
      applyTelemetryStreamFrame(frame);
    } catch (err) {
      console.error("Invalid WebSocket telemetry frame:", err);
    }
  };

  socket.onerror = () => {
    dashboardState.setState({ wsStatus: "disconnected" });
  };

  socket.onclose = () => {
    activeTelemetrySocket = null;
    if (wsManuallyClosed) {
      dashboardState.setState({ wsStatus: "disconnected" });
      return;
    }
    const nextAttempt = (dashboardState.getState().wsReconnectAttempts || 0) + 1;
    const delayMs = computeWsReconnectDelayMs(nextAttempt - 1);
    dashboardState.setState({
      wsStatus: "reconnecting",
      wsReconnectAttempts: nextAttempt,
    });
    wsReconnectTimer = setTimeout(() => {
      connectTelemetryWebSocket(wsUrl);
    }, delayMs);
  };

  return socket;
}

function disconnectTelemetryWebSocket() {
  wsManuallyClosed = true;
  if (wsReconnectTimer !== null) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  if (activeTelemetrySocket && typeof activeTelemetrySocket.close === "function") {
    activeTelemetrySocket.close();
  }
  activeTelemetrySocket = null;
  dashboardState.setState({
    wsStatus: "disconnected",
    wsReconnectAttempts: 0,
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    INITIAL_DASHBOARD_STATE,
    createTelemetryStore,
    TelemetryStore,
    dashboardState,
    mapFiniteSeriesValue,
    buildTimeseriesChartConfig,
    renderChart,
    clampRiskProbability,
    computeRiskDashOffset,
    getRiskGaugeTier,
    updateRiskGauge,
    formatBenchmarkMetric,
    formatMetricWithStd,
    getAvailableBenchmarkModels,
    findTopBenchmarkModel,
    cleanupBenchmarkCharts,
    renderBenchmarkFallback,
    renderBenchmarkTable,
    loadBenchmarks,
    renderRocChart,
    renderFeatureImportance,
    getLeadTimeUrgencyState,
    formatLeadTimeCountdown,
    computeEstimatedLeadTimeMinutes,
    updateLeadTimeBadge,
    toggleAlertSound,
    playAlertTone,
    evaluateVisualAlarmBanner,
    dismissAlarmBanner,
    collectMigrationComparison,
    evaluateModalSafetyStatus,
    handleConfirmModalKeydown,
    openConfirmationModal,
    closeConfirmationModal,
    confirmPendingMigration,
    executeSettingMigration,
    applyRecommendation,
    buildSimulationDualAxisConfig,
    buildSimulationOxygenationChartConfig,
    buildSimulationPressureChartConfig,
    cleanupSimulationCharts,
    renderSimulationCharts,
    renderSimulationSummary,
    runLiveSimulation,
    WS_TELEMETRY_PATH,
    buildTelemetryWebSocketUrl,
    computeWsReconnectDelayMs,
    applyTelemetryStreamFrame,
    connectTelemetryWebSocket,
    disconnectTelemetryWebSocket,
    REST_ENDPOINTS,
    fetchJsonWithTimeout,
    fetchPatientsList,
    fetchPatientTelemetry,
    fetchAdaptiveRecommendation,
    fetchBenchmarkMetrics,
    postClinicianActionLog,
    postSimulationRun,
  };
}
