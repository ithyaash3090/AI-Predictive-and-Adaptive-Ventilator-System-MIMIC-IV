/**
 * AI-Powered Adaptive & Predictive Ventilation Support System
 * Interactive Clinical Telemetry & Dashboard Logic
 */

const INITIAL_DASHBOARD_STATE = {
  currentStayId: null,
  currentPatientData: null,
  allPatients: [],
  patientClassifications: [],
  selectedCategory: "ALL",
  activeTab: "monitor",
  selectedModelKey: "xgboost",
  supervisionMode: "SUPERVISED",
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
    initThemeToggle();
    initLiveClock();
    loadPatients();
    loadBenchmarks();
    loadSimulation();
    connectTelemetryWebSocket();
  });
}

function initThemeToggle() {
  const button = document.getElementById("btn-theme-toggle");
  const root = document.documentElement;

  function updateLabel() {
    const action = root.dataset.theme === "light" ? "Dark mode" : "Light mode";
    button.querySelector("span").textContent = action;
    button.title = "Switch to " + action.toLowerCase();
    button.setAttribute("aria-label", button.title);
  }

  updateLabel();
  button.addEventListener("click", () => {
    // Apply foreground and surface colors together before re-enabling hover transitions.
    root.classList.add("switching-theme");
    root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
    updateLabel();
    void root.offsetWidth;
    root.classList.remove("switching-theme");
    try {
      localStorage.setItem("icu-monitor-theme", root.dataset.theme);
    } catch { /* Keep the selection for this page when storage is disabled. */ }

    // Repaint existing canvases without resetting playback or hidden series.
    Object.values(dashboardState.getState().charts).forEach(chart => {
      if (chart) chart.update("none");
    });
  });
}

function initLiveClock() {
  const clockEl = document.getElementById("live-clock");
  const renderClock = () => {
    clockEl.innerText = new Date().toISOString().replace("T", " ").substring(0, 19) + " UTC";
  };
  renderClock();
  setInterval(renderClock, 1000);
}

function switchTab(tabId) {
  dashboardState.setState({ activeTab: tabId });
  document.querySelectorAll(".tab-pane").forEach(pane => pane.classList.remove("active"));
  document.querySelectorAll(".nav-tab-btn").forEach(btn => btn.classList.remove("active"));

  const targetPane = document.getElementById(`pane-${tabId}`);
  const targetBtn = document.getElementById(`tab-btn-${tabId}`);
  if (targetPane) targetPane.classList.add("active");
  if (targetBtn) targetBtn.classList.add("active");
  if (targetPane) window.scrollTo(0, 0);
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
function sortPatientsHighToLow(patients) {
  return [...(patients || [])].sort((a, b) => {
    const riskDiff = Number(b.max_risk || 0) - Number(a.max_risk || 0);
    if (Math.abs(riskDiff) > 1e-6) return riskDiff;
    const detDiff = Number(Boolean(b.experienced_deterioration)) - Number(Boolean(a.experienced_deterioration));
    if (detDiff !== 0) return detDiff;
    return Number(b.current_risk || 0) - Number(a.current_risk || 0);
  });
}

function formatPatientOptionText(p) {
  const pct = (Number(p.max_risk || 0) * 100).toFixed(0);
  const ventTag = p.vent_hours ? `, ${p.vent_hours}h Vent` : "";
  return `${pct}% | Subj #${p.subject_id} | Stay #${p.stay_id} (${p.age}${p.gender}${ventTag}) - ${p.primary_diagnoses}`;
}

// Show a compact ID and duration in the field, keeping each option's full
// patient details available in the browser's native menu.
function renderStaySummary(stayId) {
  const summary = document.getElementById("stay-summary");
  if (!summary) return;
  const stay = (dashboardState.getState().allPatients || []).find(p => String(p.stay_id) === String(stayId));
  if (!stay) {
    summary.textContent = "";
    return;
  }
  const peak = (Number(stay.max_risk || 0) * 100).toFixed(0);
  const duration = stay.vent_hours ? ` · ${stay.vent_hours}h` : "";
  summary.textContent = `${stay.stay_id}${duration} · Peak risk ${peak}%`;
}

function renderPatientSelectOptions(patients, category = "ALL", autoSelectFirst = false) {
  const select = document.getElementById("patient-select");
  if (!select) return;
  const previousStayId = select.value;
  select.innerHTML = "";
  renderStaySummary(null);

  const diagnosisGroup = category?.startsWith("diagnosis:") ? category.slice("diagnosis:".length) : null;
  let list = Array.isArray(patients) ? patients : [];
  if (diagnosisGroup !== null) {
    list = list.filter(patient => patient.diagnosis_groups?.includes(diagnosisGroup));
  }
  if (list.length === 0) {
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.innerText = "No ventilated ICU stays matched this classification";
    select.appendChild(emptyOpt);
    return;
  }

  if (!category || category === "ALL") {
    const groupMap = new Map();
    list.forEach(p => {
      const cat = p.primary_category || "General ICU";
      if (!groupMap.has(cat)) groupMap.set(cat, []);
      groupMap.get(cat).push(p);
    });

    const preferredOrder = [
      "Pulmonology",
      "Oncology",
      "Post-Surgery",
      "Cardiology",
      "Neurology",
      "Sepsis",
      "Renal / Metabolic",
      "GI / Hepatic",
      "General ICU",
    ];
    const orderedGroups = [
      ...preferredOrder.filter(c => groupMap.has(c)),
      ...Array.from(groupMap.keys()).filter(c => !preferredOrder.includes(c)),
    ];

    orderedGroups.forEach(cat => {
      const sortedGroup = sortPatientsHighToLow(groupMap.get(cat));
      const grp = document.createElement("optgroup");
      grp.label = `${cat} (${sortedGroup.length} stays | high to low risk)`;
      sortedGroup.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p.stay_id;
        opt.innerText = formatPatientOptionText(p);
        grp.appendChild(opt);
      });
      select.appendChild(grp);
    });
  } else if (diagnosisGroup !== null) {
    sortPatientsHighToLow(list).forEach(patient => {
      const option = document.createElement("option");
      option.value = patient.stay_id;
      option.innerText = formatPatientOptionText(patient);
      select.appendChild(option);
    });
  } else {
    const primaryMatches = sortPatientsHighToLow(
      list.filter(p => p.primary_category === category)
    );
    const secondaryMatches = sortPatientsHighToLow(
      list.filter(p =>
        p.primary_category !== category &&
        (Array.isArray(p.disease_categories) ? p.disease_categories.includes(category) : false)
      )
    );

    if (primaryMatches.length > 0) {
      const primGrp = document.createElement("optgroup");
      primGrp.label = `${category} - Primary Admission (${primaryMatches.length} stays | high to low risk)`;
      primaryMatches.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p.stay_id;
        opt.innerText = formatPatientOptionText(p);
        primGrp.appendChild(opt);
      });
      select.appendChild(primGrp);
    }

    if (secondaryMatches.length > 0) {
      const secGrp = document.createElement("optgroup");
      secGrp.label = `${category} - Comorbidity (${secondaryMatches.length} stays | high to low risk)`;
      secondaryMatches.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p.stay_id;
        opt.innerText = formatPatientOptionText(p);
        secGrp.appendChild(opt);
      });
      select.appendChild(secGrp);
    }
  }

  const allOptions = Array.from(select.querySelectorAll("option")).filter(o => o.value);
  if (allOptions.length > 0) {
    const hasPrev = !autoSelectFirst && allOptions.some(o => String(o.value) === String(previousStayId));
    select.value = hasPrev ? previousStayId : allOptions[0].value;
    if (autoSelectFirst || !hasPrev) {
      onPatientChange(select.value);
    } else {
      renderStaySummary(select.value);
    }
  }
}

function onPatientCategoryChange(category) {
  const chosen = category || "ALL";
  dashboardState.setState({ selectedCategory: chosen });
  const allPatients = dashboardState.getState().allPatients || [];
  renderPatientSelectOptions(allPatients, chosen, true);
}

async function loadPatients() {
  try {
    const data = await fetchPatientsList();
    const allPatients = data.patients || [];
    const classifications = data.classifications || [];

    dashboardState.setState({
      allPatients,
      patientClassifications: classifications,
    });

    const catSelect = document.getElementById("patient-category-filter");
    if (catSelect) {
      catSelect.innerHTML = "";
      const allOpt = document.createElement("option");
      allOpt.value = "ALL";
      allOpt.innerText = `All groups · ${allPatients.length} stays`;
      catSelect.appendChild(allOpt);

      const specialties = document.createElement("optgroup");
      specialties.label = "ICU specialties";
      const diagnoses = document.createElement("optgroup");
      diagnoses.label = "Recorded diagnoses";
      classifications.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c.category;
        if (c.category.startsWith("diagnosis:")) {
          opt.innerText = `${c.label} (${c.count} stays)`;
          diagnoses.appendChild(opt);
        } else {
          opt.innerText = `${c.category} (${c.count} stays)`;
          specialties.appendChild(opt);
        }
      });
      if (specialties.childElementCount) catSelect.appendChild(specialties);
      if (diagnoses.childElementCount) catSelect.appendChild(diagnoses);
      catSelect.value = dashboardState.getState().selectedCategory || "ALL";
    }

    renderPatientSelectOptions(allPatients, dashboardState.getState().selectedCategory || "ALL", true);
  } catch (err) {
    console.error("Error loading patients:", err);
  }
}

async function onPatientChange(stayId) {
  renderStaySummary(stayId);
  const diagnoses = document.getElementById("admission-diagnoses");
  if (diagnoses) diagnoses.hidden = true;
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
  document.getElementById("badge-patient-id").innerText = `Subject ${demo.subject_id}`;
  document.getElementById("badge-age-gender").innerText = `${demo.age} yrs · ${demo.gender === 'M' ? 'Male' : 'Female'}`;
  document.getElementById("badge-pbw").innerText = `PBW ${demo.pbw_kg.toFixed(1)} kg`;

  const stayChip = document.getElementById("badge-admission-stay");
  if (stayChip) {
    const spec = demo.primary_category || "ICU";
    const unit = demo.careunit ? ` · ${demo.careunit}` : "";
    stayChip.innerText = `${spec}${unit}`;
  }

  const diags = [];
  if (demo.has_ards) diags.push("ARDS");
  if (demo.has_respiratory_failure) diags.push("Respiratory failure");
  if (demo.has_pneumonia) diags.push("Pneumonia");
  if (demo.has_copd) diags.push("COPD");
  if (demo.has_sepsis) diags.push("Sepsis");
  if (diags.length === 0 && demo.primary_icd_title) {
    diags.push(String(demo.primary_icd_title).slice(0, 44));
  }

  document.getElementById("badge-diagnoses").innerText = diags.length > 0 ? diags.join(", ") : "ICU Admission";
  const details = document.getElementById("admission-diagnoses");
  const list = document.getElementById("admission-diagnoses-list");
  const label = document.getElementById("admission-diagnoses-label");
  if (details && list && label) {
    const diagnoses = Array.isArray(demo.diagnoses) ? demo.diagnoses : [];
    const items = diagnoses.map(diagnosis => {
      const item = document.createElement("li");
      const code = `ICD-${diagnosis.icd_version}-CM ${diagnosis.icd_code}`;
      item.textContent = diagnosis.title ? `${diagnosis.title} · ${code}` : code;
      return item;
    });
    list.replaceChildren(...items);
    if (items.length === 0) {
      const item = document.createElement("li");
      item.textContent = "Admission diagnosis records are unavailable.";
      list.appendChild(item);
    }
    label.textContent = items.length
      ? `Recorded admission diagnoses (${items.length})`
      : "Admission diagnoses unavailable";
    details.open = false;
    details.hidden = false;
  }
}

const SPECIALTY_ENVELOPE_PRESETS = {
  ARDS: {
    label: "ARDS Target",
    spo2Min: 88, spo2Max: 92,
    fio2Warn: 0.60, peepMin: 8, peepMax: 20,
    vtKgMin: 4.0, vtKgMax: 6.5, dpLimit: 14.0, rrMin: 14, rrMax: 26, roxSafe: 4.88, mapMin: 65
  },
  COPD: {
    label: "COPD Target",
    spo2Min: 88, spo2Max: 92,
    fio2Warn: 0.50, peepMin: 5, peepMax: 12,
    vtKgMin: 5.0, vtKgMax: 7.5, dpLimit: 14.0, rrMin: 10, rrMax: 20, roxSafe: 4.88, mapMin: 65
  },
  Neurology: {
    label: "Neuro Target",
    spo2Min: 94, spo2Max: 98,
    fio2Warn: 0.50, peepMin: 5, peepMax: 10,
    vtKgMin: 6.0, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 12, rrMax: 22, roxSafe: 4.88, mapMin: 75
  },
  Oncology: {
    label: "Onco Thoracic Target",
    spo2Min: 90, spo2Max: 95,
    fio2Warn: 0.55, peepMin: 5, peepMax: 14,
    vtKgMin: 4.5, vtKgMax: 6.5, dpLimit: 13.0, rrMin: 12, rrMax: 24, roxSafe: 4.88, mapMin: 65
  },
  Cardiology: {
    label: "Cardiac Target",
    spo2Min: 92, spo2Max: 96,
    fio2Warn: 0.55, peepMin: 5, peepMax: 10,
    vtKgMin: 5.5, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 12, rrMax: 22, roxSafe: 4.88, mapMin: 70
  },
  "Post-Surgery": {
    label: "Post-Op Target",
    spo2Min: 92, spo2Max: 96,
    fio2Warn: 0.45, peepMin: 5, peepMax: 10,
    vtKgMin: 6.0, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 10, rrMax: 20, roxSafe: 4.88, mapMin: 68
  },
  Sepsis: {
    label: "Sepsis Target",
    spo2Min: 90, spo2Max: 95,
    fio2Warn: 0.55, peepMin: 6, peepMax: 15,
    vtKgMin: 5.0, vtKgMax: 7.0, dpLimit: 14.0, rrMin: 14, rrMax: 28, roxSafe: 4.88, mapMin: 68
  },
  "Renal / Metabolic": {
    label: "Renal / Acid-Base Target",
    spo2Min: 92, spo2Max: 96,
    fio2Warn: 0.50, peepMin: 5, peepMax: 12,
    vtKgMin: 5.5, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 14, rrMax: 28, roxSafe: 4.88, mapMin: 65
  },
  "GI / Hepatic": {
    label: "GI / Hepatic Target",
    spo2Min: 92, spo2Max: 96,
    fio2Warn: 0.50, peepMin: 5, peepMax: 12,
    vtKgMin: 5.5, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 12, rrMax: 22, roxSafe: 4.88, mapMin: 65
  },
  Pulmonology: {
    label: "Pulmonary Target",
    spo2Min: 90, spo2Max: 95,
    fio2Warn: 0.55, peepMin: 5, peepMax: 16,
    vtKgMin: 4.5, vtKgMax: 7.5, dpLimit: 14.0, rrMin: 12, rrMax: 24, roxSafe: 4.88, mapMin: 65
  },
  Standard: {
    label: "Standard Target",
    spo2Min: 92, spo2Max: 96,
    fio2Warn: 0.50, peepMin: 5, peepMax: 14,
    vtKgMin: 5.0, vtKgMax: 8.0, dpLimit: 14.0, rrMin: 12, rrMax: 22, roxSafe: 4.88, mapMin: 65
  },
};

function getPatientPhenotypeEnvelope(demo) {
  const d = demo || {};
  if (d.has_ards) return SPECIALTY_ENVELOPE_PRESETS.ARDS;
  if (d.has_copd) return SPECIALTY_ENVELOPE_PRESETS.COPD;
  if (d.primary_category && SPECIALTY_ENVELOPE_PRESETS[d.primary_category]) {
    return SPECIALTY_ENVELOPE_PRESETS[d.primary_category];
  }
  if (d.has_pneumonia || d.has_respiratory_failure) return SPECIALTY_ENVELOPE_PRESETS.Pulmonology;
  if (d.has_sepsis) return SPECIALTY_ENVELOPE_PRESETS.Sepsis;
  return SPECIALTY_ENVELOPE_PRESETS.Standard;
}

function setTileBadgeState(cardId, badgeId, state, badgeText) {
  const card = document.getElementById(cardId);
  const badge = document.getElementById(badgeId);
  if (card) {
    card.classList.remove("state-normal", "state-warning", "state-critical");
    card.classList.add(state === "critical" ? "state-critical" : state === "warning" ? "state-warning" : "state-normal");
  }
  if (badge) {
    badge.className = state === "critical"
      ? "badge badge-critical badge-sm"
      : state === "warning"
        ? "badge badge-warning badge-sm"
        : "badge badge-normal badge-sm";
    badge.innerText = badgeText;
  }
}

let patientPlaybackTimer = null;

function stepPatientHour(delta) {
  const patientData = dashboardState.getState().currentPatientData;
  if (!patientData || !Array.isArray(patientData.timeseries) || patientData.timeseries.length === 0) return;
  const ts = patientData.timeseries;
  const scrubber = document.getElementById("patient-hour-scrubber");
  const curr = scrubber ? parseInt(scrubber.value, 10) || 0 : 0;
  const nextIdx = Math.max(0, Math.min(ts.length - 1, curr + delta));
  renderLongitudinalTelemetry(ts, nextIdx);
}

function onPatientHourScrubberInput(idxStr) {
  const patientData = dashboardState.getState().currentPatientData;
  if (!patientData || !Array.isArray(patientData.timeseries) || patientData.timeseries.length === 0) return;
  const idx = parseInt(idxStr, 10) || 0;
  renderLongitudinalTelemetry(patientData.timeseries, idx);
}

function togglePatientPlayback() {
  const btn = document.getElementById("btn-patient-play");
  if (patientPlaybackTimer) {
    clearInterval(patientPlaybackTimer);
    patientPlaybackTimer = null;
    if (btn) btn.innerText = "Play Timeline";
    return;
  }
  const patientData = dashboardState.getState().currentPatientData;
  if (!patientData || !Array.isArray(patientData.timeseries) || patientData.timeseries.length <= 1) return;
  if (btn) btn.innerText = "Pause Timeline";
  patientPlaybackTimer = setInterval(() => {
    const data = dashboardState.getState().currentPatientData;
    const ts = data && data.timeseries ? data.timeseries : [];
    const scrubber = document.getElementById("patient-hour-scrubber");
    if (!ts.length || !scrubber) {
      clearInterval(patientPlaybackTimer);
      patientPlaybackTimer = null;
      return;
    }
    const curr = parseInt(scrubber.value, 10) || 0;
    const nextIdx = curr + 1 >= ts.length ? 0 : curr + 1;
    renderLongitudinalTelemetry(ts, nextIdx);
  }, 900);
}

function renderLongitudinalTelemetry(ts, explicitStepIndex = null) {
  if (!ts || ts.length === 0) return;

  let currentIdx = explicitStepIndex;
  if (currentIdx == null || !Number.isFinite(currentIdx)) {
    const deterioratedSteps = ts.filter(r => r.instant_deterioration === 1 || r.target_deterioration_lead === 1);
    const firstDet = deterioratedSteps.length > 0 ? deterioratedSteps[0] : ts[ts.length - 1];
    currentIdx = Math.max(0, ts.indexOf(firstDet));
  }
  currentIdx = Math.max(0, Math.min(ts.length - 1, currentIdx));
  const currentStep = ts[currentIdx];

  const scrubberEl = document.getElementById("patient-hour-scrubber");
  const hourLabelEl = document.getElementById("patient-hour-label");
  if (scrubberEl) {
    scrubberEl.max = String(Math.max(0, ts.length - 1));
    scrubberEl.value = String(currentIdx);
  }
  if (hourLabelEl) {
    const hrVal = currentStep.hour_from_intime != null ? currentStep.hour_from_intime : currentIdx;
    hourLabelEl.innerText = `Hr ${hrVal} (${currentIdx + 1}/${ts.length})`;
  }

  // 1. Update Telemetry Tiles & Phenotype-Specific Status Badges
  const patientState = dashboardState.getState().currentPatientData;
  const demo = patientState && patientState.demographics ? patientState.demographics : {};
  const pbwKg = demo.pbw_kg || 70.0;
  const isArdsOrCopd = Boolean(demo.has_ards || demo.has_copd);
  const env = getPatientPhenotypeEnvelope(demo);

  const spo2Num = currentStep.spo2 != null ? Number(currentStep.spo2) : 95.0;
  const fio2Num = currentStep.fio2 != null ? Number(currentStep.fio2) : 0.35;
  const peepNum = currentStep.peep != null ? Number(currentStep.peep) : 5.0;
  const dpNum = currentStep.driving_pressure != null ? Number(currentStep.driving_pressure) : 11.0;
  const vtNum = currentStep.tidal_volume != null ? Math.round(Number(currentStep.tidal_volume)) : 450;
  const rrNum = currentStep.respiratory_rate != null ? Math.round(Number(currentStep.respiratory_rate)) : 18;
  const roxNum = currentStep.rox_index != null ? Number(currentStep.rox_index) : 14.2;
  const mapNum = currentStep.mean_arterial_pressure != null ? Math.round(Number(currentStep.mean_arterial_pressure)) : 75;
  const vtPerKg = vtNum / pbwKg;

  document.getElementById("val-spo2").innerHTML = `${spo2Num.toFixed(1)} <span class="tile-unit">%</span>`;
  document.getElementById("val-fio2").innerHTML = `${fio2Num.toFixed(2)} <span class="tile-unit"></span>`;
  document.getElementById("val-peep").innerHTML = `${peepNum.toFixed(1)} <span class="tile-unit">cmH₂O</span>`;

  const dpEl = document.getElementById("val-dp");
  dpEl.innerHTML = `${dpNum.toFixed(1)} <span class="tile-unit">cmH₂O</span>`;
  dpEl.style.color = dpNum > env.dpLimit ? "var(--accent-crimson)" : "var(--accent-emerald)";

  document.getElementById("val-vt").innerHTML = `${vtNum} <span class="tile-unit">mL</span>`;
  document.getElementById("val-vt-kg").innerText = `${vtPerKg.toFixed(1)} mL/kg (Target ${env.vtKgMin.toFixed(1)}-${env.vtKgMax.toFixed(1)})`;
  document.getElementById("val-rr").innerHTML = `${rrNum} <span class="tile-unit">bpm</span>`;
  document.getElementById("val-rox").innerHTML = `${roxNum.toFixed(1)} <span class="tile-unit"></span>`;
  document.getElementById("val-map").innerHTML = `${mapNum} <span class="tile-unit">mmHg</span>`;

  // Update disease-specific target labels on tiles
  const tSpo2 = document.getElementById("target-spo2");
  if (tSpo2) tSpo2.innerText = `${env.label}: ${env.spo2Min}–${env.spo2Max}%`;
  const tFio2 = document.getElementById("target-fio2");
  if (tFio2) tFio2.innerText = `${env.label}: ≤ ${env.fio2Warn.toFixed(2)}`;
  const tPeep = document.getElementById("target-peep");
  if (tPeep) tPeep.innerText = `${env.label}: ${env.peepMin}–${env.peepMax} cmH₂O`;
  const tDp = document.getElementById("target-dp");
  if (tDp) tDp.innerText = `Limit: ≤ ${env.dpLimit.toFixed(1)} cmH₂O`;
  const tRr = document.getElementById("target-rr");
  if (tRr) tRr.innerText = `${env.label}: ${env.rrMin}–${env.rrMax} bpm`;
  const tRox = document.getElementById("target-rox");
  if (tRox) tRox.innerText = `Safe: > ${env.roxSafe.toFixed(2)}`;
  const tMap = document.getElementById("target-map");
  if (tMap) tMap.innerText = `${env.label}: ≥ ${env.mapMin} mmHg`;

  // Dynamically evaluate every tile badge & border against patient phenotype envelope
  setTileBadgeState(
    "card-spo2", "badge-status-spo2",
    spo2Num < env.spo2Min - 2 ? "critical" : (spo2Num < env.spo2Min || spo2Num > 98) ? "warning" : "normal",
    spo2Num < env.spo2Min - 2 ? "HYPOXEMIA" : spo2Num < env.spo2Min ? "LOW" : spo2Num > 98 ? "WEAN O2" : "STABLE"
  );
  setTileBadgeState(
    "card-fio2", "badge-status-fio2",
    fio2Num >= 0.70 ? "critical" : fio2Num > env.fio2Warn ? "warning" : "normal",
    fio2Num >= 0.70 ? "HIGH O2" : fio2Num > env.fio2Warn ? "ELEVATED" : "SAFE"
  );
  setTileBadgeState(
    "card-peep", "badge-status-peep",
    (peepNum > env.peepMax || peepNum < env.peepMin) ? "warning" : "normal",
    peepNum < env.peepMin ? "BELOW TARGET" : peepNum > env.peepMax ? "ABOVE TARGET" : "BOUNDED"
  );
  setTileBadgeState(
    "card-dp", "badge-status-dp",
    dpNum > 18 ? "critical" : dpNum > env.dpLimit ? "warning" : "normal",
    dpNum > 18 ? "HIGH STRAIN" : dpNum > env.dpLimit ? "BORDERLINE" : "SAFE"
  );
  setTileBadgeState(
    "card-vt", "badge-status-vt",
    (vtPerKg > env.vtKgMax || vtPerKg < env.vtKgMin) ? "warning" : "normal",
    vtPerKg > env.vtKgMax ? "OVERDISTEND" : vtPerKg < env.vtKgMin ? "LOW VT" : "TARGET"
  );
  setTileBadgeState(
    "card-rr", "badge-status-rr",
    rrNum >= 30 ? "critical" : (rrNum > env.rrMax || rrNum < env.rrMin) ? "warning" : "normal",
    rrNum >= 30 ? "TACHYPNEA" : rrNum > env.rrMax ? "ELEVATED" : rrNum < env.rrMin ? "LOW RR" : "NORMAL"
  );
  setTileBadgeState(
    "card-rox", "badge-status-rox",
    roxNum < 3.85 ? "critical" : roxNum < env.roxSafe ? "warning" : "normal",
    roxNum < 3.85 ? "CRITICAL" : roxNum < env.roxSafe ? "HIGH RISK" : "LOW RISK"
  );
  setTileBadgeState(
    "card-map", "badge-status-map",
    mapNum < (env.mapMin - 5) ? "critical" : mapNum < env.mapMin ? "warning" : "normal",
    mapNum < env.mapMin ? "HYPOTENSIVE" : "ADEQUATE"
  );

  // 2. Evaluate Telemetry Threshold Warnings
  const computedPlateau = currentStep.plateau_pressure != null
    ? currentStep.plateau_pressure
    : (peepNum + dpNum);
  evaluateThresholdToast({
    spo2: spo2Num,
    driving_pressure: dpNum,
    rox_index: roxNum,
    plateau_pressure: computedPlateau,
  });

  // 3. Predictive Risk Gauge & Exact Time-to-Deterioration Banner
  const risk = getSelectedModelRisk(currentStep);
  updateRiskGauge(risk);
  updateLeadTimeBadge(risk, ts, currentIdx);
  if (currentStep.predicted_hours_to_deterioration != null) {
    const predHrs = Number(currentStep.predicted_hours_to_deterioration);
    const currHr = currentStep.hour_from_intime != null ? Number(currentStep.hour_from_intime) : currentIdx;
    const countdownEl = document.getElementById("lead-time-countdown");
    if (countdownEl && Number.isFinite(predHrs)) {
      const onsetHr = Math.round(currHr + predHrs);
      countdownEl.innerText = predHrs < 11.5
        ? `~${predHrs.toFixed(1)} h (ICU hr ${onsetHr})`
        : "Low Imminent Risk (>12h)";
    }
  }

  // 3b. Dynamic High-Risk Visual Alarm Banner & Opt-In Web Audio Chime
  evaluateVisualAlarmBanner({
    spo2: spo2Num,
    driving_pressure: dpNum,
    rox_index: roxNum,
    plateau_pressure: computedPlateau,
  }, risk);

  // 4. Clinical Risk Drivers (single unified live panel)
  renderRiskDrivers(currentStep);

  // 5. Longitudinal Timeseries Chart (rebuild on patient switch or first render)
  if (explicitStepIndex === null || !dashboardState.getState().charts.timeseriesChart) {
    renderChart(ts);
  } else {
    // Redraw the hour guide without rebuilding the datasets during playback.
    dashboardState.getState().charts.timeseriesChart.draw();
  }

  // 6. Query ML-Personalized + ARDSNet-Bounded Adaptive Recommendation
  const activeSupervisionMode = dashboardState.getState().supervisionMode || "SUPERVISED";
  fetchRecommendation({
    fio2: fio2Num,
    peep: peepNum,
    tidal_volume_ml: vtNum,
    respiratory_rate: rrNum,
    spo2: spo2Num,
    driving_pressure: dpNum,
    plateau_pressure: computedPlateau,
    ph: currentStep.ph || 7.40,
    paco2: currentStep.paco2 || 40.0,
    pbw_kg: pbwKg,
    predicted_risk: risk,
    is_ards_or_copd: isArdsOrCopd,
    has_ards: Boolean(demo.has_ards),
    has_copd: Boolean(demo.has_copd),
    has_pneumonia: Boolean(demo.has_pneumonia),
    has_sepsis: Boolean(demo.has_sepsis),
    has_respiratory_failure: Boolean(demo.has_respiratory_failure),
    primary_category: demo.primary_category || null,
    disease_categories: Array.isArray(demo.disease_categories) ? demo.disease_categories : [],
    supervision_mode: activeSupervisionMode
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
      color: "var(--status-supervised)",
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
  if (container) container.innerHTML = "";

  const sf = step && step.sf_ratio != null ? Number(step.sf_ratio) : 310;
  const dp = step && step.driving_pressure != null ? Number(step.driving_pressure) : 11.0;
  const fio2 = step && step.fio2 != null ? Number(step.fio2) : 0.35;
  const rox = step && step.rox_index != null ? Number(step.rox_index) : 14.2;
  const lactate = step && step.lactate != null ? Number(step.lactate) : null;

  const rankedDrivers = [
    {
      name: "SpO₂ / FiO₂ ratio",
      val: `${Math.round(sf)} mmHg eq.`,
      pct: Math.round(Math.min(98, Math.max(12, ((350 - sf) / 230) * 100))),
      tier: sf < 200 ? "critical" : sf < 260 ? "warning" : "normal",
      dir: sf < 235 ? "INCREASES RISK" : "PROTECTIVE",
      elevating: sf < 235,
    },
    {
      name: "Driving pressure",
      val: `${dp.toFixed(1)} cmH₂O`,
      pct: Math.round(Math.min(96, Math.max(15, (dp / 22) * 100))),
      tier: dp > 16 ? "critical" : dp > 14 ? "warning" : "normal",
      dir: dp > 14 ? "ELEVATED STRAIN" : "SAFE LUNG STRAIN",
      elevating: dp > 14,
    },
    {
      name: "ROX index",
      val: `${rox.toFixed(2)}`,
      pct: Math.round(Math.min(95, Math.max(15, ((18 - rox) / 14) * 100))),
      tier: rox < 4.88 ? "critical" : rox < 8.0 ? "warning" : "normal",
      dir: rox < 4.88 ? "EXHAUSTION RISK" : "PROTECTIVE",
      elevating: rox < 4.88,
    },
  ];

  if (fio2 >= 0.50) {
    rankedDrivers.push({
      name: "Elevated FiO₂",
      val: `${(fio2 * 100).toFixed(0)}%`,
      pct: Math.round(Math.min(95, fio2 * 100)),
      tier: fio2 >= 0.70 ? "critical" : "warning",
      dir: "O2 DEPENDENCE",
      elevating: true,
    });
  }
  if (lactate != null && lactate > 2.0) {
    rankedDrivers.push({
      name: "Arterial lactate",
      val: `${lactate.toFixed(1)} mmol/L`,
      pct: Math.round(Math.min(95, (lactate / 10.0) * 100)),
      tier: lactate >= 4.0 ? "critical" : "warning",
      dir: "HYPOPERFUSION",
      elevating: true,
    });
  }

  const listEl = document.getElementById("clinical-drivers-breakdown");
  if (listEl) {
    listEl.innerHTML = "";
    rankedDrivers.slice(0, 4).forEach((d, idx) => {
      const li = document.createElement("li");
      li.className = "driver-row";
      li.setAttribute("data-driver-rank", String(idx + 1));
      li.innerHTML = `
        <span class="driver-rank">#${idx + 1}</span>
        <span class="driver-feature-name">${d.name}</span>
        <span class="driver-current-value">${d.val}</span>
        <div class="driver-contribution-track" role="progressbar" aria-label="${d.name} contribution" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${d.pct}">
          <div class="driver-contribution-fill driver-fill-${d.tier}" style="width: ${d.pct}%;"></div>
        </div>
        <span class="driver-direction ${d.elevating ? "direction-elevating" : "direction-protective"}">${d.dir}</span>
      `;
      listEl.appendChild(li);
    });
  }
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

// Chart.js resolves these scriptable colors on each update, including theme changes.
function plotColor(dark, light) {
  return () => document.documentElement.dataset.theme === "light" ? light : dark;
}

const plotColors = {
  teal: plotColor("#67e2ce", "#007466"),
  blue: plotColor("#83baff", "#215fa7"),
  purple: plotColor("#c0a4fb", "#7445ae"),
  orange: plotColor("#ffa378", "#ae481c"),
  label: plotColor("#bdcbd0", "#314b58"),
  tick: plotColor("#9baeb7", "#526773"),
  guide: plotColor("#dce9ed", "#435e69"),
  surface: plotColor("#131a1e", "#ffffff"),
  cyan: plotColor("#38bdf8", "#006d9f"),
  violet: plotColor("#a78bfa", "#653fbb"),
  slate: plotColor("#94a3b8", "#536475"),
  green: plotColor("#10b981", "#00734c"),
  red: plotColor("#ef4444", "#ba243b"),
  amber: plotColor("#fb923c", "#995100"),
  mint: plotColor("#34d399", "#00806c"),
  coral: plotColor("#f87171", "#be3047"),
  grid: plotColor("rgba(170,190,200,0.10)", "#dde5e8"),
};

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
          borderColor: plotColors.teal,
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
          borderColor: plotColors.blue,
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
          borderColor: plotColors.purple,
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
          borderColor: plotColors.orange,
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
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          align: "start",
          labels: {
            color: plotColors.label,
            font: { size: 11, family: "Inter, Segoe UI, sans-serif" },
            usePointStyle: true,
            pointStyle: "line",
            boxWidth: 22,
            padding: 14
          }
        },
        tooltip: { mode: "index", intersect: false }
      },
      scales: {
        x: {
          ticks: { color: plotColors.tick, maxTicksLimit: 9, maxRotation: 0 },
          grid: { display: false },
          border: { color: plotColors.grid }
        },
        y: {
          position: "left",
          min: 20,
          max: 100,
          ticks: { color: plotColors.teal, stepSize: 20 },
          grid: { color: plotColors.grid },
          border: { display: false },
          title: { display: true, text: "Oxygenation (%)", color: plotColors.teal }
        },
        y1: {
          position: "right",
          min: 0,
          max: 30,
          ticks: { color: plotColors.orange, stepSize: 5 },
          grid: { drawOnChartArea: false },
          border: { display: false },
          title: { display: true, text: "Pressures (cmH2O)", color: plotColors.orange }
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
    durationTagEl.innerText = `ICU hours ${firstHr}–${lastHr} · ${timeseries.length} observations`;
  }

  const existingTimeseriesChart = dashboardState.getState().charts.timeseriesChart;
  if (existingTimeseriesChart && typeof existingTimeseriesChart.destroy === "function") {
    existingTimeseriesChart.destroy();
  }

  const config = buildTimeseriesChartConfig(timeseries);
  // The slider and x axis use the same observation index, even with gaps in ICU hours.
  const scrubber = document.getElementById("patient-hour-scrubber");
  if (scrubber) {
    config.plugins = [{
      id: "selectedHour",
      afterDatasetsDraw(chart) {
        const index = Number(scrubber.value);
        const x = chart.scales.x.getPixelForValue(index);
        const { ctx, chartArea } = chart;
        ctx.save();
        ctx.strokeStyle = plotColors.guide();
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = plotColors.surface();
        chart.getSortedVisibleDatasetMetas().forEach(meta => {
          const point = meta.data[index];
          if (!point || point.skip || point.y < chartArea.top || point.y > chartArea.bottom) return;
          ctx.beginPath();
          ctx.arc(x, point.y, 3.5, 0, 2 * Math.PI);
          ctx.fillStyle = meta.dataset.options.borderColor;
          ctx.fill();
          ctx.stroke();
        });
        ctx.restore();
      },
    }];
  }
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
    const rationale = document.createElement("ul");
    for (const reason of rec.clinical_rationale) {
      const item = document.createElement("li");
      item.textContent = reason;
      rationale.appendChild(item);
    }
    document.getElementById("rec-rationale-box").replaceChildren(rationale);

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

function getSelectedModelRisk(step) {
  const modelKey = (dashboardState.getState().selectedModelKey || "xgboost").toLowerCase();
  const fieldMap = {
    xgboost: "predicted_risk_xgb",
    lightgbm: "predicted_risk_lgbm",
    random_forest: "predicted_risk_rf",
    logistic_regression: "predicted_risk_logreg",
  };
  const primaryField = fieldMap[modelKey] || "predicted_risk_xgb";
  if (step && step[primaryField] != null && Number.isFinite(Number(step[primaryField]))) {
    return Number(step[primaryField]);
  }
  if (step && step.predicted_risk_xgb != null && Number.isFinite(Number(step.predicted_risk_xgb))) {
    return Number(step.predicted_risk_xgb);
  }
  return 0.20;
}

function onModelSelectorChange(modelKey) {
  const labels = {
    xgboost: "XGBoost v1.0",
    lightgbm: "LightGBM v1.0",
    random_forest: "Random Forest",
    logistic_regression: "Logistic Regression",
  };
  const normalized = String(modelKey || "xgboost").toLowerCase();
  dashboardState.setState({ selectedModelKey: normalized });

  const tagEl = document.getElementById("risk-model-tag");
  if (tagEl) {
    tagEl.innerText = labels[normalized] || "XGBoost v1.0";
  }

  const patientData = dashboardState.getState().currentPatientData;
  if (patientData && Array.isArray(patientData.timeseries) && patientData.timeseries.length > 0) {
    renderLongitudinalTelemetry(patientData.timeseries);
  }
  showToast(`Switched risk engine to ${labels[normalized] || normalized}.`, "normal", 2500);
}

function setSupervisionMode(mode) {
  const normalized = String(mode || "SUPERVISED").toUpperCase();
  const isAutonomous = normalized === "AUTONOMOUS";
  const isManual = normalized === "MANUAL";

  dashboardState.setState({
    supervisionMode: normalized,
    autonomousMode: isAutonomous,
  });

  const btnMap = {
    AUTONOMOUS: document.getElementById("mode-btn-autonomous"),
    SUPERVISED: document.getElementById("mode-btn-supervised"),
    MANUAL: document.getElementById("mode-btn-manual"),
  };
  Object.entries(btnMap).forEach(([key, btn]) => {
    if (!btn) return;
    const active = key === normalized;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  });

  const badgeEl = document.getElementById("override-mode-indicator");
  if (badgeEl) {
    badgeEl.innerText = normalized;
    badgeEl.className = isManual
      ? "badge badge-critical badge-sm"
      : isAutonomous
        ? "badge badge-normal badge-sm"
        : "badge badge-supervised badge-sm";
  }

  const statusEl = document.getElementById("auto-mode-status");
  if (statusEl) {
    statusEl.innerText = isAutonomous ? "ACTIVE" : isManual ? "MANUAL" : "OFF";
    statusEl.style.color = isAutonomous
      ? "var(--accent-cyan)"
      : isManual
        ? "var(--status-critical)"
        : "var(--accent-emerald)";
  }

  const lastPayload = dashboardState.getState().lastRecommendationPayload;
  if (lastPayload) {
    fetchRecommendation({ ...lastPayload, supervision_mode: normalized });
  }

  const toastMsg = isManual
    ? "MANUAL override active: automated titration suspended."
    : isAutonomous
      ? "AUTONOMOUS mode active: bounded auto-titration enabled."
      : "SUPERVISED mode active: clinician sign-off required.";
  showToast(toastMsg, isManual ? "warning" : "normal", 3000);
}

function toggleAutonomousMode() {
  const nextMode = dashboardState.getState().autonomousMode ? "SUPERVISED" : "AUTONOMOUS";
  return setSupervisionMode(nextMode);
}

function openModifyModal() {
  const lastPayload = dashboardState.getState().lastRecommendationPayload;
  if (!lastPayload) {
    showToast("Select an ICU stay first to modify ventilator settings.", "warning");
    return;
  }
  const nextFio2Str = typeof window !== "undefined" && typeof window.prompt === "function"
    ? window.prompt("Enter target FiO2 (0.21 - 1.00):", String(lastPayload.fio2))
    : null;
  if (nextFio2Str === null) return;
  const parsedFio2 = parseFloat(nextFio2Str);
  if (!Number.isFinite(parsedFio2) || parsedFio2 < 0.21 || parsedFio2 > 1.0) {
    showToast("Invalid FiO2 value. Must be between 0.21 and 1.00.", "critical");
    return;
  }
  fetchRecommendation({ ...lastPayload, fio2: parsedFio2 });
  showToast(`Clinician modified FiO2 input to ${parsedFio2.toFixed(2)} and refreshed bounds.`, "normal");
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
  "XGBoost": { color: plotColors.teal, width: 2.5, dash: [] },
  "LightGBM": { color: plotColors.blue, width: 2, dash: [] },
  "Random Forest": { color: plotColors.orange, width: 1.75, dash: [3, 3] },
  "Logistic Regression": { color: plotColors.purple, width: 1.5, dash: [5, 5] },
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
      <td style="font-weight: 600; color: var(--text-primary);">${escapeHtml(mName)}${bestBadge}</td>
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
      color: idx % 2 === 0 ? plotColors.cyan : plotColors.violet,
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
      pointRadius: 0,
      pointHoverRadius: 3,
    });
  });

  const nextRocChart = new Chart(ctx, {
    type: "line",
    data: { datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: plotColors.label, font: { size: 11 }, usePointStyle: true, pointStyle: "line" } },
      },
      scales: {
        x: { type: "linear", min: 0, max: 1, grid: { color: plotColors.grid }, title: { display: true, text: "False Positive Rate (1 - Specificity)", color: plotColors.tick }, ticks: { color: plotColors.tick } },
        y: { type: "linear", min: 0, max: 1, grid: { color: plotColors.grid }, title: { display: true, text: "True Positive Rate (Sensitivity)", color: plotColors.tick }, ticks: { color: plotColors.tick } },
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
let simAnimationTimer = null;
let lastSimulationData = null;
let simCurrentStepIdx = 0;

function updateSimulationStepReadout(data, stepIdx) {
  if (!data || !Array.isArray(data.fixed_history) || !Array.isArray(data.adaptive_history)) return;
  const maxIdx = Math.min(data.fixed_history.length, data.adaptive_history.length) - 1;
  if (maxIdx < 0) return;
  const idx = Math.max(0, Math.min(maxIdx, stepIdx));
  const f = data.fixed_history[idx];
  const a = data.adaptive_history[idx];

  const hrEl = document.getElementById("sim-live-hour");
  const fixRowEl = document.getElementById("sim-live-fixed-row");
  const adaRowEl = document.getElementById("sim-live-adaptive-row");
  const actBadgeEl = document.getElementById("sim-live-action-badge");

  if (hrEl) hrEl.innerText = `Hour ${f.hour} / ${maxIdx}`;
  if (fixRowEl && f && f.settings && f.vitals) {
    fixRowEl.innerText = `FiO2 ${f.settings.fio2.toFixed(2)} | PEEP ${f.settings.peep.toFixed(1)} | Vt ${Math.round(f.settings.tidal_volume_ml)} mL | SpO2 ${f.vitals.spo2.toFixed(1)}% | DP ${f.vitals.driving_pressure.toFixed(1)} cmH2O`;
  }
  if (adaRowEl && a && a.settings && a.vitals) {
    adaRowEl.innerText = `FiO2 ${a.settings.fio2.toFixed(2)} | PEEP ${a.settings.peep.toFixed(1)} | Vt ${Math.round(a.settings.tidal_volume_ml)} mL | SpO2 ${a.vitals.spo2.toFixed(1)}% | DP ${a.vitals.driving_pressure.toFixed(1)} cmH2O`;
  }
  if (actBadgeEl && a && a.recommendation && a.recommendation.setting_deltas) {
    const d = a.recommendation.setting_deltas;
    const changes = [];
    if (d.delta_fio2) changes.push(`FiO2 ${d.delta_fio2 > 0 ? "+" : ""}${d.delta_fio2.toFixed(2)}`);
    if (d.delta_peep) changes.push(`PEEP ${d.delta_peep > 0 ? "+" : ""}${d.delta_peep.toFixed(1)}`);
    if (d.delta_tidal_volume_ml) changes.push(`Vt ${d.delta_tidal_volume_ml > 0 ? "+" : ""}${Math.round(d.delta_tidal_volume_ml)}mL`);
    actBadgeEl.innerText = changes.length ? `AI Adjusted: ${changes.join(", ")}` : "Holding Target Envelope";
    actBadgeEl.className = changes.length ? "badge badge-cyan badge-sm" : "badge badge-normal badge-sm";
  }
}

function stopSimulationAnimation() {
  if (simAnimationTimer) {
    clearInterval(simAnimationTimer);
    simAnimationTimer = null;
  }
}

async function loadSimulation() {
  try {
    const durationEl = document.getElementById("slider-duration");
    const severityEl = document.getElementById("slider-severity");
    const profileEl = document.getElementById("sim-profile-select");
    const scenario = profileEl ? (profileEl.value === "ards" ? "acute_lung_injury" : profileEl.value) : "acute_lung_injury";
    const sev = severityEl ? parseFloat(severityEl.value) : 0.8;
    const data = await postSimulationRun({
      scenario: scenario,
      total_steps: durationEl ? parseInt(durationEl.value, 10) : 24,
      compliance_drop_severity: sev,
      shunt_spike_severity: sev,
    });
    lastSimulationData = data;
    renderSimulationCharts(data);
    renderSimulationSummary(data.summary);
    updateSimulationStepReadout(data, (data.fixed_history || []).length - 1);
  } catch (err) {
    console.error("Error preloading simulation:", err);
  }
}

async function runLiveSimulation() {
  stopSimulationAnimation();
  const durationEl = document.getElementById("slider-duration");
  const severityEl = document.getElementById("slider-severity");
  const profileEl = document.getElementById("sim-profile-select");
  const statusEl = document.getElementById("sim-sandbox-status");
  const duration = durationEl ? parseInt(durationEl.value, 10) : 24;
  const severity = severityEl ? parseFloat(severityEl.value) : 0.8;
  const scenario = profileEl ? (profileEl.value === "ards" ? "acute_lung_injury" : profileEl.value) : "acute_lung_injury";

  const playBtn = document.getElementById("btn-sim-play");
  const pauseBtn = document.getElementById("btn-sim-pause");
  if (playBtn) playBtn.setAttribute("aria-pressed", "true");
  if (pauseBtn) pauseBtn.setAttribute("aria-pressed", "false");
  if (statusEl) statusEl.innerText = "Running Live Loop...";

  try {
    const data = await postSimulationRun({
      scenario: scenario,
      total_steps: duration,
      compliance_drop_severity: severity,
      shunt_spike_severity: severity,
    });
    lastSimulationData = data;
    renderSimulationSummary(data.summary);
    renderSimulationCharts(data);

    simCurrentStepIdx = 0;
    const totalLen = (data.fixed_history || []).length;
    updateSimulationStepReadout(data, 0);

    simAnimationTimer = setInterval(() => {
      simCurrentStepIdx += 1;
      if (simCurrentStepIdx >= totalLen) {
        stopSimulationAnimation();
        if (playBtn) playBtn.setAttribute("aria-pressed", "false");
        if (statusEl) statusEl.innerText = `Completed ${duration}h Run`;
        showToast("Closed-loop simulation playback completed.", "normal", 2500);
        return;
      }
      updateSimulationStepReadout(data, simCurrentStepIdx);
    }, 350);
  } catch (err) {
    console.error("Error executing simulation:", err);
  }
}

function pauseSimulationSandbox() {
  const playBtn = document.getElementById("btn-sim-play");
  const pauseBtn = document.getElementById("btn-sim-pause");
  const statusEl = document.getElementById("sim-sandbox-status");
  const isPaused = pauseBtn && pauseBtn.getAttribute("aria-pressed") === "true";

  if (!isPaused) {
    stopSimulationAnimation();
    if (pauseBtn) pauseBtn.setAttribute("aria-pressed", "true");
    if (playBtn) playBtn.setAttribute("aria-pressed", "false");
    if (statusEl) statusEl.innerText = `Paused at Hr ${simCurrentStepIdx}`;
    showToast("Simulation playback paused.", "normal", 2000);
  } else if (lastSimulationData) {
    const totalLen = (lastSimulationData.fixed_history || []).length;
    if (pauseBtn) pauseBtn.setAttribute("aria-pressed", "false");
    if (playBtn) playBtn.setAttribute("aria-pressed", "true");
    if (statusEl) statusEl.innerText = "Running Live Loop...";
    simAnimationTimer = setInterval(() => {
      simCurrentStepIdx += 1;
      if (simCurrentStepIdx >= totalLen) {
        stopSimulationAnimation();
        if (playBtn) playBtn.setAttribute("aria-pressed", "false");
        if (statusEl) statusEl.innerText = "Completed";
        return;
      }
      updateSimulationStepReadout(lastSimulationData, simCurrentStepIdx);
    }, 350);
  }
}

async function resetSimulationSandbox() {
  stopSimulationAnimation();
  simCurrentStepIdx = 0;
  const sevEl = document.getElementById("slider-severity");
  const durEl = document.getElementById("slider-duration");
  const profEl = document.getElementById("sim-profile-select");
  const profLbl = document.getElementById("sim-profile-label");
  const hoursLbl = document.getElementById("sim-hours-val");

  if (sevEl) {
    sevEl.value = "0.8";
    updateSimSeverity(0.8);
  }
  if (durEl) durEl.value = "24";
  if (hoursLbl) hoursLbl.innerText = "24 Hours";
  if (profEl) profEl.value = "ards";
  if (profLbl) profLbl.innerText = "ARDS";

  await loadSimulation();
  showToast("Simulation reset to baseline ARDS.", "normal", 2000);
}

function _buildSimulationDualAxisOptions(yTitle, yMin, yMax, yColor, y1Title, y1Min, y1Max, y1Color) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        labels: {
          color: plotColors.label,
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
        ticks: { color: plotColors.tick, maxTicksLimit: 12, maxRotation: 0 },
        grid: { display: false },
        border: { color: plotColors.grid },
      },
      y: {
        position: "left",
        min: yMin,
        max: yMax,
        ticks: { color: yColor },
        grid: { color: plotColors.grid },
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
          borderColor: plotColors.green,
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
          borderColor: plotColors.red,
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
          borderColor: plotColors.cyan,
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
          borderColor: plotColors.amber,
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
          borderColor: plotColors.mint,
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
          borderColor: plotColors.coral,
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
          borderColor: plotColors.violet,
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
          borderColor: plotColors.slate,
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
        plotColors.cyan,
        "PEEP & Driving Pressure (cmH2O)",
        0,
        30,
        plotColors.coral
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
          borderColor: plotColors.red,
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
          borderColor: plotColors.green,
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
          borderColor: plotColors.amber,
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
          borderColor: plotColors.cyan,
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
        plotColors.green,
        "FiO2 (%)",
        20,
        100,
        plotColors.cyan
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
          borderColor: plotColors.red,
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
          borderColor: plotColors.green,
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
          borderColor: plotColors.slate,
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
          borderColor: plotColors.violet,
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
        plotColors.coral,
        "PEEP (cmH2O)",
        0,
        26,
        plotColors.violet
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

let sharedAudioCtx = null;

function _getAudioContext() {
  const AudioCtx = typeof window !== "undefined"
    ? (window.AudioContext || window.webkitAudioContext)
    : null;
  if (!AudioCtx) return null;
  if (!sharedAudioCtx) {
    sharedAudioCtx = new AudioCtx();
  }
  if (sharedAudioCtx.state === "suspended" && typeof sharedAudioCtx.resume === "function") {
    sharedAudioCtx.resume();
  }
  return sharedAudioCtx;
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
    const activeAlarm = dashboardState.getState().activeAlarm;
    playAlertTone(activeAlarm ? activeAlarm.severity : "normal");
    showToast("Clinical alert audio enabled.", "supervised");
  } else {
    showToast("Clinical alert audio muted.", "normal");
  }
  return nextEnabled;
}

/**
 * Synthesizes an audible multi-pulse ICU alarm tone via Web Audio API when
 * explicitly enabled by the clinician (no external audio assets).
 */
function playAlertTone(severity = "warning") {
  if (!dashboardState.getState().alertSoundEnabled) {
    return false;
  }
  const ctx = _getAudioContext();
  if (!ctx) {
    return false;
  }

  try {
    const pulses = severity === "critical"
      ? [880, 1046, 880]
      : severity === "warning"
        ? [660, 784]
        : [523];
    const gainLevel = severity === "critical" ? 0.18 : 0.12;
    pulses.forEach((freq, idx) => {
      const startAt = ctx.currentTime + idx * 0.16;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = severity === "critical" ? "sawtooth" : "triangle";
      osc.frequency.setValueAtTime(freq, startAt);
      gain.gain.setValueAtTime(gainLevel, startAt);
      gain.gain.exponentialRampToValueAtTime(0.001, startAt + 0.13);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(startAt);
      osc.stop(startAt + 0.14);
    });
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
      message: `Respiratory deterioration risk ${Math.round(safeRisk * 100)}%  ·  SpO₂ ${spo2 != null ? spo2.toFixed(1) : "--"}%  ·  ΔP ${dp != null ? dp.toFixed(1) : "--"} cmH₂O`,
    };
  } else if (safeRisk >= 0.50 || (dp !== null && dp > 14.0)) {
    alarm = {
      key: "warning_threshold",
      severity: "warning",
      badgeText: "WARNING ALERT",
      message: `Elevated clinical risk or lung strain  ·  Risk ${Math.round(safeRisk * 100)}%  ·  ΔP ${dp != null ? dp.toFixed(1) : "--"} cmH₂O`,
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

function escapeHtml(text) {
  if (text == null) return "";
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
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
  const hoursText = `${(leadMinutes / 60).toFixed(2)} h lead`;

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
  if (Number.isFinite(peepNum)) setTileHtml("val-peep", `${peepNum.toFixed(1)} <span class="tile-unit">cmH₂O</span>`);
  if (Number.isFinite(dpNum)) {
    const dpColor = dpNum > 14.0 ? "var(--accent-crimson)" : "var(--accent-emerald)";
    setTileHtml("val-dp", `${dpNum.toFixed(1)} <span class="tile-unit">cmH₂O</span>`, dpColor);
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
    SPECIALTY_ENVELOPE_PRESETS,
    sortPatientsHighToLow,
    onPatientCategoryChange,
    getPatientPhenotypeEnvelope,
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
