// Patient-specific test breaths are independent of the hourly preset comparison.
(() => {
  const field = name => document.getElementById("airflow-" + name);
  const stay = field("stay");
  const time = field("time");
  const pattern = field("pattern");
  const change = field("change");
  const metric = field("metric");
  const status = field("status");
  const results = field("results");
  let requestId = 0;
  let current = null;
  let preferredChange = change.value;

  function trace(wave) {
    const t = wave.time_s;
    const period = t[t.length - 1];
    const points = [];
    for (let cycle = 0; cycle < 3; cycle++) {
      t.forEach((s, i) => points.push({ x: cycle * period + s, y: wave[metric.value][i] }));
    }
    return points;
  }

  function renderChart() {
    if (!current || typeof Chart === "undefined") return;
    const canvas = field("chart");
    const title = metric.selectedOptions[0].textContent;
    canvas.setAttribute("aria-label", title + " over three simulated breaths");
    const datasets = [{
      label: "Baseline", data: trace(current.baseline), borderColor: plotColors.teal,
    }];
    if (current.scenario) {
      datasets.push({
        label: "Scenario", data: trace(current.scenario.waveform),
        borderColor: plotColors.purple, borderDash: [6, 4],
      });
    }
    const existing = dashboardState.getState().charts.airflowChart;
    if (existing) existing.destroy();
    const airflowChart = new Chart(canvas, {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        parsing: false,
        elements: { point: { radius: 0, hoverRadius: 3 }, line: { borderWidth: 2 } },
        interaction: { mode: "index", intersect: false, axis: "x" },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: items => items[0].parsed.x.toFixed(2) + " s",
              label: item => item.dataset.label + " " + item.parsed.y.toFixed(2),
            },
          },
        },
        scales: {
          x: {
            type: "linear", min: 0, max: datasets[0].data.at(-1).x,
            title: { display: true, text: "Time (s)", color: plotColors.tick },
            ticks: { color: plotColors.tick, maxTicksLimit: 9, maxRotation: 0 },
            grid: { display: false },
          },
          y: {
            beginAtZero: true, ticks: { color: plotColors.tick, maxTicksLimit: 7 },
            grid: { color: ctx => ctx.tick?.value === 0 ? plotColors.tick() : plotColors.grid() },
          },
        },
      },
    });
    dashboardState.setState({ charts: { airflowChart } });
  }

  function renderComparison(data) {
    const rows = [
      ["Peak in (L/min)", "peak_inflow_l_min"],
      ["Peak out (L/min)", "peak_outflow_l_min"],
      ["Tidal volume (mL)", "tidal_volume_ml"],
      ["Peak above PEEP (cmH₂O)", "peak_pressure_above_peep"],
      ["Auto-PEEP (cmH₂O)", "auto_peep"],
    ];
    const body = field("metrics");
    body.replaceChildren();
    for (const [label, key] of rows) {
      const row = body.insertRow();
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = label;
      row.appendChild(th);
      row.insertCell().textContent = data.baseline[key];
      row.insertCell().textContent = data.scenario?.waveform[key] ?? "—";
    }
    const axes = data.condition_axes;
    const changes = [];
    const pct = Math.round(data.change * 100);
    if (axes.resistance.length) changes.push(axes.resistance.join(" and ") + " · resistance +" + pct + "%");
    if (axes.compliance.length) changes.push(axes.compliance.join(" and ") + " · compliance −" + pct + "%");
    field("scenario-key").hidden = !data.scenario;
    const effects = field("effects");
    if (data.scenario) {
      effects.textContent = changes.join(". ") + ". Changes are hypothetical and apply once per mechanism.";
    } else if (changes.length) {
      effects.textContent = "Select a scenario change to compare the mapped respiratory conditions.";
    } else {
      effects.textContent = data.diagnosis_status === "recorded"
        ? "No matching respiratory scenario for these codes. The baseline uses this stay’s charted volume and rate."
        : "Admission codes unavailable. Only the baseline is shown.";
    }
  }

  function describeInputs(data) {
    const obs = data.observation;
    const inputs = data.inputs;
    const fmt = n => Number(n.toFixed(2));
    const summary = [
      `${obs.tidal_ml} mL observed`, `${obs.breaths_min} breaths/min`,
      `${fmt(inputs.inspiration_s)} s inspiration (${inputs.inspiration_source})`,
      `${fmt(inputs.compliance_ml)} mL/cmH₂O compliance (${inputs.compliance_source.split(" ")[0]})`,
      `${fmt(inputs.resistance)} cmH₂O·s/L resistance (${inputs.resistance_source.split(" ")[0]})`,
    ];
    status.textContent = summary.join("  ·  ");
    const charted = ["Recorded mode " + (obs.mode || "unavailable")];
    for (const [key, label, unit] of [
      ["peep", "set PEEP", "cmH₂O"], ["total_peep", "total PEEP", "cmH₂O"],
      ["peak_pressure", "peak pressure", "cmH₂O"], ["plateau_pressure", "plateau pressure", "cmH₂O"],
      ["charted_flow_l_min", "charted flow", "L/min"], ["spontaneous_breaths_min", "spontaneous rate", "breaths/min"],
    ]) {
      if (obs[key] != null) charted.push(`${label} ${obs[key]} ${unit}`);
    }
    const notes = [
      charted.join(" · "),
      `Compliance is ${inputs.compliance_source}. Resistance is ${inputs.resistance_source}.`,
      data.pattern === "pressure"
        ? "The pressure step is fitted to the observed tidal volume. The scenario holds this pressure fixed."
        : "The model distributes the observed tidal volume evenly over inspiration. The scenario holds inlet flow fixed.",
      "Positive flow enters the lungs. Negative flow leaves them. The same steady cycle repeats three times. Spontaneous effort and leaks are excluded.",
      "The scenario uses retrospective admission codes. They cannot establish disease activity at this chart time. Other conditions are retained for context.",
      "Admission groups · " + (data.diagnosis_groups.join(", ") || "Unavailable"),
    ];
    if (data.scenario) {
      notes.splice(2, 0, `Scenario mechanics · ${fmt(data.scenario.compliance_ml)} mL/cmH₂O compliance · ${fmt(data.scenario.resistance)} cmH₂O·s/L resistance`);
    }
    field("sources").replaceChildren(...notes.map(text => {
      const p = document.createElement("p");
      p.textContent = text;
      return p;
    }));
  }

  async function load(resetTime = false) {
    const id = ++requestId;
    current = null;
    results.hidden = true;
    if (resetTime) {
      time.replaceChildren();
      time.disabled = true;
      const selection = dashboardState.getState().allPatients.find(p => String(p.stay_id) === stay.value);
      const axes = selection?.airflow_conditions;
      change.disabled = !axes || !(axes.resistance.length || axes.compliance.length);
      change.value = change.disabled ? "0" : preferredChange;
      if (selection && !axes) {
        status.textContent = "This server is running an older dashboard API. Open the updated simulator server.";
        return;
      }
    }
    if (!stay.value) {
      status.textContent = "Waiting for an ICU stay…";
      return;
    }
    status.textContent = "Loading charted observations…";
    const params = new URLSearchParams({
      sample: time.value || "0", pattern: pattern.value, change: change.value,
    });
    try {
      const data = await fetchJsonWithTimeout(`/api/simulation/airflow/${stay.value}?${params}`);
      if (id !== requestId || String(data.stay_id) !== stay.value) return;
      if (!time.options.length) {
        time.replaceChildren(...data.chart_times.map((stamp, i) => new Option(stamp, String(i))));
      }
      time.value = String(data.sample);
      time.disabled = time.options.length <= 1;
      current = data;
      describeInputs(data);
      renderComparison(data);
      results.hidden = false;
      renderChart();
      if (typeof Chart === "undefined") status.textContent += " · Chart library unavailable";
    } catch (err) {
      if (id !== requestId) return;
      status.textContent = err.message.includes("(422)")
        ? "Insufficient valid paired measurements for this observation."
        : "Airflow data unavailable. Check the simulator server or select another stay.";
    }
  }

  // Follow monitor selection when it changes. Browsing the sandbox never
  // changes the bedside monitor, its timeline or any controller inputs.
  function populate(state) {
    const options = state.allPatients.map(p => {
      const conditions = Object.values(p.airflow_conditions || {}).flat();
      const label = conditions.length ? conditions.join(" + ") : "Baseline";
      return new Option(`${p.stay_id} · ${label}`, String(p.stay_id));
    });
    stay.replaceChildren(...options);
    if (state.currentStayId) stay.value = String(state.currentStayId);
  }

  dashboardState.subscribe((state, previous) => {
    if (state.allPatients !== previous.allPatients) populate(state);
    const changed = state.currentStayId !== previous.currentStayId;
    if (changed) {
      stay.value = String(state.currentStayId || "");
      current = null;
      requestId++;
      results.hidden = true;
      time.replaceChildren();
      time.disabled = true;
    }
    if (state.activeTab === "simulator" && (changed || state.activeTab !== previous.activeTab || state.allPatients !== previous.allPatients)) {
      if (!current) load(true);
      else dashboardState.getState().charts.airflowChart?.resize();
    }
  });
  stay.addEventListener("change", () => load(true));
  time.addEventListener("change", () => load());
  pattern.addEventListener("change", () => load());
  change.addEventListener("change", () => {
    preferredChange = change.value;
    return load();
  });
  metric.addEventListener("change", renderChart);
})();
