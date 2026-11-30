const $ = (id) => document.getElementById(id);
const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));
const numberText = (value, digits = 1) =>
  Number(value).toFixed(digits).replace(".", ",");

const featureLabels = {
  hist_hr_mean: "média da frequência cardíaca no histórico",
  d7_breakfast_hour: "horário do café da manhã no D7",
  age: "idade",
  bmi: "IMC",
  hdl: "HDL",
  triglycerides: "triglicerídeos",
  vldl: "VLDL",
  weight_lb: "peso",
  chol_hdl_ratio: "relação colesterol/HDL",
  hist_breakfast_calories: "calorias do café da manhã no histórico",
  hist_breakfast_carbs: "carboidratos do café da manhã no histórico",
  hist_breakfast_fat: "gordura do café da manhã no histórico",
  hist_gl_std: "variação da glicose no histórico",
  dinner_hour: "horário do jantar no histórico",
  d3_gl_mean: "glicose média no D3",
  homa_ir: "índice HOMA-IR",
  insulin: "insulina",
  cholesterol: "colesterol",
  d6_gl_mean: "glicose média no D6",
  ldl: "LDL",
  non_hdl: "colesterol não-HDL",
};

let coverageById = new Map();
let activeHistory = [];
let currentFitness = null;

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error("Resposta inválida do servidor local.");
  }
  if (!response.ok && response.status !== 409) {
    throw new Error((body && body.error) || `Falha HTTP ${response.status}`);
  }
  return { response, body };
}

function drawLineChartSvg(containerId, series, yLabel, xLabels = [], xLabel = "") {
  const container = $(containerId);
  if (!container || !series.length || !series.some((item) => item.values.length)) return;
  const width = Math.max(container.clientWidth || 640, 360);
  const height = 300;
  const pad = { left: 78, right: 22, top: 28, bottom: 62 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const values = series.flatMap((item) => item.values).filter(Number.isFinite);
  let low = Math.min(...values);
  let high = Math.max(...values);
  const padding = Math.max((high - low) * 0.12, 1);
  low -= padding;
  high += padding;
  const count = Math.max(...series.map((item) => item.values.length));
  const x = (index) => pad.left + plotWidth * index / Math.max(count - 1, 1);
  const y = (value) => pad.top + plotHeight * (high - value) / Math.max(high - low, 1e-9);
  const grid = Array.from({ length: 5 }, (_, tick) => {
    const position = pad.top + plotHeight * tick / 4;
    const value = high - (high - low) * tick / 4;
    return `<line class="grid-line" x1="${pad.left}" y1="${position}" x2="${width - pad.right}" y2="${position}"/>
      <text class="axis-tick" x="${pad.left - 9}" y="${position + 4}" text-anchor="end">${numberText(value, 0)}</text>`;
  }).join("");
  const colors = ["series--green", "series--blue", "series--amber"];
  const plots = series.map((item, seriesIndex) => {
    const points = item.values.map((value, index) => [x(index), y(value)]);
    const path = points.map(([pointX, pointY], index) =>
      `${index === 0 ? "M" : "L"} ${pointX.toFixed(1)} ${pointY.toFixed(1)}`
    ).join(" ");
    const markers = points.map(([pointX, pointY]) =>
      `<circle class="chart-point ${colors[seriesIndex % colors.length]}" cx="${pointX.toFixed(1)}" cy="${pointY.toFixed(1)}" r="3.5"/>`
    ).join("");
    return `<path class="chart-line ${colors[seriesIndex % colors.length]}" d="${path}"/>${markers}`;
  }).join("");
  const labels = Array.from({ length: count }, (_, index) => {
    const label = xLabels[index] ?? `D${index + 1}`;
    return `<text class="axis-tick" x="${x(index)}" y="${height - pad.bottom + 22}" text-anchor="middle">${esc(label)}</text>`;
  }).join("");
  const legend = series.map((item, index) =>
    `<span class="legend-item"><i class="legend-swatch ${colors[index % colors.length]}"></i>${esc(item.label)}</span>`
  ).join("");
  container.innerHTML = `<svg class="chart-svg dynamic-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)}">
    ${grid}
    <line class="axis-line" x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}"/>
    <line class="axis-line" x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}"/>
    ${plots}${labels}
    <text class="axis-title" transform="translate(24 ${pad.top + plotHeight / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>
    ${xLabel ? `<text class="axis-title" x="${pad.left + plotWidth / 2}" y="${height - 5}" text-anchor="middle">${esc(xLabel)}</text>` : ""}
    </svg><div class="chart-legend">${legend}</div>`;
}

function drawBehaviorChart(rows) {
  const container = $("behavior-chart");
  if (!container || !rows.length) return;
  const width = Math.max(container.clientWidth || 640, 380);
  const height = 300;
  const pad = { left: 70, right: 78, top: 28, bottom: 52 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const calories = rows.map((row) => Number(row.cal_total));
  const carbs = rows.map((row) => Number(row.carbs_total));
  const maxCalories = Math.max(...calories, 1) * 1.08;
  const maxCarbs = Math.max(...carbs, 1) * 1.08;
  const x = (index) => pad.left + plotWidth * index / Math.max(rows.length - 1, 1);
  const yCalories = (value) => pad.top + plotHeight * (1 - value / maxCalories);
  const yCarbs = (value) => pad.top + plotHeight * (1 - value / maxCarbs);
  const grid = Array.from({ length: 5 }, (_, tick) => {
    const position = pad.top + plotHeight * tick / 4;
    return `<line class="grid-line" x1="${pad.left}" y1="${position}" x2="${width - pad.right}" y2="${position}"/>
      <text class="axis-tick axis-tick--calories" x="${pad.left - 8}" y="${position + 4}" text-anchor="end">${numberText(maxCalories * (1 - tick / 4), 0)}</text>
      <text class="axis-tick axis-tick--carbs" x="${width - pad.right + 8}" y="${position + 4}" text-anchor="start">${numberText(maxCarbs * (1 - tick / 4), 0)}</text>`;
  }).join("");
  const makeSeries = (values, valueY, klass) => {
    const points = values.map((value, index) => [x(index), valueY(value)]);
    const path = points.map(([pointX, pointY], index) =>
      `${index === 0 ? "M" : "L"} ${pointX.toFixed(1)} ${pointY.toFixed(1)}`
    ).join(" ");
    const markers = points.map(([pointX, pointY]) =>
      `<circle class="chart-point ${klass}" cx="${pointX.toFixed(1)}" cy="${pointY.toFixed(1)}" r="3.5"/>`
    ).join("");
    return `<path class="chart-line ${klass}" d="${path}"/>${markers}`;
  };
  const dayLabels = rows.map((row, index) =>
    `<text class="axis-tick" x="${x(index)}" y="${height - 18}" text-anchor="middle">D${esc(row.day)}</text>`
  ).join("");
  container.innerHTML = `<svg class="chart-svg dynamic-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Calorias e carboidratos com escalas verticais separadas">
    ${grid}
    <line class="axis-line" x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}"/>
    <line class="axis-line" x1="${width - pad.right}" y1="${pad.top}" x2="${width - pad.right}" y2="${height - pad.bottom}"/>
    <line class="axis-line" x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}"/>
    ${makeSeries(calories, yCalories, "series--green")}${makeSeries(carbs, yCarbs, "series--blue")}${dayLabels}
    <text class="axis-title axis-title--calories" transform="translate(18 ${pad.top + plotHeight / 2}) rotate(-90)" text-anchor="middle">Calorias (kcal)</text>
    <text class="axis-title axis-title--carbs" transform="translate(${width - 18} ${pad.top + plotHeight / 2}) rotate(90)" text-anchor="middle">Carboidratos (g)</text>
    </svg><div class="chart-legend">
    <span class="legend-item"><i class="legend-swatch series--green"></i>Calorias (eixo esquerdo)</span>
    <span class="legend-item"><i class="legend-swatch series--blue"></i>Carboidratos (eixo direito)</span></div>`;
}

function renderHistory(rows) {
  activeHistory = rows;
  drawLineChartSvg(
    "glucose-chart",
    [{ label: "Glicose média", values: rows.map((row) => Number(row.gl_mean)) }],
    "Glicose (mg/dL)",
    rows.map((row) => `D${row.day}`),
  );
  drawBehaviorChart(rows);
  $("history-table").innerHTML = `<table><thead><tr>
    <th>Dia</th><th>Glicose média (mg/dL)</th><th>Calorias (kcal)</th>
    <th>Carboidratos (g)</th><th>Fibra (g)</th><th>Refeições</th><th>Lanches</th>
    </tr></thead><tbody>${rows.map((row) => `<tr>
    <td>D${row.day}</td><td>${numberText(row.gl_mean)}</td>
    <td>${numberText(row.cal_total)}</td><td>${numberText(row.carbs_total)}</td>
    <td>${numberText(row.fiber_total)}</td><td>${row.n_meals}</td><td>${row.n_snacks}</td>
    </tr>`).join("")}</tbody></table>`;
}

async function loadHistory() {
  const participantId = $("participant-select").value;
  if (!participantId) return;
  $("history-status").textContent = "Carregando apenas os dados de D1–D6…";
  try {
    const { body } = await requestJson(
      `/api/history?participant_id=${encodeURIComponent(participantId)}`,
    );
    renderHistory(body.history);
    $("history-status").textContent =
      `Participante ${body.participant_id}: histórico carregado com ${body.history.length} dias.`;
  } catch {
    showOfflineNotice();
    $("history-status").textContent = "Não foi possível carregar o histórico. Verifique o servidor local.";
  }
}

function showOfflineNotice() {
  const notice = $("explorer-offline-notice");
  if (notice) notice.hidden = false;
}

function reasonText(row) {
  if (row?.status === "supported") {
    const count = Number(row.support_valid_training_templates || 0);
    return `Há ${count} trajetórias observadas do treino compatíveis.`;
  }
  const features = row?.out_of_support_features || [];
  if (features.includes("dinner_hour")) {
    return "Falta o horário do jantar no histórico necessário para montar uma comparação confiável.";
  }
  if (features.length) {
    const labels = features.map((name) => featureLabels[name] || name.replaceAll("_", " "));
    return `O perfil ou histórico tem valores fora da faixa observada no treino (OOD): ${labels.join(", ")}.`;
  }
  return "Não há trajetórias observadas do treino compatíveis com o perfil e o histórico deste participante.";
}

function renderSelectionNotice() {
  const participantId = Number($("participant-select").value);
  const row = coverageById.get(participantId);
  const container = $("participant-support");
  $("recommendation-result").innerHTML = "";
  $("fitness-chart").hidden = true;
  currentFitness = null;
  if (!row) {
    container.innerHTML = "";
    $("recommendation-status").textContent = "";
    return;
  }
  if (row.status !== "supported") {
    const text = reasonText(row);
    container.innerHTML = `<aside class="notice" role="status">
      <h3>Sem recomendação: motivo em linguagem simples</h3>
      <p>${esc(text)}</p>
      <p>Nenhum plano ou previsão será mostrado para este participante.</p>
      </aside>`;
    $("recommendation-status").textContent = "Participante bloqueado pelas verificações de suporte.";
  } else {
    container.innerHTML = `<aside class="notice notice--supported" role="status">
      <h3>Há trajetórias de treino compatíveis</h3>
      <p>${esc(reasonText(row))} A busca usará apenas o histórico D1–D6.</p>
      </aside>`;
    $("recommendation-status").textContent = "";
  }
}

function redrawExplorerCharts() {
  if (activeHistory.length) {
    drawLineChartSvg(
      "glucose-chart",
      [{ label: "Glicose média", values: activeHistory.map((row) => Number(row.gl_mean)) }],
      "Glicose (mg/dL)",
      activeHistory.map((row) => `D${row.day}`),
    );
    drawBehaviorChart(activeHistory);
  }
  if (currentFitness) {
    drawLineChartSvg(
      "fitness-chart",
      currentFitness.series,
      "Glicose prevista (mg/dL)",
      currentFitness.labels,
      "Geração",
    );
  }
}

function renderBlocked(body) {
  const row = coverageById.get(Number(body.participant_id));
  const explanation = reasonText({
    out_of_support_features: body.out_of_support_features?.length
      ? body.out_of_support_features
      : row?.out_of_support_features,
  });
  $("recommendation-result").innerHTML = `<aside class="notice" role="status">
    <h3>Sem recomendação: motivo em linguagem simples</h3>
    <p>${esc(explanation)}</p>
    <p>Nenhum plano ou previsão foi apresentado porque não há comparação prospectiva com suporte suficiente.</p>
    </aside>`;
  $("fitness-chart").hidden = true;
}

function renderPlanRows(reference, selected, referenceId, selectedId) {
  const metrics = [
    ["Calorias (kcal)", "cal_total", 0],
    ["Carboidratos (g)", "carbs_total", 1],
    ["Proteína (g)", "protein_total", 1],
    ["Gordura (g)", "fat_total", 1],
    ["Fibra (g)", "fiber_total", 1],
    ["Refeições", "n_meals", 0],
    ["Lanches", "n_snacks", 0],
  ];
  const baseByDay = new Map(reference.map((row) => [Number(row.day), row]));
  const tableRows = [];
  const dayCards = selected.map((row) => {
    const base = baseByDay.get(Number(row.day));
    if (!base) return "";
    const cells = metrics.map(([label, field, digits]) => {
      const oldValue = Number(base[field]);
      const newValue = Number(row[field]);
      const difference = newValue - oldValue;
      const scale = Math.max(oldValue, newValue, 1);
      const deltaClass = difference < 0
        ? "metric-delta--lower"
        : difference > 0 ? "metric-delta--higher" : "metric-delta--equal";
      const diff = `${difference > 0 ? "+" : difference < 0 ? "−" : ""}${numberText(Math.abs(difference), digits)}`;
      return `<div class="plan-metric">
        <div class="plan-metric-heading"><span>${esc(label)}</span>
        <span class="metric-delta ${deltaClass}">Δ ${diff}</span></div>
        <div class="comparison-bar comparison-bar--reference" role="img" aria-label="Referência: ${numberText(oldValue, digits)}">
          <span class="comparison-bar-label">Ref.</span><span class="comparison-bar-track"><i style="width:${oldValue / scale * 100}%"></i></span>
          <strong>${numberText(oldValue, digits)}</strong></div>
        <div class="comparison-bar comparison-bar--selected" role="img" aria-label="Plano: ${numberText(newValue, digits)}">
          <span class="comparison-bar-label">Plano</span><span class="comparison-bar-track"><i style="width:${newValue / scale * 100}%"></i></span>
          <strong>${numberText(newValue, digits)}</strong></div>
      </div>`;
    }).join("");
    const tableCells = metrics.map(([label, field, digits]) => {
      const oldValue = Number(base[field]);
      const newValue = Number(row[field]);
      const difference = newValue - oldValue;
      const diff = `${difference > 0 ? "+" : difference < 0 ? "−" : ""}${numberText(Math.abs(difference), digits)}`;
      return `<td data-label="${esc(label)}"><div class="plan-values">
        <span>Ref. <strong>${numberText(oldValue, digits)}</strong></span>
        <span>Plano <strong>${numberText(newValue, digits)}</strong></span>
        <span class="difference">Δ ${diff}</span></div></td>`;
    }).join("");
    tableRows.push(`<tr><th scope="row">D${row.day}</th>${tableCells}</tr>`);
    return `<article class="plan-day-card"><h3>D${row.day}</h3>${cells}</article>`;
  }).join("");
  return `<p class="plan-legend">Trajetória observada em participante do treino (${esc(selectedId)}), não é plano criado livremente.</p>
    <div class="bar-legend"><span><i class="legend-box legend-box--reference"></i>Referência</span>
    <span><i class="legend-box legend-box--selected"></i>Plano</span>
    <span>Δ = plano − referência; verde indica valor menor e âmbar valor maior.</span></div>
    <div class="plan-day-grid">${dayCards}</div>
    <details class="full-table"><summary>Ver tabela completa</summary>
    <div class="table-scroll"><table class="plan-table"><thead><tr><th>Dia</th>
    ${metrics.map(([label]) => `<th>${esc(label)}</th>`).join("")}</tr></thead>
    <tbody>${tableRows.join("")}</tbody></table></div></details>
    <p class="muted">Referência: trajetória de treino (${esc(referenceId)}). Δ = plano selecionado − referência.</p>`;
}

function renderSuccess(body) {
  const reference = body.baseline_plan || [];
  const selected = body.recommended_plan || [];
  $("recommendation-result").innerHTML = `
    <div class="notice notice--supported">
      <h3>Busca concluída para avaliação experimental</h3>
      <p>Referência prevista: <strong>${numberText(body.baseline_prediction_mg_dl, 2)} mg/dL</strong>;
      melhor previsão: <strong>${numberText(body.recommended_prediction_mg_dl, 2)} mg/dL</strong>;
      diferença: <strong>${numberText(body.predicted_change_mg_dl, 2)} mg/dL</strong>.</p>
      <p>Diferença entre previsões, não efeito clínico ou causal.</p>
    </div>
    ${renderPlanRows(
      reference,
      selected,
      body.baseline_source_training_participant_id,
      body.recommended_source_training_participant_id,
    )}
    <p class="muted">Execução ${esc(body.run_id)} · semente ${body.seed}.</p>`;

  const history = body.fitness_history || [];
  const canvas = $("fitness-chart");
  canvas.hidden = false;
  currentFitness = {
    series: [
      { label: "Melhor previsão", values: history.map((row) => Number(row.best_fitness)) },
      { label: "Média da população", values: history.map((row) => Number(row.mean_fitness)) },
    ],
    labels: history.map((row) => `G${row.generation}`),
  };
  drawLineChartSvg(
    "fitness-chart",
    currentFitness.series,
    "Glicose prevista (mg/dL)",
    currentFitness.labels,
    "Geração",
  );
}

async function runRecommendation() {
  const button = $("run-recommendation");
  button.disabled = true;
  $("recommendation-status").textContent = "Executando a busca experimental…";
  $("recommendation-result").innerHTML = "";
  const payload = {
    participant_id: Number($("participant-select").value),
    seed: Number($("run-seed").value),
    population_size: Number($("population-size").value),
    generations: Number($("generation-count").value),
    crossover_rate: Number($("crossover-rate").value),
    mutation_rate: Number($("mutation-rate").value),
  };
  try {
    const { response, body } = await requestJson("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.status === 409 || body.status === "blocked_no_supported_recommendation") {
      $("recommendation-status").textContent = "Busca concluída sem plano suportado.";
      renderBlocked(body);
    } else {
      $("recommendation-status").textContent = "Busca concluída.";
      renderSuccess(body);
    }
  } catch {
    showOfflineNotice();
    $("recommendation-status").textContent =
      "Não foi possível concluir a busca. Verifique o servidor local e os parâmetros.";
  } finally {
    button.disabled = false;
  }
}

async function initialize() {
  $("load-history").addEventListener("click", loadHistory);
  $("run-recommendation").addEventListener("click", runRecommendation);
  $("participant-select").addEventListener("change", () => {
    loadHistory();
    renderSelectionNotice();
  });
  $("explorer").addEventListener("toggle", () => {
    if ($("explorer").open) redrawExplorerCharts();
  });
  try {
    const [{ body: participantBody }, { body: coverageBody }] = await Promise.all([
      requestJson("/api/participants"),
      requestJson("/api/coverage"),
    ]);
    coverageById = new Map(
      (coverageBody.participants || []).map((row) => [Number(row.participant_id), row]),
    );
    const select = $("participant-select");
    select.innerHTML = participantBody.participants.map((participant) =>
      `<option value="${participant.participant_id}">Participante ${participant.participant_id}</option>`
    ).join("");
    const demoParticipant = coverageBody.demo_participant_id;
    if (demoParticipant != null && participantBody.participants.some(
      (participant) => Number(participant.participant_id) === Number(demoParticipant),
    )) {
      select.value = String(demoParticipant);
    }
    if (participantBody.participants.length) {
      renderSelectionNotice();
      await loadHistory();
    } else {
      $("history-status").textContent = "Nenhum participante elegível disponível.";
    }
  } catch {
    showOfflineNotice();
    $("history-status").textContent =
      "A área de exploração não está disponível nesta página.";
  }
}

document.addEventListener("DOMContentLoaded", initialize);
window.addEventListener("resize", () => {
  redrawExplorerCharts();
});

let printDetailsState = [];
window.addEventListener("beforeprint", () => {
  const details = Array.from(document.querySelectorAll("details"));
  printDetailsState = details.map((element) => [element, element.open]);
  details.forEach((element) => { element.open = true; });
});
window.addEventListener("afterprint", () => {
  printDetailsState.forEach(([element, wasOpen]) => { element.open = wasOpen; });
  printDetailsState = [];
});
