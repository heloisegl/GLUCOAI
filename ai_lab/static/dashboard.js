const $ = (id) => document.getElementById(id);
const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));
const numberText = (value, digits = 1) =>
  value == null || !Number.isFinite(Number(value))
    ? "—"
    : Number(value).toFixed(digits).replace(".", ",");

const demoData = JSON.parse($("dashboard-demo-data").textContent);
const demoParticipantId = Number(demoData.participant_id);
const demoPlanHtml = $("participant-recommended-plan").innerHTML;
const historyLabels = {
  day: "Dia",
  n_minutes: "Minutos registrados",
  glucose_coverage: "Cobertura da glicose",
  day_complete: "Dia completo",
  gl_mean: "Glicose média (mg/dL)",
  gl_std: "Desvio padrão da glicose",
  gl_min: "Glicose mínima (mg/dL)",
  gl_max: "Glicose máxima (mg/dL)",
  gl_cv: "Coeficiente de variação da glicose",
  tir: "Tempo na faixa (%)",
  tar: "Tempo acima da faixa (%)",
  tbr: "Tempo abaixo da faixa (%)",
  n_meals: "Refeições",
  n_snacks: "Lanches",
  cal_total: "Energia total (kcal)",
  carbs_total: "Carboidratos totais (g)",
  protein_total: "Proteína total (g)",
  fat_total: "Gordura total (g)",
  fiber_total: "Fibra total (g)",
  breakfast_calories: "Café da manhã · kcal",
  breakfast_carbs: "Café da manhã · carboidratos (g)",
  breakfast_protein: "Café da manhã · proteína (g)",
  breakfast_fat: "Café da manhã · gordura (g)",
  breakfast_fiber: "Café da manhã · fibra (g)",
  breakfast_hour: "Horário do café da manhã",
  lunch_calories: "Almoço · kcal",
  lunch_carbs: "Almoço · carboidratos (g)",
  lunch_protein: "Almoço · proteína (g)",
  lunch_fat: "Almoço · gordura (g)",
  lunch_fiber: "Almoço · fibra (g)",
  lunch_hour: "Horário do almoço",
  dinner_calories: "Jantar · kcal",
  dinner_carbs: "Jantar · carboidratos (g)",
  dinner_protein: "Jantar · proteína (g)",
  dinner_fat: "Jantar · gordura (g)",
  dinner_fiber: "Jantar · fibra (g)",
  dinner_hour: "Horário do jantar",
  snack_calories: "Lanches · kcal",
  snack_carbs: "Lanches · carboidratos (g)",
  snack_protein: "Lanches · proteína (g)",
  snack_fat: "Lanches · gordura (g)",
  snack_fiber: "Lanches · fibra (g)",
  first_meal_hour: "Horário da primeira refeição",
  last_meal_hour: "Horário da última refeição",
  activity_coverage: "Cobertura da atividade",
  mets_coverage: "Cobertura de METs",
  hr_mean: "Frequência cardíaca média",
  hr_max: "Frequência cardíaca máxima",
  mets_mean: "METs médios",
  active_min: "Minutos ativos",
  cal_activity_sum: "Gasto da atividade (kcal)",
};
const profileLabels = {
  age: "Idade (anos)",
  gender: "Gênero registrado",
  bmi: "IMC",
  weight_lb: "Peso (lb)",
  height_in: "Altura (pol.)",
  ethnicity: "Grupo étnico registrado",
  a1c: "Hemoglobina A1c",
  fasting_glu: "Glicose em jejum",
  insulin: "Insulina",
  triglycerides: "Triglicerídeos",
  cholesterol: "Colesterol total",
  hdl: "HDL",
  non_hdl: "Não-HDL",
  ldl: "LDL",
  vldl: "VLDL",
  chol_hdl_ratio: "Relação colesterol/HDL",
  homa_ir: "HOMA-IR",
};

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
let activeProfile = {};
let activeParticipantContext = { split: "test", eligible: true };
let currentFitness = null;
let recommendationsByParticipant = new Map();
let participantContextById = new Map();
let sessionRunHistory = [];
let isSearchRunning = false;
let activeRunParticipantId = null;

const splitLabels = {
  train: "treino",
  valid: "validação",
  test: "teste",
  ineligible: "não elegível",
};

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
  const normalized = series.map((item) => ({
    ...item,
    values: item.values.map((value) =>
      value == null || !Number.isFinite(Number(value)) ? null : Number(value)
    ),
  }));
  const values = normalized.flatMap((item) => item.values)
    .filter((value) => value != null);
  if (!values.length) {
    container.innerHTML = `<p class="muted">Dados não disponíveis para ${esc(yLabel.toLowerCase())}.</p>`;
    return;
  }
  let low = Math.min(...values);
  let high = Math.max(...values);
  const padding = Math.max((high - low) * 0.12, 1);
  low -= padding;
  high += padding;
  const count = Math.max(...normalized.map((item) => item.values.length));
  const x = (index) => pad.left + plotWidth * index / Math.max(count - 1, 1);
  const y = (value) => pad.top + plotHeight * (high - value) / Math.max(high - low, 1e-9);
  const grid = Array.from({ length: 5 }, (_, tick) => {
    const position = pad.top + plotHeight * tick / 4;
    const value = high - (high - low) * tick / 4;
    return `<line class="grid-line" x1="${pad.left}" y1="${position}" x2="${width - pad.right}" y2="${position}"/>
      <text class="axis-tick" x="${pad.left - 9}" y="${position + 4}" text-anchor="end">${numberText(value, 0)}</text>`;
  }).join("");
  const colors = ["series--green", "series--blue", "series--amber"];
  const plots = normalized.map((item, seriesIndex) => {
    let activeSegment = false;
    const path = item.values.map((value, index) => {
      if (value == null) {
        activeSegment = false;
        return "";
      }
      const command = activeSegment ? "L" : "M";
      activeSegment = true;
      return `${command} ${x(index).toFixed(1)} ${y(value).toFixed(1)}`;
    }).filter(Boolean).join(" ");
    const markers = item.values.map((value, index) => value == null ? "" :
      `<circle class="chart-point ${colors[seriesIndex % colors.length]}" cx="${x(index).toFixed(1)}" cy="${y(value).toFixed(1)}" r="3.5"/>`
    ).join("");
    return `<path class="chart-line ${colors[seriesIndex % colors.length]}" d="${path}"/>${markers}`;
  }).join("");
  const labels = Array.from({ length: count }, (_, index) => {
    const label = xLabels[index] ?? `D${index + 1}`;
    return `<text class="axis-tick" x="${x(index)}" y="${height - pad.bottom + 22}" text-anchor="middle">${esc(label)}</text>`;
  }).join("");
  const legend = normalized.map((item, index) =>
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

function drawDualLineChartSvg(containerId, leftSeries, rightSeries, leftLabel, rightLabel, xLabels) {
  const container = $(containerId);
  if (!container || !leftSeries.values.length || !rightSeries.values.length) return;
  const width = Math.max(container.clientWidth || 640, 380);
  const height = 300;
  const pad = { left: 70, right: 78, top: 28, bottom: 52 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const valid = (values) => values.map((value) =>
    value == null || !Number.isFinite(Number(value)) ? null : Number(value)
  );
  const leftValues = valid(leftSeries.values);
  const rightValues = valid(rightSeries.values);
  if (!leftValues.some((value) => value != null)
    || !rightValues.some((value) => value != null)) {
    container.innerHTML = `<p class="muted">Dados não disponíveis para os dois indicadores deste gráfico.</p>`;
    return;
  }
  const leftMax = Math.max(...leftValues.filter((value) => value != null), 1) * 1.08;
  const rightMax = Math.max(...rightValues.filter((value) => value != null), 1) * 1.08;
  const count = Math.max(leftValues.length, rightValues.length);
  const x = (index) => pad.left + plotWidth * index / Math.max(count - 1, 1);
  const leftY = (value) => pad.top + plotHeight * (1 - value / leftMax);
  const rightY = (value) => pad.top + plotHeight * (1 - value / rightMax);
  const grid = Array.from({ length: 5 }, (_, tick) => {
    const position = pad.top + plotHeight * tick / 4;
    return `<line class="grid-line" x1="${pad.left}" y1="${position}" x2="${width - pad.right}" y2="${position}"/>
      <text class="axis-tick axis-tick--calories" x="${pad.left - 8}" y="${position + 4}" text-anchor="end">${numberText(leftMax * (1 - tick / 4), 0)}</text>
      <text class="axis-tick axis-tick--carbs" x="${width - pad.right + 8}" y="${position + 4}" text-anchor="start">${numberText(rightMax * (1 - tick / 4), 0)}</text>`;
  }).join("");
  const makeSeries = (values, valueY, klass) => {
    let activeSegment = false;
    const path = values.map((value, index) => {
      if (value == null) {
        activeSegment = false;
        return "";
      }
      const command = activeSegment ? "L" : "M";
      activeSegment = true;
      return `${command} ${x(index).toFixed(1)} ${valueY(value).toFixed(1)}`;
    }).filter(Boolean).join(" ");
    const markers = values.map((value, index) => value == null ? "" :
      `<circle class="chart-point ${klass}" cx="${x(index).toFixed(1)}" cy="${valueY(value).toFixed(1)}" r="3.5"/>`
    ).join("");
    return `<path class="chart-line ${klass}" d="${path}"/>${markers}`;
  };
  const dayLabels = xLabels.map((label, index) =>
    `<text class="axis-tick" x="${x(index)}" y="${height - 18}" text-anchor="middle">${esc(label)}</text>`
  ).join("");
  container.innerHTML = `<svg class="chart-svg dynamic-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(leftLabel)} e ${esc(rightLabel)} com escalas verticais separadas">
    ${grid}
    <line class="axis-line" x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}"/>
    <line class="axis-line" x1="${width - pad.right}" y1="${pad.top}" x2="${width - pad.right}" y2="${height - pad.bottom}"/>
    <line class="axis-line" x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}"/>
    ${makeSeries(leftValues, leftY, "series--green")}${makeSeries(rightValues, rightY, "series--blue")}${dayLabels}
    <text class="axis-title axis-title--calories" transform="translate(18 ${pad.top + plotHeight / 2}) rotate(-90)" text-anchor="middle">${esc(leftLabel)}</text>
    <text class="axis-title axis-title--carbs" transform="translate(${width - 18} ${pad.top + plotHeight / 2}) rotate(90)" text-anchor="middle">${esc(rightLabel)}</text>
    </svg><div class="chart-legend">
    <span class="legend-item"><i class="legend-swatch series--green"></i>${esc(leftSeries.label)}</span>
    <span class="legend-item"><i class="legend-swatch series--blue"></i>${esc(rightSeries.label)}</span></div>`;
}

function renderHistory(rows) {
  activeHistory = rows;
  if (!rows.length) {
    $("history-table").innerHTML = '<p class="muted">Não há registros diários para este participante.</p>';
    return;
  }
  const columns = Object.keys(rows[0]);
  const headings = columns.map((column) =>
    `<th>${esc(historyLabels[column] || column.replaceAll("_", " "))}</th>`
  ).join("");
  const tableRows = rows.map((row) => `<tr>${columns.map((column) => {
    const value = row[column];
    const formatted = typeof value === "boolean"
      ? (value ? "Sim" : "Não")
      : typeof value === "number" ? numberText(value, Number.isInteger(value) ? 0 : 2)
        : value == null ? "—" : esc(value);
    return `<td>${formatted}</td>`;
  }).join("")}</tr>`).join("");
  $("history-table").innerHTML = `<table class="wide-history-table"><thead><tr>${headings}</tr></thead>
    <tbody>${tableRows}</tbody></table>`;
}

function renderObservedDayCards(rows) {
  const fields = [
    ["Glicose média", "gl_mean", "mg/dL"],
    ["Energia", "cal_total", "kcal"],
    ["Carboidratos", "carbs_total", "g"],
    ["Proteína", "protein_total", "g"],
    ["Gordura", "fat_total", "g"],
    ["Fibra", "fiber_total", "g"],
    ["Refeições", "n_meals", ""],
    ["Lanches", "n_snacks", ""],
    ["Minutos ativos", "active_min", "min"],
    ["Gasto da atividade", "cal_activity_sum", "kcal"],
  ];
  $("observed-day-cards").innerHTML = rows.map((row) => `
    <article class="observed-day-card">
      <header><h3>D${esc(row.day)}</h3><span>Observado</span></header>
      <dl>${fields.map(([label, key, unit]) => `
        <div><dt>${label}</dt><dd>${numberText(row[key], key === "n_meals" || key === "n_snacks" ? 0 : 1)}
        ${unit ? `<small>${unit}</small>` : ""}</dd></div>`).join("")}
      </dl>
    </article>`).join("");
}

function renderHistoryCharts(rows, participantId) {
  const xLabels = rows.map((row) => `D${row.day}`);
  drawLineChartSvg(
    "glucose-chart",
    [{ label: "Glicose média", values: rows.map((row) => row.gl_mean) }],
    "Glicose média (mg/dL)",
    xLabels,
  );
  drawLineChartSvg(
    "glucose-range-chart",
    [
      { label: "Mínima", values: rows.map((row) => row.gl_min) },
      { label: "Média", values: rows.map((row) => row.gl_mean) },
      { label: "Máxima", values: rows.map((row) => row.gl_max) },
    ],
    "Glicose (mg/dL)",
    xLabels,
  );
  drawDualLineChartSvg(
    "behavior-chart",
    { label: "Energia (eixo esquerdo)", values: rows.map((row) => row.cal_total) },
    { label: "Carboidratos (eixo direito)", values: rows.map((row) => row.carbs_total) },
    "Energia (kcal)",
    "Carboidratos (g)",
    xLabels,
  );
  drawLineChartSvg(
    "macro-chart",
    [
      { label: "Carboidratos", values: rows.map((row) => row.carbs_total) },
      { label: "Proteína", values: rows.map((row) => row.protein_total) },
      { label: "Gordura", values: rows.map((row) => row.fat_total) },
      { label: "Fibra", values: rows.map((row) => row.fiber_total) },
    ],
    "Quantidade (g)",
    xLabels,
  );
  drawLineChartSvg(
    "glucose-ranges-chart",
    [
      { label: "Na faixa", values: rows.map((row) => row.tir) },
      { label: "Acima da faixa", values: rows.map((row) => row.tar) },
      { label: "Abaixo da faixa", values: rows.map((row) => row.tbr) },
    ],
    "Tempo (%)",
    xLabels,
  );
  drawDualLineChartSvg(
    "activity-chart",
    { label: "Minutos ativos (eixo esquerdo)", values: rows.map((row) => row.active_min) },
    { label: "Gasto da atividade (eixo direito)", values: rows.map((row) => row.cal_activity_sum) },
    "Minutos",
    "Gasto (kcal)",
    xLabels,
  );
  drawDualLineChartSvg(
    "physiology-chart",
    { label: "Frequência cardíaca média (eixo esquerdo)", values: rows.map((row) => row.hr_mean) },
    { label: "METs médios (eixo direito)", values: rows.map((row) => row.mets_mean) },
    "Frequência cardíaca",
    "METs",
    xLabels,
  );
  $("charts-participant-title").textContent =
    `Participante ${participantId} · gráficos dos dados observados D1–D6.`;
  renderPredictionChart(Number(participantId));
  renderFitnessChart(Number(participantId));
}

function renderPredictionChart(participantId) {
  const report = recommendationsByParticipant.get(participantId) || coverageById.get(participantId);
  const card = $("prediction-chart-card");
  if (participantContextById.get(participantId)?.split !== "test"
    || !report || !["supported", "completed"].includes(report.status)) {
    card.hidden = true;
    return;
  }
  const baseline = Number(report.baseline_prediction_mg_dl);
  const best = Number(report.recommended_prediction_mg_dl ?? report.best_prediction_mg_dl);
  if (!Number.isFinite(baseline) || !Number.isFinite(best)) {
    card.hidden = true;
    return;
  }
  const values = [["Referência", baseline], ["Melhor plano", best]];
  if (participantId === demoParticipantId && demoData.minimum_enumerated != null) {
    values.push(["Mínimo enumerado", Number(demoData.minimum_enumerated)]);
  }
  const width = Math.max($("prediction-chart").clientWidth || 640, 380);
  const height = 300;
  const margin = { left: 76, right: 24, top: 34, bottom: 62 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const maxValue = Math.max(...values.map((entry) => entry[1]), 1) * 1.15;
  const band = plotWidth / values.length;
  const colors = ["#707e88", "#176b9a", "#176a43"];
  const bars = values.map(([label, value], index) => {
    const barHeight = Number(value) / maxValue * plotHeight;
    const x = margin.left + band * (index + 0.5);
    const y = margin.top + plotHeight - barHeight;
    return `<rect class="bar" x="${x - band * .27}" y="${y}" width="${band * .54}" height="${barHeight}" fill="${colors[index]}"/>
      <text class="bar-value" x="${x}" y="${y - 8}" text-anchor="middle">${numberText(value, 2)}</text>
      <text class="axis-tick" x="${x}" y="${height - margin.bottom + 22}" text-anchor="middle">${esc(label)}</text>`;
  }).join("");
  const grid = Array.from({ length: 5 }, (_, tick) => {
    const value = maxValue * (1 - tick / 4);
    const y = margin.top + plotHeight * tick / 4;
    return `<line class="grid-line" x1="${margin.left}" y1="${y}" x2="${width - margin.right}" y2="${y}"/>
      <text class="axis-tick" x="${margin.left - 9}" y="${y + 4}" text-anchor="end">${numberText(value, 0)}</text>`;
  }).join("");
  $("prediction-chart").innerHTML = `<svg class="chart-svg dynamic-chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Previsões do participante ${participantId}">
    ${grid}${bars}
    <line class="axis-line" x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}"/>
    <line class="axis-line" x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height - margin.bottom}"/>
    <text class="axis-title" transform="translate(24 ${margin.top + plotHeight / 2}) rotate(-90)" text-anchor="middle">Glicose prevista (mg/dL)</text>
    <text class="chart-footnote" x="${width / 2}" y="${height - 5}" text-anchor="middle">Eixo vertical a partir de zero; estimativas do modelo.</text>
    </svg>`;
  card.hidden = false;
}

function renderFitnessChart(participantId) {
  const card = $("fitness-chart-card");
  if (participantContextById.get(participantId)?.split !== "test") {
    card.hidden = true;
    return;
  }
  const result = recommendationsByParticipant.get(participantId);
  const history = result
    ? (result.status === "completed" ? result.fitness_history : [])
    : (participantId === demoParticipantId ? demoData.fitness_history : []);
  if (!history?.length) {
    card.hidden = true;
    return;
  }
  drawLineChartSvg(
    "fitness-chart",
    [
      { label: "Melhor previsão", values: history.map((row) => Number(row.best_fitness)) },
      { label: "Média da população", values: history.map((row) => Number(row.mean_fitness)) },
    ],
    "Glicose prevista (mg/dL)",
    history.map((row) => `G${row.generation}`),
    "Geração",
  );
  card.hidden = false;
}

function renderParticipantPlan(rows, participantId, context = activeParticipantContext) {
  renderObservedDayCards(rows);
  const coverage = coverageById.get(participantId);
  const recommendation = recommendationsByParticipant.get(participantId);
  const target = $("participant-recommended-plan");
  const status = $("participant-plan-status");
  if (context.split !== "test") {
    target.hidden = true;
    status.hidden = false;
    status.classList.remove("notice--blocked");
    const explanation = context.split === "ineligible"
      ? "Este participante está marcado como não elegível para a avaliação do modelo."
      : `Este participante pertence ao conjunto de ${splitLabels[context.split] || "fora do teste"}.`;
    status.innerHTML = `<h3>Análise descritiva de D1–D6</h3>
      <p>${explanation} O painel mostra seu histórico, mas não gera plano ou previsão para participantes fora do teste.</p>`;
    return;
  }
  if (recommendation?.status === "blocked") {
    target.hidden = true;
    status.hidden = false;
    status.classList.add("notice--blocked");
    status.innerHTML = `<h3>Sem recomendação para o participante ${participantId}</h3>
      <p>${esc(reasonText(recommendation))}</p>
      <p>O histórico observado permanece disponível; não são exibidas previsões nem planos.</p>`;
    return;
  }
  if (recommendation?.status === "completed") {
    target.hidden = false;
    target.innerHTML = `${renderPlanRows(
      recommendation.baseline_plan,
      recommendation.recommended_plan,
      recommendation.baseline_source_training_participant_id,
      recommendation.recommended_source_training_participant_id,
    )}<div class="notice notice--supported"><p>Referência prevista: ${numberText(recommendation.baseline_prediction_mg_dl, 2)} mg/dL; melhor plano previsto: ${numberText(recommendation.recommended_prediction_mg_dl, 2)} mg/dL; diferença: ${numberText(recommendation.predicted_change_mg_dl, 2)} mg/dL.</p><p>Estimativas do modelo, não efeito clínico ou causal.</p></div>`;
    status.hidden = true;
    return;
  }
  if (participantId === demoParticipantId && coverage?.status === "supported") {
    target.innerHTML = demoPlanHtml;
    target.hidden = false;
    status.hidden = true;
    return;
  }
  target.hidden = true;
  status.hidden = false;
  status.classList.toggle("notice--blocked", coverage?.status !== "supported");
  status.innerHTML = coverage?.status === "supported"
    ? `<h3>Histórico completo do participante ${participantId} carregado</h3>
      <p>Há suporte observado, mas ainda não existe uma execução registrada para D7–D9. Use “Executar busca experimental” na seção Explorar para avaliar um plano.</p>`
    : `<h3>Sem recomendação para o participante ${participantId}</h3>
      <p>${esc(reasonText(coverage || {}))}</p>
      <p>O comportamento observado acima continua disponível; não são exibidas previsões nem planos sem suporte.</p>`;
}

function meanOf(rows, key) {
  const values = rows.map((row) => Number(row[key])).filter(Number.isFinite);
  return values.length
    ? values.reduce((total, value) => total + value, 0) / values.length
    : null;
}

function renderSummaryParticipant(participantId, rows, profile = {}, context = activeParticipantContext) {
  participantId = Number(participantId);
  activeParticipantContext = context;
  participantContextById.set(participantId, context);
  const coverage = coverageById.get(participantId);
  const recommendation = recommendationsByParticipant.get(participantId);
  const report = recommendation || coverage;
  const isTestParticipant = context.split === "test";
  const supported = isTestParticipant && coverage?.status === "supported";
  const isBlocked = !isTestParticipant || recommendation?.status === "blocked"
    || (!supported && recommendation?.status !== "completed");
  const status = !isTestParticipant
    ? "análise descritiva"
    : isBlocked ? "bloqueado pelas regras de suporte" : "com suporte para avaliação";
  const splitLabel = splitLabels[context.split] || "fora do teste";
  $("summary-participant-status").textContent =
    `Participante ${participantId} · ${splitLabel} · ${status}`;
  activeProfile = profile;

  const summaries = [
    ["Glicose média D1–D6", meanOf(rows, "gl_mean"), "mg/dL"],
    ["Energia média por dia", meanOf(rows, "cal_total"), "kcal"],
    ["Carboidratos médios por dia", meanOf(rows, "carbs_total"), "g"],
    ["Fibra média por dia", meanOf(rows, "fiber_total"), "g"],
    ["Refeições médias por dia", meanOf(rows, "n_meals"), "por dia"],
    ["Lanches médios por dia", meanOf(rows, "n_snacks"), "por dia"],
  ];
  $("summary-observed").innerHTML = summaries.map(([label, value, unit]) => `
    <article class="summary-stat">
      <span>${esc(label)}</span>
      <strong>${value == null ? "—" : numberText(value, 1)}
        <small>${esc(unit)}</small></strong>
    </article>`).join("");
  renderProfile(activeProfile);

  const forecast = $("summary-forecast");
  const baseline = Number(report?.baseline_prediction_mg_dl);
  const best = Number(report?.recommended_prediction_mg_dl ?? report?.best_prediction_mg_dl);
  if (isBlocked || !Number.isFinite(baseline) || !Number.isFinite(best)) {
    const explanation = !isTestParticipant
      ? context.split === "ineligible"
        ? "Este participante não é elegível para a avaliação do modelo; somente os dados observados D1–D6 são mostrados."
        : `Este participante pertence ao conjunto de ${splitLabels[context.split] || "fora do teste"}. Por separação metodológica, planos e previsões são disponibilizados apenas para o conjunto de teste.`
      : reasonText(recommendation?.status === "blocked" ? recommendation : coverage || {});
    forecast.innerHTML = `<aside class="notice notice--blocked">
      <h3>Sem recomendação para o participante ${esc(participantId)}</h3>
      <p>${esc(explanation)}</p>
      <p>Nenhuma previsão é exibida porque o relatório não registra uma comparação com suporte suficiente.</p>
      <a class="button button--link" href="#explorer">Ver histórico e análise completa</a>
      </aside>`;
  } else {
    const difference = Number(report.predicted_change_mg_dl ?? report.predicted_difference_mg_dl);
    const mae = Number(forecast.dataset.testMae);
    const referenceId = report.baseline_source_training_participant_id;
    const selectedId = report.recommended_source_training_participant_id
      ?? report.best_source_training_participant_id;
    const differenceLabel = `${difference > 0 ? "+" : difference < 0 ? "−" : ""}${numberText(Math.abs(difference), 2)}`;
    const arrow = difference < 0 ? "↓" : difference > 0 ? "↑" : "→";
    const warning = Number.isFinite(mae) && Math.abs(difference) < mae
      ? `A diferença prevista é menor que o MAE de teste (${numberText(mae, 2)} mg/dL); não é efeito clínico nem causal.`
      : `A diferença prevista é uma estimativa do modelo, não um efeito clínico nem causal.${Number.isFinite(mae) ? ` O MAE de teste é ${numberText(mae, 2)} mg/dL.` : ""}`;
    forecast.innerHTML = `<div class="kpi-grid">
      <article class="kpi-card kpi-card--reference">
        <h3>Referência prevista</h3><p class="kpi-value">${numberText(baseline, 2)}<span>mg/dL</span></p>
        <p class="kpi-note">Trajetória de treino ${esc(referenceId ?? "—")}</p>
      </article>
      <article class="kpi-card kpi-card--best">
        <h3>Melhor plano previsto</h3><p class="kpi-value">${numberText(best, 2)}<span>mg/dL</span></p>
        <p class="kpi-note">Trajetória de treino ${esc(selectedId ?? "—")}</p>
      </article>
      <article class="kpi-card kpi-card--delta">
        <h3>Diferença prevista</h3><p class="kpi-value"><span class="kpi-arrow" aria-hidden="true">${arrow}</span>
        ${differenceLabel}<span>mg/dL</span></p><p class="kpi-note">Melhor plano − referência</p>
      </article>
      </div><p class="caution">${esc(warning)}</p>`;
  }
  renderParticipantPlan(rows, participantId, context);
  renderHistoryCharts(rows, participantId);
  renderHistoricalRuns(participantId);
  updateCoverageHighlight(participantId);
}

function renderProfile(profile) {
  if (profile == null) {
    $("participant-profile").innerHTML = `<p class="notice notice--offline">
      O servidor local não retornou o perfil clínico/demográfico. Feche e reinicie o servidor
      com <code>PYTHONPATH=. .venv/bin/python -m ai_lab.web_app</code> para carregar a API atualizada.
    </p>`;
    return;
  }
  const entries = Object.entries(profile || {}).filter(([, value]) => value != null && value !== "");
  $("participant-profile").innerHTML = entries.length
      ? `<dl>${entries.map(([key, value]) => {
        const formatted = typeof value === "number"
          ? numberText(value, Number.isInteger(value) ? 0 : 2)
          : esc(value);
        return `<div><dt>${esc(profileLabels[key] || key.replaceAll("_", " "))}</dt><dd>${formatted}</dd></div>`;
      }).join("")}</dl>`
      : '<p class="muted">Perfil não disponível para este participante.</p>';
}

function renderHistoricalRuns(participantId) {
  const content = $("historical-demo-content");
  const note = $("historical-participant-note");
  const historicalParticipantId = Number(content.dataset.participantHistorical);
  const isHistoricalParticipant = participantId === historicalParticipantId;
  const runs = sessionRunHistory.filter((run) => run.participant_id === participantId);
  $("session-runs-participant").textContent = String(participantId);
  if (!runs.length) {
    const split = splitLabels[activeParticipantContext.split] || "fora do teste";
    $("session-run-history").innerHTML = `<p class="muted">Nenhuma busca registrada nesta sessão para o participante ${participantId}.${activeParticipantContext.split === "test" ? "" : ` A busca só pode ser executada em participantes do conjunto de teste; este participante está no conjunto de ${split}.`}</p>`;
  } else {
    const rows = runs.map((run) => {
      const date = new Date(run.started_at_utc);
      const dateText = Number.isNaN(date.getTime()) ? "—" : date.toLocaleString("pt-BR");
      const status = run.status === "completed" ? "Concluída" : "Bloqueada por suporte";
      const reason = run.status === "completed"
        ? "—"
        : reasonText({ out_of_support_features: run.out_of_support_features });
      return `<tr>
        <td>${esc(dateText)}</td><td>${status}</td><td>${run.seed}</td>
        <td>${run.population_size} × ${run.generations}</td>
        <td>${numberText(run.baseline_prediction_mg_dl, 2)}</td>
        <td>${numberText(run.recommended_prediction_mg_dl, 2)}</td>
        <td>${numberText(run.predicted_change_mg_dl, 2)}</td>
        <td>${esc(reason)}</td></tr>`;
    }).join("");
    $("session-run-history").innerHTML = `<div class="table-scroll"><table class="session-runs-table">
      <thead><tr><th>Data/hora</th><th>Status</th><th>Semente</th><th>População × gerações</th>
      <th>Referência prevista</th><th>Melhor previsão</th><th>Diferença</th><th>Observação</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }
  content.hidden = !isHistoricalParticipant;
  note.hidden = isHistoricalParticipant;
  if (!isHistoricalParticipant) {
    note.textContent = `O arquivo antigo invalidado pertence ao participante ${historicalParticipantId}; não é exibido como resultado para o participante ${participantId}. As buscas desta sessão, se houver, aparecem acima.`;
  }
}

function recordExperimentalExecution(body, payload, status) {
  sessionRunHistory.unshift({
    participant_id: Number(body.participant_id),
    started_at_utc: body.started_at_utc || new Date().toISOString(),
    status,
    seed: payload.seed,
    population_size: payload.population_size,
    generations: payload.generations,
    baseline_prediction_mg_dl: body.baseline_prediction_mg_dl ?? null,
    recommended_prediction_mg_dl: body.recommended_prediction_mg_dl ?? null,
    predicted_change_mg_dl: body.predicted_change_mg_dl ?? null,
    out_of_support_features: body.out_of_support_features || [],
  });
  renderHistoricalRuns(Number($("participant-select").value));
}

function updateSearchAvailability() {
  $("run-recommendation").disabled =
    isSearchRunning || activeParticipantContext.split !== "test";
}

function updateCoverageHighlight(participantId) {
  document.querySelectorAll(".coverage-tile[data-participant]").forEach((tile) => {
      tile.classList.toggle("coverage-tile--active", Number(tile.dataset.participant) === participantId);
  });
}

let historyRequestId = 0;

async function loadHistory() {
  const participantId = $("participant-select").value;
  if (!participantId) return;
  const requestId = ++historyRequestId;
  $("history-status").textContent = "Carregando apenas os dados de D1–D6…";
  try {
    const { body } = await requestJson(
      `/api/history?participant_id=${encodeURIComponent(participantId)}`,
    );
    if (requestId !== historyRequestId
      || String(body.participant_id) !== $("participant-select").value) return;
    const knownContext = participantContextById.get(Number(body.participant_id)) || {};
    renderSummaryParticipant(
      body.participant_id,
      body.history,
      body.profile ?? null,
      {
        split: body.split ?? knownContext.split ?? "ineligible",
        eligible: body.eligible ?? knownContext.eligible ?? false,
      },
    );
    renderHistory(body.history);
    const oldApi = body.split == null || body.profile == null;
    const restartHint = oldApi
      ? " A API do servidor está desatualizada; reinicie o servidor para exibir também o perfil."
      : "";
    $("history-status").textContent =
      `Participante ${body.participant_id}: histórico carregado com ${body.history.length} dias.${restartHint}`;
  } catch {
    if (requestId !== historyRequestId) return;
    showOfflineNotice();
    $("history-status").textContent = "Não foi possível carregar o histórico. Verifique o servidor local.";
  }
}

function showOfflineNotice() {
  const notice = $("explorer-offline-notice");
  if (notice) notice.hidden = false;
  const summaryNotice = $("summary-offline-notice");
  if (summaryNotice) summaryNotice.hidden = false;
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
  return "Não há trajetórias observadas do treino compatíveis com o perfil e o histórico deste participante. Por segurança, não é exibida uma previsão.";
}

function renderSelectionNotice() {
  const participantId = Number($("participant-select").value);
  activeParticipantContext = participantContextById.get(participantId)
    || { split: "ineligible", eligible: false };
  const row = coverageById.get(participantId);
  const container = $("participant-support");
  $("recommendation-result").innerHTML = "";
  $("fitness-chart-card").hidden = true;
  $("prediction-chart-card").hidden = true;
  $("participant-recommended-plan").hidden = true;
  $("participant-plan-status").hidden = false;
  $("participant-plan-status").textContent = "Carregando os dados do participante selecionado…";
  $("summary-participant-status").textContent = `Participante ${participantId} · carregando histórico D1–D6…`;
  $("summary-observed").innerHTML = "";
  $("summary-forecast").innerHTML = "";
  $("participant-profile").innerHTML = "";
  $("observed-day-cards").innerHTML = "";
  $("history-table").innerHTML = "";
  $("charts-participant-title").textContent = `Participante ${participantId} · carregando dados D1–D6…`;
  document.querySelectorAll(".dynamic-chart").forEach((chart) => { chart.innerHTML = ""; });
  updateCoverageHighlight(participantId);
  currentFitness = null;
  const isTestParticipant = activeParticipantContext.split === "test";
  const progressMessage = isSearchRunning
    ? `Busca em andamento para o participante ${activeRunParticipantId}; a página continua navegável.`
    : null;
  updateSearchAvailability();
  if (!row) {
    const split = splitLabels[activeParticipantContext.split] || "fora do teste";
    const supported = [...coverageById.entries()].find(([id, coverage]) =>
      coverage.status === "supported"
      && participantContextById.get(id)?.split === "test"
    );
    const shortcut = supported
      ? `<button id="select-supported-participant" type="button" class="button button--secondary">Selecionar participante ${supported[0]} (teste com suporte)</button>`
      : "";
    const explanation = activeParticipantContext.split === "ineligible"
      ? "Participante não elegível para recomendação; os dados D1–D6 continuam disponíveis para análise descritiva."
      : `Participante do conjunto de ${split}. A busca é restrita ao teste para não avaliar o modelo em participantes usados no treino ou na validação.`;
    container.innerHTML = `<aside class="notice notice--offline" role="status">
      <h3>Análise descritiva; busca não disponível para este participante</h3>
      <p>${esc(explanation)}</p>${shortcut}</aside>`;
    $("select-supported-participant")?.addEventListener("click", () => {
      const id = String(supported[0]);
      $("participant-select").value = id;
      $("summary-participant-select").value = id;
      renderSelectionNotice();
      loadHistory();
    });
    $("recommendation-status").textContent = progressMessage
      ? progressMessage
      : `Busca desabilitada para ${participantId} (${split}). Selecione um participante do teste.`;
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
  if (progressMessage) $("recommendation-status").textContent = progressMessage;
}

function redrawExplorerCharts() {
  if (activeHistory.length) {
    renderHistoryCharts(activeHistory, Number($("participant-select").value));
  }
}

function renderBlocked(body) {
  const participantId = Number(body.participant_id);
  recommendationsByParticipant.set(participantId, {
    status: "blocked",
    out_of_support_features: body.out_of_support_features || [],
    reason: body.reason,
  });
  const row = coverageById.get(participantId);
  const explanation = reasonText({
    out_of_support_features: body.out_of_support_features?.length
      ? body.out_of_support_features
      : row?.out_of_support_features,
  });
  $("recommendation-result").innerHTML = `<aside class="notice" role="status">
    <h3>Sem recomendação para o participante ${participantId}</h3>
    <p>${esc(explanation)}</p>
    <p>Nenhum plano ou previsão foi apresentado porque não há comparação prospectiva com suporte suficiente.</p>
    </aside>`;
  $("recommendation-status").textContent =
    `Busca concluída sem plano suportado para o participante ${participantId}.`;
  if (activeHistory.length && participantId === Number($("participant-select").value)) {
    renderSummaryParticipant(participantId, activeHistory, activeProfile);
  }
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

function renderSuccess(body, payload) {
  const participantId = Number(body.participant_id);
  recommendationsByParticipant.set(participantId, { ...body, status: "completed" });
  recordExperimentalExecution(body, payload, "completed");
  const reference = body.baseline_plan || [];
  const selected = body.recommended_plan || [];
  $("recommendation-result").innerHTML = `
    <div class="notice notice--supported">
      <h3>Busca concluída para o participante ${participantId}</h3>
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
  $("fitness-chart-card").hidden = !history.length;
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
  if (activeHistory.length && participantId === Number($("participant-select").value)) {
    renderSummaryParticipant(participantId, activeHistory, activeProfile);
  }
}

async function runRecommendation() {
  const button = $("run-recommendation");
  if (isSearchRunning) return;
  if (activeParticipantContext.split !== "test") {
    $("recommendation-status").textContent =
      "A busca genética está restrita a participantes elegíveis do conjunto de teste.";
    return;
  }
  const originalLabel = "Executar busca experimental";
  const payload = {
    participant_id: Number($("participant-select").value),
    seed: Number($("run-seed").value),
    population_size: Number($("population-size").value),
    generations: Number($("generation-count").value),
    crossover_rate: Number($("crossover-rate").value),
    mutation_rate: Number($("mutation-rate").value),
  };
  isSearchRunning = true;
  activeRunParticipantId = payload.participant_id;
  button.disabled = true;
  button.classList.add("is-running");
  button.setAttribute("aria-busy", "true");
  button.textContent = "Executando busca…";
  $("recommendation-status").textContent =
    `Executando a busca para o participante ${payload.participant_id}. A página continua navegável durante o cálculo.`;
  $("recommendation-result").innerHTML = "";
  try {
    const { response, body } = await requestJson("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.status === 409 || body.status === "blocked_no_supported_recommendation") {
      recordExperimentalExecution(body, payload, "blocked");
      renderBlocked(body);
    } else {
      $("recommendation-status").textContent =
        `Busca concluída para o participante ${body.participant_id}.`;
      renderSuccess(body, payload);
    }
  } catch {
    showOfflineNotice();
    $("recommendation-status").textContent =
      "Não foi possível concluir a busca. Verifique o servidor local e os parâmetros.";
  } finally {
    isSearchRunning = false;
    activeRunParticipantId = null;
    button.classList.remove("is-running");
    button.removeAttribute("aria-busy");
    button.textContent = originalLabel;
    updateSearchAvailability();
  }
}

async function initialize() {
  $("load-history").addEventListener("click", loadHistory);
  $("run-recommendation").addEventListener("click", runRecommendation);
  $("summary-participant-select").addEventListener("change", () => {
    $("participant-select").value = $("summary-participant-select").value;
    renderSelectionNotice();
    loadHistory();
  });
  $("participant-select").addEventListener("change", () => {
    $("summary-participant-select").value = $("participant-select").value;
    loadHistory();
    renderSelectionNotice();
  });
  $("explorer").addEventListener("toggle", () => {
    if ($("explorer").open) redrawExplorerCharts();
  });
  document.querySelectorAll(".coverage-tile[data-participant] > summary").forEach((summary) => {
    summary.addEventListener("click", () => {
      const participantId = summary.parentElement.dataset.participant;
      $("participant-select").value = participantId;
      $("summary-participant-select").value = participantId;
      renderSelectionNotice();
      loadHistory();
    });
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
    participantContextById = new Map(
      participantBody.participants.map((participant) => {
        const participantId = Number(participant.participant_id);
        const isCoveredTestParticipant = coverageById.has(participantId);
        return [
          participantId,
          {
            split: participant.split || (isCoveredTestParticipant ? "test" : "ineligible"),
            eligible: participant.eligible ?? isCoveredTestParticipant,
          },
        ];
      }),
    );
    const options = participantBody.participants.map((participant) => {
      const context = participantContextById.get(Number(participant.participant_id));
      const splitLabel = splitLabels[context.split] || "classificação não informada";
      return `<option value="${participant.participant_id}">Participante ${participant.participant_id} · ${esc(splitLabel)}</option>`;
    }).join("");
    select.innerHTML = options;
    $("summary-participant-select").innerHTML = options;
    const demoParticipant = coverageBody.demo_participant_id;
    if (demoParticipant != null && participantBody.participants.some(
      (participant) => Number(participant.participant_id) === Number(demoParticipant),
    )) {
      select.value = String(demoParticipant);
    }
    if (participantBody.participants.length) {
      $("summary-participant-select").value = select.value;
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
