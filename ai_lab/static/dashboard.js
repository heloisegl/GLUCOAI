const $ = (id) => document.getElementById(id);
const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok && response.status !== 409) {
    throw new Error(body.error || `Falha HTTP ${response.status}`);
  }
  return { response, body };
}

function drawChart(canvasId, series, yLabel) {
  const canvas = $(canvasId);
  if (!canvas || !series.length) return;
  const context = canvas.getContext("2d");
  const width = canvas.clientWidth || canvas.width;
  const height = canvas.height;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  context.scale(ratio, ratio);
  context.clearRect(0, 0, width, height);
  const pad = { left: 48, right: 16, top: 20, bottom: 38 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  context.font = "12px system-ui";
  context.strokeStyle = "#d6e0e3";
  context.fillStyle = "#52656b";
  context.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick += 1) {
    const y = pad.top + (plotHeight * tick) / 4;
    context.beginPath();
    context.moveTo(pad.left, y);
    context.lineTo(width - pad.right, y);
    context.stroke();
    const tickText = series.length === 1
      ? Math.max(...series[0].values)
        - (Math.max(...series[0].values) - Math.min(...series[0].values)) * tick / 4
      : `${100 - tick * 25}%`;
    context.fillText(
      typeof tickText === "number" ? tickText.toFixed(0) : tickText,
      4,
      y + 4,
    );
  }
  context.save();
  context.translate(14, height / 2);
  context.rotate(-Math.PI / 2);
  context.fillText(yLabel, 0, 0);
  context.restore();
  const maxLength = Math.max(...series.map((item) => item.values.length));
  const colors = ["#126782", "#d56b32", "#39845a"];
  series.forEach((item, index) => {
    const max = Math.max(...item.values, 1);
    const min = series.length === 1 ? Math.min(...item.values) : 0;
    const range = Math.max(max - min, 1e-9);
    context.strokeStyle = colors[index % colors.length];
    context.fillStyle = colors[index % colors.length];
    context.lineWidth = 2;
    context.beginPath();
    item.values.forEach((value, point) => {
      const x = pad.left + (maxLength < 2 ? 0 : (plotWidth * point) / (maxLength - 1));
      const y = pad.top + plotHeight * (1 - (value - min) / range);
      if (point === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
    item.values.forEach((value, point) => {
      const x = pad.left + (maxLength < 2 ? 0 : (plotWidth * point) / (maxLength - 1));
      const y = pad.top + plotHeight * (1 - (value - min) / range);
      context.beginPath();
      context.arc(x, y, 3, 0, Math.PI * 2);
      context.fill();
    });
    context.fillText(item.label, pad.left + index * 160, height - 8);
  });
  for (let point = 0; point < maxLength; point += 1) {
    const x = pad.left + (maxLength < 2 ? 0 : (plotWidth * point) / (maxLength - 1));
    context.fillStyle = "#52656b";
    context.fillText(`D${point + 1}`, x - 8, height - 22);
  }
}

function renderHistory(rows) {
  const gl = rows.map((row) => row.gl_mean);
  drawChart("glucose-chart", [{ label: "Glicose média", values: gl }], "mg/dL");
  drawChart("behavior-chart", [
    { label: "Calorias (kcal)", values: rows.map((row) => row.cal_total) },
    { label: "Carboidratos (g)", values: rows.map((row) => row.carbs_total) },
  ], "valores normalizados por série");
  $("history-table").innerHTML = `<table><thead><tr>
    <th>Dia</th><th>Glicose média (mg/dL)</th><th>Calorias</th>
    <th>Carboidratos (g)</th><th>Fibra (g)</th><th>Refeições</th><th>Lanches</th>
    </tr></thead><tbody>${rows.map((row) => `<tr>
    <td>D${row.day}</td><td>${Number(row.gl_mean).toFixed(1)}</td>
    <td>${Number(row.cal_total).toFixed(1)}</td><td>${Number(row.carbs_total).toFixed(1)}</td>
    <td>${Number(row.fiber_total).toFixed(1)}</td><td>${row.n_meals}</td><td>${row.n_snacks}</td>
    </tr>`).join("")}</tbody></table>`;
}

async function loadHistory() {
  const participantId = $("participant-select").value;
  $("history-status").textContent = "Carregando apenas os dados de D1–D6…";
  try {
    const { body } = await requestJson(`/api/history?participant_id=${encodeURIComponent(participantId)}`);
    renderHistory(body.history);
    $("history-status").textContent =
      `Participante ${body.participant_id}: entrada limitada a D1–D6 (${body.history.length} dias).`;
  } catch (error) {
    $("history-status").textContent = `Não foi possível carregar o histórico: ${error.message}`;
  }
}

function renderBlocked(body) {
  const rejected = body.rejected_candidates || {};
  const diagnostics = body.support_diagnostics || {};
  const features = diagnostics.per_feature?.features || [];
  const top = features.filter((item) => item.violations > 0).slice(0, 12);
  $("recommendation-result").innerHTML = `
    <div class="status blocked">Recomendação bloqueada</div>
    <p>${esc(body.message || body.error || "Sem candidatos dentro do suporte.")}</p>
    <p>Baseline válido: <strong>${body.baseline_valid ? "sim" : "não"}</strong>.
    Candidatos com avaliação válida: ${body.valid_candidates_seen ?? 0}.</p>
    <p>Rejeições por motivo: <code>${esc(JSON.stringify(rejected))}</code>.</p>
    <h4>Features com mais violações (valores reconstruídos em unidades do dataset)</h4>
    ${top.length ? `<table><thead><tr><th>Feature</th><th>Categoria</th><th>Fora do intervalo</th>
      <th>Faixa treino</th><th>Distância máxima</th><th>Genes relacionados</th></tr></thead><tbody>
      ${top.map((item) => `<tr><td>${esc(item.feature)}</td><td>${esc(item.category)}</td>
      <td>${item.violations}/${item.evaluations} (${Number(item.violation_percent).toFixed(1)}%)</td>
      <td>${Number(item.training_min_raw_approx).toFixed(2)}–${Number(item.training_max_raw_approx).toFixed(2)}</td>
      <td>${Number(item.max_distance_outside_raw_approx).toFixed(2)}</td>
      <td>${esc((item.affected_genes || []).join(", "))}</td></tr>`).join("")}</tbody></table>`
      : "<p>Diagnóstico de features não disponível.</p>"}
    <p class="muted">Não há plano nem previsão a apresentar nesta execução.</p>`;
  $("fitness-chart").hidden = true;
}

function renderSuccess(body) {
  const plan = body.recommended_plan || [];
  const history = body.fitness_history || [];
  $("recommendation-result").innerHTML = `
    <div class="status ok">Busca concluída; interpretação somente experimental</div>
    <p>Baseline: ${Number(body.baseline_prediction_mg_dl).toFixed(2)} mg/dL;
    candidato selecionado: ${Number(body.recommended_prediction_mg_dl).toFixed(2)} mg/dL;
    diferença prevista: ${Number(body.predicted_change_mg_dl).toFixed(2)} mg/dL.</p>
    <p>${esc(body.baseline_definition || "Baseline construído apenas com dados de treino.")}</p>
    <p>Trajetória-base do treino: ${esc(body.baseline_source_training_participant_id)};
    trajetória selecionada do treino: ${esc(body.recommended_source_training_participant_id)}.</p>
    <table><thead><tr><th>Dia</th><th>Calorias</th><th>Carboidratos</th><th>Proteína</th>
    <th>Gordura</th><th>Fibra</th><th>Refeições</th><th>Lanches</th></tr></thead><tbody>
    ${plan.map((row) => `<tr><td>D${row.day}</td><td>${Number(row.cal_total).toFixed(1)}</td>
    <td>${Number(row.carbs_total).toFixed(1)}</td><td>${Number(row.protein_total).toFixed(1)}</td>
    <td>${Number(row.fat_total).toFixed(1)}</td><td>${Number(row.fiber_total).toFixed(1)}</td>
    <td>${row.n_meals}</td><td>${row.n_snacks}</td></tr>`).join("")}</tbody></table>
    <p>Seed ${body.seed}; execução ${esc(body.run_id)}.</p>
    <p class="muted">Estimativas da MLP; a trajetória mais próxima é um comparador computacional,
    não o baseline pessoal do participante. Não estabelecem efeito clínico ou causal.</p>`;
  const canvas = $("fitness-chart");
  canvas.hidden = false;
  drawChart("fitness-chart", [
    { label: "Melhor fitness", values: history.map((row) => row.best_fitness) },
    { label: "Fitness médio", values: history.map((row) => row.mean_fitness) },
  ], "glicose prevista (mg/dL)");
}

async function runRecommendation() {
  const button = $("run-recommendation");
  button.disabled = true;
  $("recommendation-status").textContent = "Executando validação e busca; aguarde…";
  $("recommendation-result").textContent = "";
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
      $("recommendation-status").textContent = "Execução concluída sem recomendação válida.";
      renderBlocked(body);
    } else {
      $("recommendation-status").textContent = "Execução concluída.";
      renderSuccess(body);
    }
  } catch (error) {
    $("recommendation-status").textContent = `Falha na execução: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

async function initialize() {
  $("load-history").addEventListener("click", loadHistory);
  $("run-recommendation").addEventListener("click", runRecommendation);
  try {
    const { body } = await requestJson("/api/participants");
    $("participant-select").innerHTML = body.participants.map((participant) =>
      `<option value="${participant.participant_id}">Participante ${participant.participant_id}</option>`
    ).join("");
    if (body.participants.length) await loadHistory();
    else $("history-status").textContent = "Nenhum participante de teste elegível disponível.";
  } catch (error) {
    $("history-status").textContent =
      `Inicie o servidor local do AI Lab para usar os controles (${error.message}).`;
  }
}

document.addEventListener("DOMContentLoaded", initialize);
