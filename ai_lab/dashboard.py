"""Generate a self-contained local HTML dashboard from recorded project reports."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ai_lab/dashboard.html"


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "não disponível"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _seed_table(runs: list[dict] | None) -> str:
    if not runs:
        return "<p>Não há execuções de seeds persistidas.</p>"
    rows = []
    for run in runs:
        if "best_candidate_prediction_mg_dl" not in run:
            rows.append(
                f"<tr><td>{run.get('seed')}</td><td colspan='4'>Repetição: "
                f"{html.escape(str(run.get('exactly_reproduced')))}"
                " — dados históricos também invalidados por OOD</td></tr>"
            )
            continue
        rows.append(
            "<tr>"
            f"<td>{run['seed']}</td>"
            f"<td>{_fmt(run.get('baseline_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(run.get('best_candidate_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(run.get('predicted_difference_mg_dl'))}</td>"
            f"<td>{run.get('out_of_training_support_candidates', 'n/a')}/"
            "900 fora do suporte</td></tr>"
        )
    return (
        "<table><thead><tr><th>Seed</th><th>Baseline (mg/dL)</th>"
        "<th>Melhor candidato histórico (mg/dL)</th><th>Diferença prevista</th>"
        "<th>Suporte empírico</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def render() -> Path:
    validation = _read_json(ROOT / "ai_lab/final_validation.json") or {}
    ai_lab = _read_json(ROOT / "ai_lab/report.json") or {}
    metrics = _read_json(ROOT / "models/wide_mlp_metrics.json") or {}
    demo = _read_json(ROOT / "ai_lab/demo_report.json") or {}
    historical = _read_json(ROOT / "ai_lab/historical_seed_runs.json") or {}
    pattern_experiment = _read_json(ROOT / "ai_lab/pattern_support_report.json") or {}
    coverage = _read_json(ROOT / "ai_lab/test_coverage_report.json") or {}
    exhaustive = validation.get("exhaustive_training_template_comparison", {})
    status = validation.get("status", "not_run")
    blocked = status == "blocked_recommendation_ood" or demo.get("status", "").startswith("blocked")
    class_name = "blocked" if blocked else ("ok" if status == "passed" else "unknown")
    model_test = metrics.get("mlp", {}).get("test", {})
    baseline_test = metrics.get("baseline_train_mean", {}).get("test", {})
    warnings = validation.get("compatibility", {}).get("data_checker_warning_count", "n/a")
    tests = ai_lab.get("tests", {})
    support = demo.get("out_of_support_features", [])
    if not support:
        support = demo.get("support", {}).get(
            "fixed_context_out_of_support_features",
            demo.get("reason", "Relatório de demonstração sem detalhes de suporte."),
        )
    if isinstance(support, list):
        support_text = ", ".join(support) if support else "nenhuma listada"
    else:
        support_text = str(support)
    validation_rows = "".join(
        "<li>"
        f"{html.escape(result.get('name', 'check'))}: "
        f"{'passou' if result.get('passed') else 'falhou'} "
        f"(código {result.get('return_code')})"
        "</li>"
        for result in validation.get("checks", [])
    ) or "<li>Validação final ainda não executada.</li>"
    report_status = html.escape(str(ai_lab.get("status", "não executado")))
    current_baseline = demo.get("baseline_prediction_mg_dl")
    current_candidate = demo.get("recommended_prediction_mg_dl")
    current_delta = demo.get("predicted_change_mg_dl")
    coverage_rows = []
    for participant in coverage.get("participants", []):
        if participant["status"] == "supported":
            reason = (
                f"{participant['support_valid_training_templates']} trajetórias suportadas"
            )
        else:
            reason = ", ".join(participant.get("out_of_support_features", []))
            if not reason:
                reason = participant.get("reason", "sem suporte")
        coverage_rows.append(
            "<tr>"
            f"<td>{participant['participant_id']}</td>"
            f"<td>{html.escape(participant['status'])}</td>"
            f"<td>{_fmt(participant.get('baseline_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(participant.get('best_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(participant.get('predicted_difference_mg_dl'))}</td>"
            f"<td>{html.escape(reason)}</td></tr>"
        )
    coverage_table = (
        "<table><thead><tr><th>Participante</th><th>Status</th>"
        "<th>Referência prevista</th><th>Melhor prevista</th>"
        "<th>Diferença</th><th>Motivo/contagem</th></tr></thead><tbody>"
        + "".join(coverage_rows)
        + "</tbody></table>"
        if coverage_rows else "<p>Relatório de cobertura ainda não disponível.</p>"
    )
    page = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CGMacros AI Lab — Painel local</title>
<style>
:root{{color-scheme:light;--ink:#17252a;--muted:#52656b;--blue:#126782;--bg:#f4f7f8;--line:#d6e0e3}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}}
header{{background:#103d4a;color:#fff;padding:1.6rem max(1rem,calc((100vw - 1100px)/2))}}
main{{max-width:1100px;margin:1.5rem auto;padding:0 1rem}}h1{{margin:.1rem 0}}h2{{margin-top:0;font-size:1.2rem}}
.status{{display:inline-block;padding:.25rem .7rem;border-radius:1rem;font-weight:700}}
.blocked{{background:#ffe5cb;color:#752d00}}.ok{{background:#d7f1df;color:#15572c}}.unknown{{background:#e5e9ec;color:#33464c}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}}
section{{background:#fff;border:1px solid var(--line);border-radius:.7rem;padding:1.15rem;margin-bottom:1rem}}
.metric{{font-size:1.35rem;font-weight:700;color:var(--blue)}}.muted{{color:var(--muted)}}table{{width:100%;border-collapse:collapse;font-size:.92rem}}
th,td{{padding:.5rem;text-align:left;border-bottom:1px solid var(--line)}}th{{background:#edf4f6}}
code{{background:#edf1f2;padding:.1rem .25rem;border-radius:.2rem}}ul{{padding-left:1.2rem}}
button,input,select{{font:inherit;padding:.45rem;margin:.25rem;border:1px solid var(--line);border-radius:.3rem}}
button{{background:var(--blue);color:#fff;cursor:pointer}}button:disabled{{opacity:.55;cursor:wait}}
canvas{{width:100%;max-width:100%;border:1px solid var(--line);background:#fff}}
.controls{{display:flex;flex-wrap:wrap;gap:.5rem}}.controls label{{display:grid;gap:.1rem}}
</style>
</head>
<body>
<header><h1>CGMacros AI Lab</h1><p>Painel local de validação experimental</p>
<span class="status {class_name}">Estado atual: {html.escape(status)}</span></header>
<main>
<section><h2>1. Estado de execução</h2>
<p>AI Lab: <strong>{report_status}</strong>; {tests.get('passed', 0)} aprovados, {tests.get('failed', 0)} reprovados, {tests.get('total', 0)} no total.</p>
<p>Validação integrada: <strong>{'execuções e compatibilidade aprovadas' if validation.get('execution_checks_passed') else 'não aprovada ou não executada'}</strong>.
Filtro computacional de suporte do candidato: <strong>{'passou' if demo.get('candidate_classification', {}).get('empirical_training_support') == 'valid' else 'não passou/não executado'}</strong>.
Isso não representa aprovação clínica ou evidência de eficácia.</p>
<ul>{validation_rows}</ul></section>

<section><h2>2. MLP wide</h2>
<div class="grid"><div><p>Features: <span class="metric">{validation.get('compatibility', {}).get('expected_feature_count', metrics.get('features', 'n/a'))}</span></p>
<p>Teste: MAE {_fmt(model_test.get('mae'))} mg/dL; RMSE {_fmt(model_test.get('rmse'))} mg/dL; R² {_fmt(model_test.get('r2'), 3)}.</p></div>
<div><p>Baseline média treino: MAE {_fmt(baseline_test.get('mae'))} mg/dL.</p>
<p>Teste foi usado para tuning: <strong>{metrics.get('test_used_for_tuning', 'desconhecido')}</strong>.</p></div></div>
<p>Pré-processamento: calibração, imputação e interpolação prospectivas usando somente D1–D6.
O clipping padronizado em ±5 não substitui o filtro de suporte.</p>
<h3>MLP: observado versus previsto</h3>
<p>Gráfico gerado com o split de teste salvo; esse conjunto não é usado na otimização genética.</p>
<img src="/ai_lab/mlp_test_predictions.png" alt="Glicose observada versus prevista no teste"
style="max-width:100%;height:auto" onerror="this.hidden=true"></section>

<section><h2>3. Dados e integridade</h2>
<p>Participantes wide: {html.escape(str(validation.get('compatibility', {}).get('split_participant_counts', {})))}.
Splits por participante disjuntos: <strong>{validation.get('compatibility', {}).get('participant_splits_disjoint', 'não verificado')}</strong>.</p>
<p>A matriz X reproduzida pelo pré-processador/clipping: <strong>{validation.get('compatibility', {}).get('stored_train_reproduced_by_preprocessor_and_clip', 'não verificado')}</strong>.
Paridade da montagem wide com histórico e plano observado: <strong>{validation.get('compatibility', {}).get('wide_feature_construction_matches_preprocessing', 'não verificado')}</strong>.</p>
<p>Avisos do verificador de dados: <strong>{warnings}</strong>. Veja os logs do relatório de validação para detalhes.</p></section>

<section><h2>4. Cobertura dos participantes de teste</h2>
<p>{coverage.get('supported_participants', 0)} de {coverage.get('participants_in_test_split', 0)}
participantes suportados; bloqueios são mantidos sem relaxar o filtro OOD. A seleção usa somente D1–D6.</p>
{coverage_table}
<p>Enumeração exaustiva: {exhaustive.get('candidate_templates_with_valid_prediction', 'n/a')}
trajetórias válidas; mínimo previsto {_fmt(exhaustive.get('minimum_predicted_d9_glucose_mg_dl'))} mg/dL
(participante de treino {exhaustive.get('minimum_template_training_participant_id', 'n/a')}).
O AG encontrou esse mínimo em {exhaustive.get('seeds_finding_exact_minimum', 'n/a')} de 5 seeds.</p>
</section>

<section><h2>5. Demonstração prospectiva atual</h2>
<p>Status: <strong>{html.escape(str(demo.get('status', 'não executada')))}</strong>. Participante: {html.escape(str(demo.get('participant_id', 'n/a')))};
histórico usado: {html.escape(str(demo.get('history_days_used', 'n/a')))}.</p>
<p>Baseline previsto: {_fmt(current_baseline)} mg/dL; melhor candidato: {_fmt(current_candidate)} mg/dL; diferença prevista: {_fmt(current_delta)} mg/dL.</p>
<p>{html.escape(str(demo.get('baseline_definition', 'Comparação ainda não disponível.')))}</p>
<p>Trajetórias de treino: baseline {html.escape(str(demo.get('baseline_source_training_participant_id', 'n/a')))};
selecionada {html.escape(str(demo.get('recommended_source_training_participant_id', 'n/a')))}.</p>
<p>Resultados observados D7–D9 do participante usados na seleção:
<strong>{'sim' if demo.get('test_future_outcomes_used_for_selection') else 'não'}</strong>.</p>
<p>Features genéticas fora do suporte de treino: <code>{html.escape(support_text)}</code>.</p>
<p class="muted">{html.escape(str(demo.get('interpretation', 'A ausência de recomendação válida é reportada, não contornada.')))}</p>
<h3>Histórico D1–D6</h3>
<label for="participant-select">Participante do split de teste:</label>
<select id="participant-select"><option>Carregando participantes…</option></select>
<button id="load-history" type="button">Carregar histórico D1–D6</button>
<p id="history-status" class="muted">O histórico será carregado pelo servidor local.</p>
<div class="grid">
<div><h4>Glicose diária (mg/dL)</h4><canvas id="glucose-chart" width="640" height="250"></canvas></div>
<div><h4>Calorias e carboidratos</h4><canvas id="behavior-chart" width="640" height="250"></canvas></div>
</div>
<div id="history-table"></div>
<h3>Configuração da busca genética</h3>
<div class="controls">
<label>População <input id="population-size" type="number" min="2" max="100" value="30"></label>
<label>Gerações <input id="generation-count" type="number" min="1" max="100" value="30"></label>
<label>Taxa de crossover <input id="crossover-rate" type="number" min="0" max="1" step="0.05" value="0.8"></label>
<label>Taxa de mutação <input id="mutation-rate" type="number" min="0" max="1" step="0.05" value="0.1"></label>
<label>Seed <input id="run-seed" type="number" value="42"></label>
</div>
<button id="run-recommendation" type="button">Executar validação e recomendação</button>
<p id="recommendation-status" role="status" aria-live="polite"></p>
<div id="recommendation-result"></div>
<canvas id="fitness-chart" width="900" height="300" hidden></canvas></section>

<section><h2>6. Algoritmo genético e execuções históricas</h2>
<p>O GA escolhe entre trajetórias D7–D9 completas observadas no conjunto de treino. Mantém o horário e as métricas de wearable do participante fixos; totais nutricionais são recalculados. Usa baseline inicial, torneio, crossover, mutação, elitismo e seed.</p>
<p><strong>As linhas abaixo são históricas e invalidadas:</strong> 900/900 candidatos por execução extrapolaram ao menos um intervalo feature-wise do treino.</p>
{_seed_table(historical.get('runs'))}
<h3>Biblioteca de trajetórias dos participantes de treino</h3>
<p>Status: <strong>{html.escape(str(pattern_experiment.get('status', 'não executada')))}</strong>.
Planos dentro do suporte: {pattern_experiment.get('support_valid_training_templates', 'n/a')}/
{pattern_experiment.get('training_template_count', 'n/a')}.</p>
<p>Baseline de treino: {html.escape(str(pattern_experiment.get('baseline_source_training_participant_id', 'n/a')))};
trajetória selecionada: {html.escape(str(pattern_experiment.get('recommended_source_training_participant_id', 'n/a')))}.</p>
<p>{html.escape(str(pattern_experiment.get('interpretation', pattern_experiment.get('reason', 'Experimento ainda não executado.'))))}</p>
<p class="muted">Os resultados numéricos históricos não são recomendações vigentes nem evidência clínica.</p></section>

<section><h2>7. Limitações e interpretação</h2>
<ul><li>A faixa min/max observada no treino é um filtro computacional conservador, não um limite clínico ou nutricional.</li>
<li>Clipping em ±5 não transforma uma entrada extrapolada em observação representativa do treino.</li>
<li>O modelo foi treinado com poucos participantes; o teste tem nove indivíduos.</li>
<li>A demonstração individual não mede eficácia de intervenção. Diferenças previstas não demonstram efeito causal ou clínico.</li>
<li>Se a entrada histórica estiver incompleta ou não houver plano de treino com suporte, a execução fica bloqueada em vez de emitir plano.</li>
<li>O baseline é a trajetória de treino mais próxima no histórico e perfil disponíveis; não é a repetição do plano pessoal observado.</li></ul>
<p>Execução: <code>{html.escape(str(validation.get('run_id', 'não executada')))}</code>;
gerada em {html.escape(str(validation.get('generated_at_utc', 'n/a')))}.
SHA-256 MLP: <code>{html.escape(str(validation.get('artifact_versions', {}).get('model_sha256', 'n/a')))}</code>.</p>
<p class="muted">Painel local; nenhum serviço web externo ou biblioteca web é carregado.</p></section>
</main></body></html>"""
    page = page.replace(
        "</body>",
        '<script src="/ai_lab/static/dashboard.js"></script></body>',
    )
    OUTPUT.write_text(page)
    return OUTPUT


if __name__ == "__main__":
    print(f"Dashboard written to {render().relative_to(ROOT)}")
