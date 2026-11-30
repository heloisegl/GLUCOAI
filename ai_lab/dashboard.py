"""Generate the local CGMacros dashboard from the current JSON reports."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ai_lab/dashboard.html"

CHECK_LABELS = {
    "training_donor_pattern_experiment": "Experimento com trajetórias do treino",
    "canonical_CGMacros_data_provenance": "Proveniência da base CGMacros",
    "held_out_test_participant_coverage": "Cobertura dos participantes de teste",
    "exhaustive_training_template_comparison": "Comparação com enumeração completa",
    "ai_lab_tests": "Testes automatizados do AI Lab",
    "model_sanity_tests": "Teste de sanidade da MLP",
    "processed_data_checker": "Verificação dos dados processados",
}

FEATURE_LABELS = {
    "hist_hr_mean": "média da frequência cardíaca no histórico",
    "d7_breakfast_hour": "horário do café da manhã no D7",
    "age": "idade",
    "bmi": "IMC",
    "hdl": "HDL",
    "triglycerides": "triglicerídeos",
    "vldl": "VLDL",
    "weight_lb": "peso",
    "chol_hdl_ratio": "relação colesterol/HDL",
    "hist_breakfast_calories": "calorias do café da manhã no histórico",
    "hist_breakfast_carbs": "carboidratos do café da manhã no histórico",
    "hist_breakfast_fat": "gordura do café da manhã no histórico",
    "hist_gl_std": "variação da glicose no histórico",
    "dinner_hour": "horário do jantar no histórico",
    "d3_gl_mean": "glicose média no D3",
    "homa_ir": "índice HOMA-IR",
    "insulin": "insulina",
    "cholesterol": "colesterol",
    "d6_gl_mean": "glicose média no D6",
    "ldl": "LDL",
    "non_hdl": "colesterol não-HDL",
}


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: object, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Sim" if value else "Não"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}".replace(".", ",")
    return _esc(value)


def _signed(value: float, digits: int = 1) -> str:
    sign = "+" if value > 0 else "−" if value < 0 else ""
    return f"{sign}{abs(value):.{digits}f}".replace(".", ",")


def _line_chart_svg(history: list[dict], minimum: float | None = None) -> str:
    if not history:
        return '<p class="muted">Histórico de gerações indisponível neste relatório.</p>'

    width, height = 900, 360
    left, right, top, bottom = 82, 28, 38, 72
    plot_width, plot_height = width - left - right, height - top - bottom
    values = [
        float(row[key])
        for row in history
        for key in ("best_fitness", "mean_fitness")
        if row.get(key) is not None
    ]
    if minimum is not None:
        values.append(float(minimum))
    if not values:
        return '<p class="muted">Histórico de gerações indisponível neste relatório.</p>'
    low, high = min(values), max(values)
    padding = max((high - low) * 0.12, 0.5)
    low -= padding
    high += padding
    generations = [int(row["generation"]) for row in history]

    def x_at(index: int) -> float:
        return left + (plot_width * index / max(len(history) - 1, 1))

    def y_at(value: float) -> float:
        return top + plot_height * (high - value) / max(high - low, 1e-9)

    grid = []
    for tick in range(5):
        value = high - (high - low) * tick / 4
        y = top + plot_height * tick / 4
        grid.append(
            f'<line class="grid-line" x1="{left}" y1="{y:.1f}" '
            f'x2="{width-right}" y2="{y:.1f}"/>'
            f'<text class="axis-tick" x="{left-10}" y="{y+4:.1f}" '
            f'text-anchor="end">{_fmt(value, 1)}</text>'
        )

    series = [
        ("best_fitness", "Melhor previsão", "chart-line--best"),
        ("mean_fitness", "Média da população", "chart-line--mean"),
    ]
    paths = []
    points = []
    legend = []
    for key, label, css_class in series:
        coords = [
            (x_at(index), y_at(float(row[key])))
            for index, row in enumerate(history)
            if row.get(key) is not None
        ]
        path_data = " ".join(
            ("M" if index == 0 else "L") + f" {x:.1f} {y:.1f}"
            for index, (x, y) in enumerate(coords)
        )
        paths.append(f'<path class="chart-line {css_class}" d="{path_data}"/>')
        points.extend(
            f'<circle class="chart-point {css_class}" cx="{x:.1f}" cy="{y:.1f}" r="3.5"/>'
            for x, y in coords
        )
        legend.append(
            f'<span class="legend-item"><i class="legend-swatch {css_class}"></i>'
            f'{_esc(label)}</span>'
        )

    minimum_line = ""
    if minimum is not None:
        minimum_y = y_at(float(minimum))
        minimum_line = (
            f'<line class="chart-minimum" x1="{left}" y1="{minimum_y:.1f}" '
            f'x2="{width-right}" y2="{minimum_y:.1f}"/>'
            f'<text class="chart-minimum-label" x="{width-right-4}" '
            f'y="{minimum_y-7:.1f}" text-anchor="end">'
            f'Mínimo enumerado {_fmt(minimum)} mg/dL</text>'
        )
        legend.append(
            '<span class="legend-item"><i class="legend-swatch legend-swatch--minimum"></i>'
            'Mínimo da enumeração</span>'
        )

    x_ticks = sorted(set((0, len(history) // 2, len(history) - 1)))
    x_labels = "".join(
        f'<text class="axis-tick" x="{x_at(index):.1f}" y="{height-bottom+24}" '
        f'text-anchor="middle">{generations[index]}</text>'
        for index in x_ticks
    )
    return f"""<figure class="chart-figure">
<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img"
aria-label="Convergência do algoritmo genético por geração">
<title>Convergência do algoritmo genético</title>
{''.join(grid)}
<line class="axis-line" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>
<line class="axis-line" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>
{minimum_line}{''.join(paths)}{''.join(points)}{x_labels}
<text class="axis-title" transform="translate(25 {top + plot_height/2:.1f}) rotate(-90)"
text-anchor="middle">Glicose prevista no D9 (mg/dL)</text>
<text class="axis-title" x="{left + plot_width/2:.1f}" y="{height-12}"
text-anchor="middle">Geração</text>
</svg><figcaption class="chart-legend">{''.join(legend)}</figcaption></figure>"""


def _bar_chart_svg(values: list[tuple[str, float]]) -> str:
    if not values:
        return '<p class="muted">Previsões indisponíveis neste relatório.</p>'

    width, height = 740, 330
    left, right, top, bottom = 76, 26, 28, 72
    plot_width, plot_height = width - left - right, height - top - bottom
    max_value = max(value for _, value in values)
    y_max = max(130.0, max_value * 1.08)
    bars = []
    labels = []
    band = plot_width / len(values)
    bar_width = min(112.0, band * 0.56)
    colors = ("#697784", "#176b9a", "#16845b")
    for index, (label, value) in enumerate(values):
        x = left + band * (index + 0.5)
        bar_height = value / y_max * plot_height
        y = top + plot_height - bar_height
        bars.append(
            f'<rect class="bar" x="{x-bar_width/2:.1f}" y="{y:.1f}" '
            f'width="{bar_width:.1f}" height="{bar_height:.1f}" '
            f'fill="{colors[index % len(colors)]}"/>'
            f'<text class="bar-value" x="{x:.1f}" y="{y-9:.1f}" '
            f'text-anchor="middle">{_fmt(value)}</text>'
        )
        labels.append(
            f'<text class="axis-tick" x="{x:.1f}" y="{height-bottom+22}" '
            f'text-anchor="middle">{_esc(label)}</text>'
        )
    grid = []
    for tick in range(5):
        value = y_max * (1 - tick / 4)
        y = top + plot_height * tick / 4
        grid.append(
            f'<line class="grid-line" x1="{left}" y1="{y:.1f}" '
            f'x2="{width-right}" y2="{y:.1f}"/>'
            f'<text class="axis-tick" x="{left-10}" y="{y+4:.1f}" '
            f'text-anchor="end">{_fmt(value, 0)}</text>'
        )
    return f"""<figure class="chart-figure">
<svg class="chart-svg chart-svg--bars" viewBox="0 0 {width} {height}" role="img"
aria-label="Previsão da referência, do melhor plano e do mínimo enumerado">
<title>Previsões de glicose para D9</title>
{''.join(grid)}
<line class="axis-line" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>
<line class="axis-line" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>
{''.join(bars)}{''.join(labels)}
<text class="axis-title" transform="translate(25 {top + plot_height/2:.1f}) rotate(-90)"
text-anchor="middle">Glicose prevista (mg/dL)</text>
</svg><figcaption class="muted">Eixo a partir de 0. Valores menores representam previsões menores do modelo, não efeito clínico.</figcaption></figure>"""


def _plan_cell(reference: dict, selected: dict, field: str, digits: int) -> str:
    ref_value = float(reference[field])
    selected_value = float(selected[field])
    difference = selected_value - ref_value
    return (
        '<div class="plan-values">'
        f'<span>Ref. <strong>{_fmt(ref_value, digits)}</strong></span>'
        f'<span>Plano <strong>{_fmt(selected_value, digits)}</strong></span>'
        f'<span class="difference">Δ {_signed(difference, digits)}</span>'
        "</div>"
    )


def _plan_table(reference: list[dict], selected: list[dict]) -> str:
    by_day = {int(row["day"]): row for row in selected}
    reference_by_day = {int(row["day"]): row for row in reference}
    metrics = [
        ("Calorias (kcal)", "cal_total", 0),
        ("Carboidratos (g)", "carbs_total", 1),
        ("Proteína (g)", "protein_total", 1),
        ("Gordura (g)", "fat_total", 1),
        ("Fibra (g)", "fiber_total", 1),
        ("Refeições", "n_meals", 0),
        ("Lanches", "n_snacks", 0),
    ]
    rows = []
    for day in (7, 8, 9):
        ref_row = reference_by_day.get(day)
        selected_row = by_day.get(day)
        if not ref_row or not selected_row:
            continue
        cells = "".join(
            f"<td data-label='{_esc(label)}'>"
            f"{_plan_cell(ref_row, selected_row, field, digits)}</td>"
            for label, field, digits in metrics
        )
        rows.append(f"<tr><th scope='row'>D{day}</th>{cells}</tr>")
    return (
        "<div class='table-scroll'><table class='plan-table'><thead><tr>"
        "<th>Dia</th>"
        + "".join(f"<th>{_esc(label)}</th>" for label, _, _ in metrics)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _plan_cards(reference: list[dict], selected: list[dict]) -> str:
    reference_by_day = {int(row["day"]): row for row in reference}
    metrics = [
        ("Calorias (kcal)", "cal_total", 0),
        ("Carboidratos (g)", "carbs_total", 1),
        ("Proteína (g)", "protein_total", 1),
        ("Gordura (g)", "fat_total", 1),
        ("Fibra (g)", "fiber_total", 1),
        ("Refeições", "n_meals", 0),
        ("Lanches", "n_snacks", 0),
    ]
    cards = []
    for selected_row in selected:
        day = int(selected_row["day"])
        reference_row = reference_by_day.get(day)
        if reference_row is None:
            continue
        metric_rows = []
        for label, field, digits in metrics:
            reference_value = float(reference_row[field])
            selected_value = float(selected_row[field])
            difference = selected_value - reference_value
            scale = max(reference_value, selected_value, 1.0)
            reference_width = reference_value / scale * 100
            selected_width = selected_value / scale * 100
            delta_class = (
                "metric-delta--lower" if difference < 0
                else "metric-delta--higher" if difference > 0
                else "metric-delta--equal"
            )
            metric_rows.append(
                f"""<div class="plan-metric">
<div class="plan-metric-heading"><span>{_esc(label)}</span>
<span class="metric-delta {delta_class}">Δ {_signed(difference, digits)}</span></div>
<div class="comparison-bar comparison-bar--reference" role="img"
aria-label="Referência: {_fmt(reference_value, digits)}">
<span class="comparison-bar-label">Ref.</span>
<span class="comparison-bar-track"><i style="width:{reference_width:.2f}%"></i></span>
<strong>{_fmt(reference_value, digits)}</strong></div>
<div class="comparison-bar comparison-bar--selected" role="img"
aria-label="Plano: {_fmt(selected_value, digits)}">
<span class="comparison-bar-label">Plano</span>
<span class="comparison-bar-track"><i style="width:{selected_width:.2f}%"></i></span>
<strong>{_fmt(selected_value, digits)}</strong></div>
</div>"""
            )
        cards.append(
            f'<article class="plan-day-card"><h3>D{day}</h3>'
            + "".join(metric_rows)
            + "</article>"
        )
    return '<div class="plan-day-grid">' + "".join(cards) + "</div>"


def _simple_reason(participant: dict) -> str:
    if participant.get("status") == "supported":
        count = participant.get("support_valid_training_templates", 0)
        return f"Há {count} trajetórias observadas do treino compatíveis."
    features = participant.get("out_of_support_features", [])
    if "dinner_hour" in features:
        return "Falta o horário do jantar no histórico necessário para montar a comparação."
    translated = [FEATURE_LABELS.get(name, name.replace("_", " ")) for name in features]
    if translated:
        return (
            "O perfil ou histórico tem valores fora da faixa observada no treino: "
            + ", ".join(translated) + "."
        )
    return "Não foi possível montar uma comparação prospectiva com os dados disponíveis."


def _short_reason(participant: dict) -> str:
    if participant.get("status") == "supported":
        return "Trajetórias de treino compatíveis"
    features = participant.get("out_of_support_features", [])
    if "dinner_hour" in features:
        return "Histórico incompleto"
    if features:
        first = FEATURE_LABELS.get(features[0], features[0].replace("_", " "))
        suffix = f" +{len(features) - 1}" if len(features) > 1 else ""
        return f"Fora da faixa: {first}{suffix}"
    return "Sem trajetória compatível"


def _coverage_grid(coverage: dict) -> str:
    tiles = []
    for participant in coverage.get("participants", []):
        supported = participant.get("status") == "supported"
        status_text = "Suportado" if supported else "Bloqueado"
        tile_class = "coverage-tile--supported" if supported else "coverage-tile--blocked"
        reason = _simple_reason(participant)
        short_reason = _short_reason(participant)
        participant_id = _fmt(participant.get("participant_id"), 0)
        tiles.append(
            f"""<details class="coverage-tile {tile_class}" data-participant="{participant_id}" title="{_esc(reason)}">
<summary><span class="coverage-number">{participant_id}</span>
<span class="coverage-status">{status_text}</span>
<span class="coverage-short">{_esc(short_reason)}</span></summary>
<p>{_esc(reason)}</p>
</details>"""
        )
    return '<div class="coverage-grid">' + "".join(tiles) + "</div>"


def _coverage_table(coverage: dict) -> str:
    rows = []
    for participant in coverage.get("participants", []):
        supported = participant.get("status") == "supported"
        status_text = "Suportado" if supported else "Bloqueado"
        status_class = "state-pill--ok" if supported else "state-pill--warning"
        rows.append(
            "<tr>"
            f"<th scope='row'>{_fmt(participant.get('participant_id'), 0)}</th>"
            f"<td><span class='state-pill {status_class}'>{status_text}</span></td>"
            f"<td>{_fmt(participant.get('baseline_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(participant.get('best_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(participant.get('predicted_difference_mg_dl'))}</td>"
            f"<td>{_esc(_simple_reason(participant))}</td>"
            "</tr>"
        )
    return (
        "<div class='table-scroll'><table><thead><tr>"
        "<th>Participante</th><th>Status</th><th>Referência prevista</th>"
        "<th>Melhor previsão</th><th>Diferença</th><th>Motivo</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _pipeline_svg(provenance: dict, feature_count: object, template_count: object) -> str:
    raw_count = _fmt(provenance.get("source_participant_csv_count"), 0)
    eligible_count = _fmt(provenance.get("eligible_participant_count"), 0)
    feature_text = _fmt(feature_count, 0)
    template_text = _fmt(template_count, 0)
    labels = [
        ("Dados CGMacros", f"{raw_count} participantes; {eligible_count} elegíveis"),
        ("Rede neural MLP", f"{feature_text} variáveis"),
        ("Algoritmo genético", f"{template_text} trajetórias"),
        ("Plano D7–D9", "Previsão para D9"),
    ]
    nodes = []
    for index, (title, detail) in enumerate(labels):
        x = index * 280
        nodes.append(
            f'<g class="pipeline-node"><rect x="{x}" y="20" width="240" height="112" rx="16"/>'
            f'<text class="pipeline-title" x="{x + 123}" y="66" text-anchor="middle">'
            f'{_esc(title)}</text><text class="pipeline-detail" x="{x + 123}" y="94" '
            f'text-anchor="middle">{_esc(detail)}</text></g>'
        )
    arrows = "".join(
        f'<path class="pipeline-arrow" marker-end="url(#pipeline-arrowhead)" '
        f'd="M {index * 280 + 246} 76 H {index * 280 + 270}"/>'
        for index in range(3)
    )
    desktop_svg = f"""<svg class="pipeline-svg pipeline-svg--desktop" viewBox="0 0 1080 152"
role="img" aria-label="Fluxo: dados CGMacros, rede neural MLP, algoritmo genético e previsão">
<defs><marker id="pipeline-arrowhead" markerWidth="8" markerHeight="8" refX="6" refY="4"
orient="auto"><path d="M0,0 L8,4 L0,8 Z" class="pipeline-arrowhead"/></marker></defs>
{''.join(nodes)}{arrows}
</svg>"""
    mobile_nodes = []
    for index, (title, detail) in enumerate(labels):
        y = 16 + index * 132
        mobile_nodes.append(
            f'<g class="pipeline-node"><rect x="22" y="{y}" width="336" height="104" rx="16"/>'
            f'<text class="pipeline-title" x="190" y="{y + 44}" text-anchor="middle">'
            f'{_esc(title)}</text><text class="pipeline-detail" x="190" y="{y + 72}" '
            f'text-anchor="middle">{_esc(detail)}</text></g>'
        )
    mobile_arrows = "".join(
        f'<path class="pipeline-arrow pipeline-arrow--vertical" '
        f'marker-end="url(#pipeline-arrowhead-mobile)" '
        f'd="M 190 {16 + index * 132 + 106} V {16 + (index + 1) * 132 - 8}"/>'
        for index in range(3)
    )
    mobile_svg = f"""<svg class="pipeline-svg pipeline-svg--mobile" viewBox="0 0 380 544"
role="img" aria-label="Fluxo vertical: dados CGMacros, rede neural MLP, algoritmo genético e previsão">
<defs><marker id="pipeline-arrowhead-mobile" markerWidth="8" markerHeight="8" refX="4" refY="6"
orient="auto"><path d="M0,0 L4,8 L8,0 Z" class="pipeline-arrowhead"/></marker></defs>
{''.join(mobile_nodes)}{mobile_arrows}
</svg>"""
    return desktop_svg + mobile_svg


def _badge_icon(kind: str) -> str:
    paths = {
        "ok": '<path d="m5 12 4 4L19 6"/>',
        "split": '<path d="M12 3v18M5 7h14M5 17h14"/>',
        "tests": '<path d="m5 12 4 4L19 6"/>',
        "coverage": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    }
    return (
        '<svg class="badge-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">'
        f'<g fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{paths[kind]}</g></svg>'
    )


def _historical_table(historical: dict) -> str:
    rows = []
    for run in historical.get("runs", []):
        if "best_candidate_prediction_mg_dl" not in run:
            continue
        rows.append(
            "<tr>"
            f"<td>{_fmt(run.get('seed'), 0)}</td>"
            f"<td>{_fmt(run.get('baseline_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(run.get('best_candidate_prediction_mg_dl'))}</td>"
            f"<td>{_fmt(run.get('predicted_difference_mg_dl'))}</td>"
            f"<td>{_fmt(run.get('out_of_training_support_candidates'), 0)}/900</td>"
            "</tr>"
        )
    return (
        "<div class='table-scroll'><table><thead><tr>"
        "<th>Seed</th><th>Referência prevista</th><th>Previsão histórica</th>"
        "<th>Diferença</th><th>Candidatos fora da faixa</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        if rows else "<p>Não há execuções históricas registradas.</p>"
    )


def render() -> Path:
    validation = _read_json(ROOT / "ai_lab/final_validation.json")
    ai_lab = _read_json(ROOT / "ai_lab/report.json")
    metrics = _read_json(ROOT / "models/wide_mlp_metrics.json")
    demo = _read_json(ROOT / "ai_lab/demo_report.json")
    algorithm = demo.get("algorithm", {})
    coverage = _read_json(ROOT / "ai_lab/test_coverage_report.json")
    historical = _read_json(ROOT / "ai_lab/historical_seed_runs.json")

    test_mae = metrics.get("mlp", {}).get("test", {}).get("mae")
    validation_mae = metrics.get("mlp", {}).get("validation", {}).get("mae")
    tests = ai_lab.get("tests", {})
    compatibility = validation.get("compatibility", {})
    provenance = validation.get("data_provenance", {})
    split = compatibility.get("split_participant_counts", {})
    test_count = int(coverage.get("participants_in_test_split", 0))
    supported_count = int(coverage.get("supported_participants", 0))
    historical_participant_id = historical.get("participant_id", "—")
    reference_plan = demo.get("baseline_plan", [])
    selected_plan = demo.get("recommended_plan", [])
    reference_id = demo.get("baseline_source_training_participant_id", "—")
    selected_id = demo.get("recommended_source_training_participant_id", "—")
    minimum = validation.get(
        "exhaustive_training_template_comparison", {}
    ).get("minimum_predicted_d9_glucose_mg_dl")
    history = demo.get("fitness_history", [])
    plan_table = _plan_table(reference_plan, selected_plan)
    plan_cards = _plan_cards(reference_plan, selected_plan)
    coverage_table = _coverage_table(coverage)
    coverage_grid = _coverage_grid(coverage)

    check_rows = []
    for result in validation.get("checks", []):
        name = CHECK_LABELS.get(
            result.get("name", ""),
            result.get("name", "Verificação").replace("_", " "),
        )
        passed = bool(result.get("passed"))
        check_rows.append(
            f"<li><span>{_esc(name)}</span>"
            f"<strong class='state-pill {'state-pill--ok' if passed else 'state-pill--error'}'>"
            f"{'Verificado' if passed else 'Falhou'}</strong></li>"
        )
    checks_html = (
        "<ul class='check-list'>" + "".join(check_rows) + "</ul>"
        if check_rows else "<p>As verificações ainda não foram executadas.</p>"
    )

    split_text = "/".join(
        str(split.get(key, "—")) for key in ("train", "valid", "test")
    )
    provenance_ok = provenance.get("passed") is True
    provenance_badge = (
        f"<span class='badge badge--ok'>{_badge_icon('ok')}Somente base CGMacros</span>"
        if provenance_ok else
        f"<span class='badge badge--warning'>{_badge_icon('ok')}Proveniência pendente</span>"
    )
    status_text = "Validação computacional concluída" if validation.get(
        "execution_checks_passed"
    ) else "Validação computacional pendente"
    warning_text = (
        f"Diferença prevista menor que o MAE de teste "
        f"({_fmt(test_mae)}); não é efeito clínico nem causal."
    )
    reference_id_html = _esc(reference_id)
    selected_id_html = _esc(selected_id)
    exhaustive = validation.get("exhaustive_training_template_comparison", {})
    pattern = _read_json(ROOT / "ai_lab/pattern_support_report.json")
    feature_count = compatibility.get(
        "expected_feature_count", metrics.get("features")
    )
    trajectory_count = pattern.get(
        "support_diagnostics", {}
    ).get("support_valid_template_count", pattern.get("support_valid_training_templates"))
    pipeline_diagram = _pipeline_svg(provenance, feature_count, trajectory_count)
    change_value = demo.get("predicted_change_mg_dl")
    change_number = float(change_value) if change_value is not None else None
    change_arrow = "↓" if change_number is not None and change_number < 0 else (
        "↑" if change_number is not None and change_number > 0 else "→"
    )
    change_text = _signed(change_number, 2) if change_number is not None else "—"
    demo_data_json = json.dumps(
        {
            "participant_id": demo.get("participant_id"),
            "fitness_history": history,
            "minimum_enumerated": minimum,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    warning_count = validation.get("compatibility", {}).get(
        "data_checker_warning_count", "—"
    )

    page = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>GLUCOAI · CGMacros AI Lab</title>
<link rel="stylesheet" href="/ai_lab/static/dashboard.css">
</head>
<body>
<header class="site-header">
  <div class="header-inner">
    <div><p class="eyebrow">Projeto acadêmico</p>
    <h1>GLUCOAI · CGMacros AI Lab</h1>
    <p class="header-subtitle">Sistema experimental de recomendação baseado em dados observacionais.</p></div>
    <span class="status-pill {'status-pill--ok' if validation.get('execution_checks_passed') else 'status-pill--warning'}">
      {_esc(status_text)}</span>
  </div>
</header>
<nav class="site-nav" aria-label="Navegação principal">
  <div class="nav-inner">
    <a href="#summary">Resumo</a><a href="#plan">Plano</a><a href="#charts">Gráficos</a>
    <a href="#coverage">Cobertura</a><a href="#limits">Limitações</a>
    <a href="#checks">Verificações</a><a href="#explorer">Explorar</a>
  </div>
</nav>
<section class="pipeline-wrap" aria-label="Pipeline do sistema">
  <div class="pipeline-inner"><h2 class="visually-hidden">Etapas do pipeline</h2>
    {pipeline_diagram}
  </div>
</section>
<main>
<details class="card section-card summary-card" id="summary" open>
  <summary><span class="section-number">01</span><span>Resumo</span></summary>
  <div class="card-content">
    <p class="project-question">Dado D1–D6, que comportamento em D7–D9 minimiza a glicose prevista em D9?</p>
    <div class="participant-picker">
      <label for="summary-participant-select">Analisar participante da base CGMacros</label>
      <select id="summary-participant-select" aria-describedby="summary-participant-help">
        <option value="{_fmt(demo.get('participant_id'), 0)}">Participante {_fmt(demo.get('participant_id'), 0)}</option>
      </select>
      <span id="summary-participant-help" class="muted">A seleção apresenta D1–D6 dos {_fmt(provenance.get('source_participant_csv_count'), 0)} participantes. Planos e previsões ficam restritos ao conjunto de teste ({_fmt(test_count, 0)} participantes elegíveis).</span>
    </div>
    <p id="summary-participant-status" class="demo-participant" aria-live="polite">
      Carregando o histórico D1–D6 do participante {_fmt(demo.get('participant_id'), 0)}…
    </p>
    <div id="summary-observed" class="summary-observed" aria-live="polite">
      <article class="summary-stat"><span>Histórico selecionado</span><strong>D1–D6</strong></article>
    </div>
    <details class="profile-details">
      <summary>Ver perfil clínico e demográfico disponível</summary>
      <div id="participant-profile" class="profile-grid"></div>
    </details>
    <div id="summary-forecast" class="summary-forecast"
      data-test-mae="{test_mae}" aria-live="polite">
      <div class="kpi-grid">
        <article class="kpi-card kpi-card--reference">
          <h3>Referência prevista</h3>
          <p class="kpi-value">{_fmt(demo.get('baseline_prediction_mg_dl'))}<span>mg/dL</span></p>
          <p class="kpi-note">Trajetória de treino {reference_id_html}</p>
        </article>
        <article class="kpi-card kpi-card--best">
          <h3>Melhor plano previsto</h3>
          <p class="kpi-value">{_fmt(demo.get('recommended_prediction_mg_dl'))}<span>mg/dL</span></p>
          <p class="kpi-note">Trajetória de treino {selected_id_html}</p>
        </article>
        <article class="kpi-card kpi-card--delta">
          <h3>Diferença prevista</h3>
          <p class="kpi-value"><span class="kpi-arrow" aria-hidden="true">{change_arrow}</span>
          {change_text}<span>mg/dL</span></p>
          <p class="kpi-note">Melhor plano − referência</p>
        </article>
      </div>
      <p class="caution">{_esc(warning_text)}</p>
    </div>
    <aside id="summary-offline-notice" class="notice notice--offline" role="status" hidden>
      <h3>Não foi possível carregar os dados deste participante</h3>
      <p>Esta área funciona com o servidor local ligado. Execute:
      <code>PYTHONPATH=. .venv/bin/python -m ai_lab.web_app</code> e abra
      <code>http://127.0.0.1:8765/</code>.</p>
    </aside>
    <div class="badge-row">
      {provenance_badge}
      <span class="badge badge--neutral">{_badge_icon('split')}Split por participante {_esc(split_text)}</span>
      <span class="badge badge--ok">{_badge_icon('tests')}{_fmt(tests.get('passed', 0), 0)} testes aprovados</span>
      <span class="badge badge--warning">{_badge_icon('coverage')}Cobertura {supported_count}/{test_count}</span>
    </div>
  </div>
</details>

<section class="card limitations-card" id="limits" aria-labelledby="limits-title">
  <div class="card-content">
    <h2 id="limits-title">Limitações</h2>
    <ul class="limits-list">
      <li>Somente {test_count} participantes no teste.</li>
      <li>MAE de validação {_fmt(validation_mae)} mg/dL versus {_fmt(test_mae)} mg/dL no teste.</li>
      <li>Dados observacionais; previsões não mostram causalidade.</li>
      <li>A referência é a trajetória de treino mais próxima, não um contrafactual.</li>
      <li>O teste é reavaliado a cada revisão; não é um holdout puro.</li>
      <li>O filtro min/max é conservador e univariado; não garante suporte de combinações.</li>
    </ul>
  </div>
</section>

<details class="card section-card" id="plan" open>
  <summary><span class="section-number">02</span><span>Comportamento observado e plano</span></summary>
  <div class="card-content">
    <p class="section-intro">O histórico abaixo acompanha o participante selecionado. Uma comparação para D7–D9 só aparece quando há suporte e uma execução disponível.</p>
    <div id="observed-day-cards" class="observed-day-grid"></div>
    <aside id="participant-plan-status" class="notice notice--offline" role="status"></aside>
    <div id="participant-recommended-plan">
      <p class="demo-participant">Avaliação registrada para o participante {_fmt(demo.get('participant_id'), 0)}</p>
      <p class="plan-legend">Trajetória observada em participante do treino ({selected_id_html}), não é plano criado livremente.</p>
      <div class="bar-legend"><span><i class="legend-box legend-box--reference"></i>Referência</span>
        <span><i class="legend-box legend-box--selected"></i>Plano selecionado</span>
        <span>Δ = selecionado − referência.</span></div>
      {plan_cards}
      <details class="full-table">
        <summary>Ver tabela completa</summary>
        {plan_table}
      </details>
      <p class="caution">As diferenças e previsões são estimativas do modelo; não são recomendações clínicas.</p>
    </div>
  </div>
</details>

<details class="card section-card" id="charts" open>
  <summary><span class="section-number">03</span><span>Gráficos</span></summary>
  <div class="card-content">
  <p id="charts-participant-title" class="section-intro">Gráficos do participante selecionado · histórico D1–D6.</p>
  <div class="chart-grid">
    <article class="chart-card">
      <h3>Glicose diária</h3>
      <div id="glucose-chart" class="dynamic-chart" role="img" aria-label="Glicose de D1 a D6"></div>
    </article>
    <article class="chart-card">
      <h3>Glicose: média e intervalo diário</h3>
      <div id="glucose-range-chart" class="dynamic-chart" role="img" aria-label="Média, mínima e máxima da glicose"></div>
    </article>
    <article class="chart-card">
      <h3>Energia e carboidratos</h3>
      <div id="behavior-chart" class="dynamic-chart" role="img" aria-label="Calorias e carboidratos diários"></div>
    </article>
    <article class="chart-card">
      <h3>Macronutrientes e fibra</h3>
      <div id="macro-chart" class="dynamic-chart" role="img" aria-label="Carboidratos, proteína, gordura e fibra"></div>
    </article>
    <article class="chart-card">
      <h3>Tempo nas faixas de glicose</h3>
      <div id="glucose-ranges-chart" class="dynamic-chart" role="img" aria-label="Tempo em faixa, acima e abaixo da faixa"></div>
    </article>
    <article class="chart-card">
      <h3>Atividade física</h3>
      <div id="activity-chart" class="dynamic-chart" role="img" aria-label="Atividade física e gasto energético diário"></div>
    </article>
    <article class="chart-card">
      <h3>Frequência cardíaca e intensidade</h3>
      <div id="physiology-chart" class="dynamic-chart" role="img" aria-label="Frequência cardíaca e METs"></div>
    </article>
    <article class="chart-card" id="prediction-chart-card" hidden>
      <h3>Previsões para D9</h3>
      <div id="prediction-chart" class="dynamic-chart" role="img" aria-label="Previsões para glicose no D9"></div>
    </article>
    <article class="chart-card" id="fitness-chart-card" hidden>
      <h3>Convergência da busca genética</h3>
      <div id="fitness-chart" class="dynamic-chart" role="img" aria-label="Histórico de fitness da busca genética"></div>
    </article>
  </div>
  <p id="charts-note" class="muted">Os gráficos descrevem dados observados D1–D6. Previsões e convergência só são exibidas quando há execução para o participante selecionado.</p>
</details>

<details class="card section-card" id="coverage" open>
  <summary><span class="section-number">04</span><span>Cobertura dos participantes de teste · {supported_count}/{test_count}</span></summary>
  <div class="card-content">
    <p class="section-intro">Cada participante é avaliado usando somente D1–D6. Bloqueios permanecem ativos; nenhum plano ou previsão é mostrado quando os valores ficam fora da faixa observada no treino (OOD).</p>
    {coverage_grid}
    <details class="full-table">
      <summary>Ver tabela completa</summary>
      {coverage_table}
    </details>
  </div>
</details>

<details class="card section-card historical-section">
  <summary><span class="section-number">05</span><span>Execuções anteriores e histórico da sessão</span></summary>
  <div class="card-content">
    <div id="session-runs">
      <h3>Execuções desta sessão · participante <span id="session-runs-participant">—</span></h3>
      <p class="muted">Comparações feitas nesta aba do navegador. São registros experimentais; não são evidência clínica ou causal.</p>
      <div id="session-run-history"></div>
    </div>
    <div id="historical-demo-content" class="invalidated-archive" data-participant-historical="{_fmt(historical_participant_id, 0)}">
      <span class="invalid-banner">INVALIDADO – não são resultados</span>
      <p>Estas execuções antigas são do participante {_fmt(historical_participant_id, 0)} e estão invalidadas por extrapolação fora do suporte dos dados de treino. Não são resultados vigentes nem recomendações.</p>
      {_historical_table(historical)}
      <p class="muted">Trajetórias observadas analisadas: {_fmt(pattern.get('training_template_count', '—'), 0)}; com suporte: {_fmt(pattern.get('support_valid_training_templates', '—'), 0)}. Experimento descritivo, não recomendação.</p>
    </div>
    <p id="historical-participant-note" class="muted" hidden></p>
  </div>
</details>

<details class="card section-card" id="checks">
  <summary><span class="section-number">06</span><span>Verificações técnicas</span></summary>
  <div class="card-content">
    <p class="section-intro">Estado da execução: {_esc(status_text)}. Nenhum código de saída ausente é exibido como erro.</p>
    {checks_html}
    <p>Features da MLP: {_fmt(validation.get('compatibility', {}).get('expected_feature_count'), 0)}.
    Teste usado para ajuste: {_fmt(metrics.get('test_used_for_tuning'))}.
    Avisos do verificador de dados: {_fmt(warning_count, 0)}.</p>
    <p>Teste AI Lab: {_fmt(tests.get('passed', 0), 0)} aprovados de {_fmt(tests.get('total', 0), 0)}.</p>
  </div>
</details>

<details class="card section-card" id="hashes">
  <summary><span class="section-number">07</span><span>Hashes e identificação da execução</span></summary>
  <div class="card-content hash-grid">
    <p><span>Execução integrada</span><code>{_esc(validation.get('run_id', '—'))}</code></p>
    <p><span>Execução da demonstração</span><code>{_esc(demo.get('run_id', '—'))}</code></p>
    <p><span>SHA-256 da MLP</span><code>{_esc(validation.get('artifact_versions', {}).get('model_sha256', '—'))}</code></p>
    <p><span>SHA-256 do gráfico de convergência</span><code>{_esc(demo.get('fitness_plot_sha256', '—'))}</code></p>
    <p><span>Gerado em</span><code>{_esc(validation.get('generated_at_utc', '—'))}</code></p>
  </div>
</details>

<details class="card section-card explorer-section" id="explorer">
  <summary><span class="section-number">08</span><span>Explorar histórico D1–D6 e executar a busca</span></summary>
  <div class="card-content">
    <p class="section-intro">A interface envia somente o histórico D1–D6 para a avaliação prospectiva. Nenhum resultado observado de D7–D9 é usado na seleção.</p>
    <aside id="explorer-offline-notice" class="notice notice--offline" role="status" hidden>
      <h3>Área disponível com o servidor local</h3>
      <p>Esta área funciona com o servidor local ligado. Execute:
      <code>PYTHONPATH=. .venv/bin/python -m ai_lab.web_app</code> e abra
      <code>http://127.0.0.1:8765/</code>.</p>
    </aside>
    <div class="controls">
      <label>Participante selecionado<select id="participant-select"><option>Carregando…</option></select></label>
      <button id="load-history" type="button" class="button button--secondary">Carregar histórico D1–D6</button>
    </div>
    <p id="history-status" class="muted" aria-live="polite">Aguardando servidor local.</p>
    <div id="participant-support" aria-live="polite"></div>
    <details class="full-table"><summary>Ver todos os campos diários D1–D6</summary>
      <div id="history-table" class="table-scroll"></div>
    </details>
    <h3>Parâmetros da busca</h3>
    <div class="controls controls--parameters">
      <label>População<input id="population-size" type="number" min="2" max="100" value="{_esc(algorithm.get('population_size', ''))}"></label>
      <label>Gerações<input id="generation-count" type="number" min="1" max="100" value="{_esc(algorithm.get('generations_limit', ''))}"></label>
      <label>Taxa de cruzamento<input id="crossover-rate" type="number" min="0" max="1" step="0.05" value="{_esc(algorithm.get('crossover_rate', ''))}"></label>
      <label>Taxa de mutação<input id="mutation-rate" type="number" min="0" max="1" step="0.05" value="{_esc(algorithm.get('mutation_rate', ''))}"></label>
      <label>Semente<input id="run-seed" type="number" value="{_esc(algorithm.get('seed', ''))}"></label>
    </div>
    <button id="run-recommendation" type="button" class="button">Executar busca experimental</button>
    <p id="recommendation-status" role="status" aria-live="polite"></p>
    <div id="recommendation-result"></div>
  </div>
</details>

<footer class="page-footer">
  <p>Painel local, sem serviços externos ou dependências carregadas por CDN.</p>
  <p>As previsões não demonstram eficácia, efeito causal ou benefício clínico.</p>
</footer>
</main>
<script id="dashboard-demo-data" type="application/json">{demo_data_json}</script>
<script src="/ai_lab/static/dashboard.js" defer></script>
</body></html>"""

    OUTPUT.write_text(page, encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(f"Dashboard written to {render().relative_to(ROOT)}")
