import json
from http.server import ThreadingHTTPServer
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from ai_lab.web_app import create_handler


@pytest.fixture
def local_dashboard():
    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get_json(url):
    with urlopen(url, timeout=15) as response:
        return response.status, json.loads(response.read())


def test_local_dashboard_and_history_api_are_served_without_future_days(local_dashboard):
    with urlopen(f"{local_dashboard}/", timeout=15) as response:
        assert response.status == 200
        dashboard_html = response.read()
        assert b"CGMacros AI Lab" in dashboard_html
        assert b'data-participant-historical="6"' in dashboard_html
        assert b'id="session-run-history"' in dashboard_html
    participants_status, participants = _get_json(f"{local_dashboard}/api/participants")
    assert participants_status == 200
    assert len(participants["participants"]) == 45
    split_counts = {
        split: sum(row["split"] == split for row in participants["participants"])
        for split in ("train", "valid", "test", "ineligible")
    }
    assert split_counts == {"train": 25, "valid": 9, "test": 9, "ineligible": 2}
    participant_id = next(
        row["participant_id"] for row in participants["participants"]
        if row["split"] == "train"
    )
    history_status, history = _get_json(
        f"{local_dashboard}/api/history?participant_id={participant_id}"
    )
    assert history_status == 200
    assert history["split"] == "train"
    assert history["history_days"] == [1, 2, 3, 4, 5, 6]
    assert [row["day"] for row in history["history"]] == [1, 2, 3, 4, 5, 6]
    assert all("target_d9_gl_mean" not in row for row in history["history"])
    assert "target_d9_gl_mean" not in history["profile"]
    assert {"protein_total", "fat_total", "active_min", "cal_activity_sum"} <= set(
        history["history"][0]
    )
    assert {"age", "bmi", "a1c", "fasting_glu"} <= set(history["profile"])

    ineligible_status, ineligible_history = _get_json(
        f"{local_dashboard}/api/history?participant_id=18"
    )
    assert ineligible_status == 200
    assert ineligible_history["split"] == "ineligible"
    assert ineligible_history["history_days"] == [1, 2, 3, 4, 5, 6]


def test_local_dashboard_blocks_unsupported_recommendation_and_hides_predictions(local_dashboard):
    _, coverage = _get_json(f"{local_dashboard}/api/coverage")
    participant_id = next(
        row["participant_id"] for row in coverage["participants"]
        if row["status"] != "supported"
    )
    payload = {
        "participant_id": participant_id,
        "seed": 42,
        "population_size": 4,
        "generations": 1,
        "crossover_rate": 0.8,
        "mutation_rate": 0.1,
    }
    request = Request(
        f"{local_dashboard}/api/recommend",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=30)
    assert error.value.code == 409
    result = json.loads(error.value.read())
    assert result["status"] == "blocked_no_supported_recommendation"
    assert result["recommendation_available"] is False
    assert result["valid_candidates_seen"] == 0
    assert result["baseline_valid"] is False
    assert "recommended_prediction_mg_dl" not in result
    assert result["support_diagnostics"]["candidate_evaluations"] == 0


def test_local_dashboard_restricts_recommendations_to_test_split(local_dashboard):
    _, participants = _get_json(f"{local_dashboard}/api/participants")
    participant_id = next(
        row["participant_id"] for row in participants["participants"]
        if row["split"] == "train"
    )
    payload = {
        "participant_id": participant_id,
        "seed": 42,
        "population_size": 4,
        "generations": 1,
        "crossover_rate": 0.8,
        "mutation_rate": 0.1,
    }
    request = Request(
        f"{local_dashboard}/api/recommend",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=15)
    assert error.value.code == 400
    assert "restricted to eligible participants in the test split" in json.loads(
        error.value.read()
    )["error"]


def test_local_dashboard_runs_supported_training_template_search(local_dashboard):
    payload = {
        "participant_id": 19,
        "seed": 42,
        "population_size": 6,
        "generations": 2,
        "crossover_rate": 0.8,
        "mutation_rate": 0.1,
    }
    request = Request(
        f"{local_dashboard}/api/recommend",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        status = response.status
        result = json.loads(response.read())
    assert status == 200
    assert result["status"] == "completed"
    assert result["history_days_used"] == [1, 2, 3, 4, 5, 6]
    assert result["baseline_source_training_participant_id"] != 19
    assert result["recommended_source_training_participant_id"] != 19
    assert result["baseline_definition"]
    assert result["recommended_plan"]
    assert "predicted_change_mg_dl" in result


def test_local_dashboard_does_not_expose_raw_project_files(local_dashboard):
    with pytest.raises(HTTPError) as error:
        urlopen(f"{local_dashboard}/data/processed/dataset_wide.csv", timeout=15)
    assert error.value.code == 404
