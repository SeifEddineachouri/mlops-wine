import json
import shutil

import joblib
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wine_mlops.api import create_app
from wine_mlops.common import CLASSES, FEATURES, ID, TARGET, sha256_file, write_json
from wine_mlops.release import activate, check_gate, evaluate, load_release, promote, validate_version


QUALITY = {"min_validation_f1": 0.85, "min_gain": 0.10}


def scores(f1):
    return {"quality": QUALITY, "validation": {"f1_macro": f1}, "baseline": {"f1_macro": 0.2},
            "gain": f1 - 0.2}


@pytest.fixture(scope="module")
def wine_sample():
    wine = load_wine(as_frame=True).frame.rename(columns={"target": TARGET})
    wine.insert(0, ID, [f"wine-{index:03}" for index in range(len(wine))])
    X = wine[FEATURES]
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42),
    ).fit(X, wine[TARGET])
    return wine, model


@pytest.fixture
def archived(tmp_path, wine_sample, monkeypatch):
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    wine, source_model = wine_sample
    test_path = tmp_path / "data" / "processed" / "test.csv"
    test_path.parent.mkdir(parents=True)
    wine.to_csv(test_path, index=False)
    params = {
        "seed": 42,
        "split": {"validation": 0.2, "test": 0.2},
        "train": {"c_values": [0.1, 1, 10], "forest_trees": 150, "scale_logistic": True, "cv_folds": 4},
        "quality": QUALITY,
        "monitor": {"min_batch_size": 20, "mean_shift": 0.5, "missing_rate": 0.2, "min_labeled_f1": 0.85},
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    candidate = tmp_path / "models" / "candidate"
    candidate.mkdir(parents=True)
    model_path = candidate / "model.joblib"
    joblib.dump(source_model, model_path)
    write_json(candidate / "metadata.json", {**scores(0.95), "model_sha256": sha256_file(model_path),
                                             "test_sha256": sha256_file(test_path)})
    write_json(candidate / "reference.json", {"row_count": len(wine), "features": {}})
    (candidate / "environment.txt").write_text("pytest\n", encoding="utf-8")
    promote(tmp_path, "v1")
    activate(tmp_path, "v1")
    return tmp_path


@pytest.fixture
def row(wine_sample):
    wine, _ = wine_sample
    return wine.iloc[0][FEATURES].to_dict()


def test_quality_gate_rejects_low_score():
    with pytest.raises(ValueError, match="F1 macro"):
        check_gate(scores(0.75), QUALITY)


def test_quality_gate_rejects_changed_policy():
    with pytest.raises(ValueError, match="Politique qualité modifiée"):
        check_gate(scores(0.95), {**QUALITY, "min_gain": 0.11})


def test_version_name_validation():
    assert validate_version("v2-2026_11") == "v2-2026_11"
    for value in ("", "../v1", "v1/other", "v1\\other", "NUL", "v1."):
        with pytest.raises(ValueError):
            validate_version(value)


def test_archive_keeps_predictions_and_refuses_overwrite(archived, wine_sample):
    wine, source_model = wine_sample
    X = wine[FEATURES].iloc[:10]
    loaded, metadata, _ = load_release(archived, "v1")
    np.testing.assert_array_equal(source_model.predict_proba(X), loaded.predict_proba(X))
    assert metadata["version"] == "v1"
    with pytest.raises(FileExistsError, match="déjà archivée"):
        promote(archived, "v1")


def test_tampered_model_rejected_before_loading(archived, monkeypatch):
    (archived / "releases" / "v1" / "model.joblib").write_bytes(b"altered")

    def must_not_load(*args, **kwargs):
        pytest.fail("A corrupted model must be rejected before calling joblib.load")

    monkeypatch.setattr(joblib, "load", must_not_load)
    with pytest.raises(ValueError, match="Empreinte du modèle incorrecte"):
        load_release(archived, "v1")


def test_final_test_verified_and_report_immutable(archived):
    test_path = archived / "data" / "processed" / "test.csv"
    original = test_path.read_bytes()
    test_path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="SHA-256 du lot test diffère"):
        evaluate(archived, "v1")
    test_path.write_bytes(original)
    result = evaluate(archived, "v1")
    assert len(result["confusion_matrix"]) == 3
    assert sum(map(sum, result["confusion_matrix"])) == 178
    assert 0 <= result["f1_macro"] <= 1
    with pytest.raises(FileExistsError, match="rapport de test"):
        evaluate(archived, "v1")


def test_api_contract_valid_and_null(archived, row):
    partly_missing = {**row, FEATURES[0]: None}
    with TestClient(create_app(archived)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "v1"}
        assert client.get("/schema").json()["features"] == FEATURES
        response = client.post("/predict", json={"rows": [row, partly_missing]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "v1"
    assert body["classes"] == CLASSES
    assert len(body["predictions"]) == 2
    probabilities = np.array(body["probabilities"])
    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert body["predictions"] == [CLASSES[index] for index in probabilities.argmax(axis=1)]


def test_api_rejects_invalid_requests(archived, row):
    missing_key = row.copy()
    del missing_key[FEATURES[-1]]
    invalid = (
        [], [row] * 101, [{**row, TARGET: 1}], [missing_key], [{**row, FEATURES[0]: -1}],
        [{**row, FEATURES[0]: "inconnu"}], [{**row, FEATURES[0]: True}],
    )
    with TestClient(create_app(archived)) as client:
        for rows in invalid:
            response = client.post("/predict", json={"rows": rows})
            assert response.status_code == 422, response.text
        payload = json.dumps({"rows": [{**row, FEATURES[0]: float("inf")}]})
        assert client.post("/predict", content=payload, headers={"Content-Type": "application/json"}).status_code == 422


def test_service_keeps_version_until_restart_and_env_has_priority(archived, monkeypatch):
    promote(archived, "v2")
    with TestClient(create_app(archived)) as client:
        activate(archived, "v2")
        assert client.get("/health").json()["model_version"] == "v1"
    with TestClient(create_app(archived)) as client:
        assert client.get("/health").json()["model_version"] == "v2"
    monkeypatch.setenv("MODEL_VERSION", "v1")
    with TestClient(create_app(archived)) as client:
        assert client.get("/health").json()["model_version"] == "v1"
