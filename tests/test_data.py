from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wine_mlops.common import FEATURES, ID, TARGET, sha256_file
from wine_mlops.data import check_new_rows, ingest, prepare, read_data, validate


@pytest.fixture
def lot():
    return pd.DataFrame([
        {ID: "wine-001", **{name: 1.0 for name in FEATURES}, TARGET: 0},
        {ID: "wine-002", **{name: 2.0 for name in FEATURES}, TARGET: 1},
    ])


def test_convertible_text_and_partial_missing(lot):
    lot["alcohol"] = ["14.23", None]
    clean = validate(lot)
    assert clean.loc[0, "alcohol"] == 14.23
    assert np.isnan(clean.loc[1, "alcohol"])
    assert lot.loc[0, "alcohol"] == "14.23"
    assert list(clean.columns) == [ID, *FEATURES, TARGET]


@pytest.mark.parametrize("value", ["inconnu", -0.1, np.inf])
def test_invalid_measure_is_rejected(lot, value):
    lot["alcohol"] = [value, 1.0]
    with pytest.raises(ValueError, match="alcohol"):
        validate(lot)


def test_duplicate_identifier_is_rejected(lot):
    lot.loc[1, ID] = lot.loc[0, ID]
    with pytest.raises(ValueError, match="uniques"):
        validate(lot)


def test_fully_missing_feature_is_rejected(lot):
    lot["alcohol"] = np.nan
    with pytest.raises(ValueError, match="entièrement manquante"):
        validate(lot)


def test_unexpected_target_is_rejected(lot):
    lot.loc[0, TARGET] = 7
    with pytest.raises(ValueError, match="classes permises"):
        validate(lot)


def test_new_id_does_not_hide_duplicate_measurements(lot):
    lot.loc[0, "alcohol"] = np.nan
    history = validate(lot)
    new = history.iloc[[0]].assign(sample_id="demo-001")
    with pytest.raises(ValueError, match="Mesures identiques"):
        check_new_rows(new, history)


def test_split_is_disjoint_complete_and_reproducible(tmp_path):
    template = Path(__file__).resolve().parents[1] / "params.yaml"
    (tmp_path / "params.yaml").write_bytes(template.read_bytes())
    ingest(tmp_path)
    first = prepare(tmp_path)
    second = prepare(tmp_path)
    partitions = first["partitions"]
    assert [partitions[name]["rows"] for name in ("train", "validation", "test")] == [106, 36, 36]
    assert first == second
    assignments = tmp_path / "data/processed/assignments.csv"
    assert sha256_file(assignments) == first["assignments_sha256"]
    rows = read_data(assignments)
    assert len(rows) == 178 and rows[ID].is_unique
    raw = read_data(tmp_path / "data/raw/wine.csv")
    assert set(rows[ID]) == set(raw[ID])
