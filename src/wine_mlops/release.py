import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from wine_mlops.common import (
    FEATURES,
    TARGET,
    load_params,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)
from wine_mlops.data import read_data, validate
from wine_mlops.metrics import classification_metrics


ARCHIVE_FILES = ("model.joblib", "metadata.json", "reference.json", "environment.txt")


def validate_version(version: str) -> str:
    """N'accepter qu'un nom de dossier simple et portable."""
    if not isinstance(version, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", version):
        raise ValueError("Nom de version invalide. Utilisez des lettres, chiffres, tirets ou tirets bas.")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", version, re.IGNORECASE):
        raise ValueError("Nom de version réservé sous Windows.")
    return version


def check_gate(metadata: dict, quality: dict) -> None:
    """Appliquer la politique de validation consignée lors de l'entraînement."""
    if metadata["quality"] != quality:
        raise ValueError("Politique qualité modifiée depuis l'entraînement. Relancez train.")

    f1 = metadata["validation"]["f1_macro"]
    baseline_f1 = metadata["baseline"]["f1_macro"]
    if not (0 <= f1 <= 1 and 0 <= baseline_f1 <= 1):
        raise ValueError("Les F1 de validation et de référence doivent être compris entre 0 et 1.")
    gain = f1 - baseline_f1
    if not math.isclose(gain, metadata["gain"], abs_tol=1e-12):
        raise ValueError("Gain enregistré incohérent avec les scores de validation.")

    if f1 < quality["min_validation_f1"]:
        raise ValueError(f"F1 macro de validation {f1:.4f} sous le seuil {quality['min_validation_f1']}.")
    if gain < quality["min_gain"]:
        raise ValueError(f"Gain de validation {gain:.4f} sous le seuil {quality['min_gain']}.")


def _checked_model(folder: Path, metadata: dict) -> Path:
    path = folder / "model.joblib"
    if sha256_file(path) != metadata["model_sha256"]:
        raise ValueError(f"Empreinte du modèle incorrecte dans {folder.name}.")
    return path


def promote(root: Path, version: str) -> dict:
    version = validate_version(version)
    releases = root / "releases"
    destination = releases / version
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"La version {version} est déjà archivée.")

    candidate = root / "models" / "candidate"
    quality = load_params(root)["quality"]
    releases.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".promotion-", dir=releases) as temp:
        archive = Path(temp) / version
        archive.mkdir()
        for name in ARCHIVE_FILES:
            shutil.copyfile(candidate / name, archive / name)
        metadata = read_json(archive / "metadata.json")
        check_gate(metadata, quality)
        _checked_model(archive, metadata)
        read_json(archive / "reference.json")
        metadata.update(version=version, promoted_utc=utc_now())
        write_json(archive / "metadata.json", metadata)
        archive.rename(destination)
    return metadata


def _release_info(root: Path, version: str) -> tuple[Path, dict, dict]:
    folder = root / "releases" / validate_version(version)
    metadata = read_json(folder / "metadata.json")
    if metadata["version"] != version:
        raise ValueError("La version de l'archive ne correspond pas à ses métadonnées.")
    model_path = _checked_model(folder, metadata)
    return model_path, metadata, read_json(folder / "reference.json")


def load_release(root: Path, version: str):
    """Charger uniquement une archive locale de provenance maîtrisée."""
    model_path, metadata, reference = _release_info(root, version)
    return joblib.load(model_path), metadata, reference


def activate(root: Path, version: str) -> dict:
    _release_info(root, version)
    state = {"version": version, "activated_utc": utc_now()}
    write_json(root / "runtime" / "active.json", state)
    return state


def evaluate(root: Path, version: str) -> dict:
    """Évaluer une version et créer un seul rapport pour ce nom de version."""
    version = validate_version(version)
    report_path = root / "reports" / f"final_{version}.json"
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError(f"Le rapport de test de {version} existe déjà.")

    model_path, metadata, _ = _release_info(root, version)
    test_path = root / "data" / "processed" / "test.csv"
    digest = sha256_file(test_path)
    if digest != metadata["test_sha256"]:
        raise ValueError("Le SHA-256 du lot test diffère de celui enregistré à l'entraînement.")
    test = validate(read_data(test_path))
    model = joblib.load(model_path)
    metrics = classification_metrics(test[TARGET], model.predict(test[FEATURES]))
    report = {"version": version, "test_sha256": digest, "model_sha256": metadata["model_sha256"],
              "rows": len(test), "evaluated_utc": utc_now(), **metrics}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return report
