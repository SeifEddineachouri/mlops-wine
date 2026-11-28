"""Sélectionne un pipeline sur la validation et conserve les preuves de l'expérience."""

import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (
    CLASSES, FEATURES, ID, TARGET, environment_text, git_commit, load_params, read_json,
    sha256_file, source_sha256, utc_now, write_json,
)
from .data import check_new_rows, validate
from .metrics import classification_metrics


def build_logistic(c_value, seed=42, scale=True):
    """Construit la chaîne complète ajustée au sein de chaque pli."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler() if scale else "passthrough",
        LogisticRegression(C=c_value, max_iter=2000, random_state=seed),
    )


def _read_partition(root, name, expected_hash):
    path = root / "data" / "processed" / f"{name}.csv"
    if sha256_file(path) != expected_hash:
        raise ValueError(f"Empreinte de {name}.csv modifiée. Relancer prepare.")
    return validate(pd.read_csv(path, dtype={ID: "string"}))


def _reference(training):
    features = {}
    for name in FEATURES:
        values = training[name]
        features[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "missing_rate": float(values.isna().mean()),
        }
    return {"row_count": len(training), "features": features}


def _tracking(root):
    path = root / "mlflow.db"
    client = MlflowClient(tracking_uri=f"sqlite:///{path.as_posix()}")
    name = "wine-mlops"
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return client, experiment.experiment_id
    artifacts = root / "mlartifacts"
    artifacts.mkdir(exist_ok=True)
    artifact_location = "mlartifacts" if Path.cwd().resolve() == root else artifacts.as_uri()
    return client, client.create_experiment(name, artifact_location=artifact_location)


def _score_candidate(model, train_x, train_y, validation_x, validation_y, cv):
    scorer = make_scorer(f1_score, labels=CLASSES, average="macro", zero_division=0)
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = cross_val_score(
            model, train_x, train_y, cv=cv, scoring=scorer, error_score="raise",
        )
        model.fit(train_x, train_y)
    results = {
        "validation": classification_metrics(validation_y, model.predict(validation_x)),
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
        "cv_scores": scores.tolist(),
        "convergence_warnings": sum(issubclass(item.category, ConvergenceWarning) for item in caught),
        "fit_seconds": round(perf_counter() - started, 6),
    }
    classifier = model.steps[-1][1]
    if isinstance(classifier, LogisticRegression):
        results["final_fit_iterations"] = int(classifier.n_iter_.max())
    return results


def _publish_candidate(root, client, selected, model, metadata, reference):
    parent = root / "models"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / "candidate"
    with TemporaryDirectory(prefix=".candidate-", dir=parent) as scratch:
        scratch = Path(scratch)
        staged = scratch / "candidate"
        staged.mkdir()
        model_path = staged / "model.joblib"
        joblib.dump(model, model_path)
        metadata["model_sha256"] = sha256_file(model_path)
        write_json(staged / "metadata.json", metadata)
        write_json(staged / "reference.json", reference)
        (staged / "environment.txt").write_text(environment_text(), encoding="utf-8")
        client.log_artifacts(selected["run_id"], str(staged), artifact_path="candidate")
        previous = scratch / "previous"
        if final.exists():
            final.rename(previous)
        try:
            staged.rename(final)
        except OSError:
            if previous.exists():
                previous.rename(final)
            raise


def train(root: Path):
    """Entraîne sur train, compare sur validation, et garde le test pour evaluate."""
    root = root.resolve()
    params = load_params(root)
    seed = params["seed"]
    setup = params["train"]
    folds = setup["cv_folds"]
    scale = setup["scale_logistic"]
    manifest = read_json(root / "reports" / "data_manifest.json")
    partitions = manifest["partitions"]
    raw_path = root / "data" / "raw" / "wine.csv"
    if sha256_file(raw_path) != manifest["data_sha256"]:
        raise ValueError("Empreinte de wine.csv modifiée. Relancer prepare.")
    training = _read_partition(root, "train", partitions["train"]["sha256"])
    validation = _read_partition(root, "validation", partitions["validation"]["sha256"])
    extra_path = root / "data" / "extra" / "labeled.csv"
    extra = validate(pd.read_csv(extra_path, dtype={ID: "string"}), allow_empty=True)
    if not extra.empty:
        history = validate(pd.read_csv(raw_path, dtype={ID: "string"}))
        check_new_rows(extra, history)
        training = pd.concat([training, extra], ignore_index=True)
    train_x, train_y = training[FEATURES], training[TARGET]
    validation_x, validation_y = validation[FEATURES], validation[TARGET]
    if train_y.value_counts().reindex(CLASSES, fill_value=0).min() < folds:
        raise ValueError(f"Chaque classe d'entraînement doit avoir au moins {folds} lignes.")

    dummy = DummyClassifier(strategy="most_frequent").fit(train_x, train_y)
    baseline = classification_metrics(validation_y, dummy.predict(validation_x))
    candidates = [
        (f"logistic_C{value:g}", build_logistic(value, seed, scale), {"C": value, "scaled": scale})
        for value in setup["c_values"]
    ]
    trees = setup["forest_trees"]
    candidates.append((
        "random_forest",
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(n_estimators=trees, random_state=seed),
        ),
        {"forest_trees": trees},
    ))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    tags = {
        "git_commit": git_commit(root),
        "source_sha256": source_sha256(root),
        "data_sha256": manifest["data_sha256"],
    }
    client, experiment_id = _tracking(root)
    scores = {}
    winner = None
    winner_model = None
    for name, model, settings in candidates:
        run = client.create_run(experiment_id, run_name=name, tags={**tags, "candidate": name})
        run_id = run.info.run_id
        try:
            for key, value in {"candidate": name, "seed": seed, "cv_folds": folds,
                               "extra_rows": len(extra), **settings}.items():
                client.log_param(run_id, key, value)
            result = _score_candidate(model, train_x, train_y, validation_x, validation_y, cv)
            result["gain"] = result["validation"]["f1_macro"] - baseline["f1_macro"]
            result["run_id"] = run_id
            result["settings"] = settings
            metrics = {
                "cv_f1_mean": result["cv_mean"], "cv_f1_std": result["cv_std"],
                "validation_accuracy": result["validation"]["accuracy"],
                "validation_f1_macro": result["validation"]["f1_macro"],
                "baseline_f1_macro": baseline["f1_macro"], "validation_gain": result["gain"],
                "convergence_warnings": result["convergence_warnings"],
                "fit_seconds": result["fit_seconds"],
            }
            if "final_fit_iterations" in result:
                metrics["final_fit_iterations"] = result["final_fit_iterations"]
            for key, value in metrics.items():
                client.log_metric(run_id, key, value)
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id)
        scores[name] = result
        if winner is None or result["validation"]["f1_macro"] > scores[winner]["validation"]["f1_macro"]:
            winner, winner_model = name, model

    selected = scores[winner]
    metadata = {
        **tags,
        "created_utc": utc_now(),
        "candidate": winner,
        "run_id": selected["run_id"],
        "validation": selected["validation"],
        "baseline": baseline,
        "gain": selected["gain"],
        "quality": params["quality"],
        "monitor": params["monitor"],
        "test_sha256": partitions["test"]["sha256"],
        "train_sha256": partitions["train"]["sha256"],
        "validation_sha256": partitions["validation"]["sha256"],
        "extra_sha256": sha256_file(extra_path),
        "training_rows": len(training),
        "extra_rows": len(extra),
        "features": FEATURES,
        "classes": CLASSES,
        "parameters": params,
    }
    client.set_tag(selected["run_id"], "selected", "true")
    _publish_candidate(root, client, selected, winner_model, metadata, _reference(training))
    report = {
        "selected_candidate": winner,
        "selection_rule": "Macro F1 de validation, premier candidat en cas d’égalité",
        "baseline": baseline,
        "candidates": scores,
        "validation_f1_macro": selected["validation"]["f1_macro"],
        "validation_gain": selected["gain"],
    }
    write_json(root / "reports" / "validation_metrics.json", report)
    return report
