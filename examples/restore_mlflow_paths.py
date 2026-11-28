"""Relocalise les artefacts du suivi MLflow après extraction de l’archive."""

import argparse
import re
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


def _local_artifact_path(uri):
    if not isinstance(uri, str) or not uri:
        raise ValueError("URI d’artefact manquante.")
    if uri.startswith("/") or re.match(r"^[A-Za-z]:[/\\]", uri):
        path = uri
    else:
        parsed = urlsplit(uri)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            raise ValueError("L’archive doit utiliser des artefacts sur un disque local.")
        path = unquote(parsed.path)
    path = path.replace("\\", "/")
    if re.match(r"^/+[A-Za-z]:/", path):
        path = path.lstrip("/")
    return PurePosixPath(path)


def _within(path, parent):
    resolved = path.resolve()
    if not resolved.is_relative_to(parent):
        raise ValueError(f"Chemin hors de l’archive d’artefacts: {path.name}")
    return resolved


def restore_paths(root):
    root = Path(root).resolve()
    artifacts = _within(root / "mlartifacts", root)
    if not artifacts.is_dir():
        raise FileNotFoundError("Dossier mlartifacts introuvable dans l’archive.")
    database_path = _within(root / "mlflow.db", root)
    if not database_path.is_file():
        raise FileNotFoundError("Base mlflow.db introuvable dans l’archive.")

    with closing(sqlite3.connect(f"{database_path.as_uri()}?mode=rw", uri=True)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        experiment = database.execute(
            "SELECT experiment_id, artifact_location FROM experiments WHERE name = ?",
            ("wine-mlops",),
        ).fetchone()
        if experiment is None:
            raise ValueError("L’expérience wine-mlops est absente de cette base.")
        experiment_id, old_uri = experiment
        previous = _local_artifact_path(old_uri)
        if previous.name != "mlartifacts" or ".." in previous.parts:
            raise ValueError("L’emplacement d’origine des artefacts est inattendu.")

        runs = database.execute(
            """SELECT runs.run_uuid, runs.artifact_uri, tags.value
               FROM runs LEFT JOIN tags
                 ON tags.run_uuid = runs.run_uuid AND tags.key = 'selected'
               WHERE runs.experiment_id = ?""",
            (experiment_id,),
        ).fetchall()
        updates = []
        for run_id, uri, selected in runs:
            if not re.fullmatch(r"[0-9a-f]{32}", run_id):
                raise ValueError("Identifiant d’exécution MLflow invalide.")
            relative = PurePosixPath(run_id, "artifacts")
            if _local_artifact_path(uri) != previous / relative:
                raise ValueError(f"Emplacement d’origine inattendu pour l’exécution {run_id}.")
            destination = _within(artifacts / run_id / "artifacts", artifacts)
            if selected == "true":
                for name in ("model.joblib", "metadata.json", "reference.json", "environment.txt"):
                    if not _within(destination / "candidate" / name, artifacts).is_file():
                        raise FileNotFoundError(f"Artefact {name} absent pour {run_id}.")
            updates.append((destination.as_uri(), run_id, experiment_id))

        database.execute(
            "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
            (artifacts.as_uri(), experiment_id),
        )
        database.executemany(
            "UPDATE runs SET artifact_uri = ? WHERE run_uuid = ? AND experiment_id = ?",
            updates,
        )
        return len(updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    options = parser.parse_args()
    try:
        count = restore_paths(options.root)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Restauration MLflow impossible: {error}\n")
    print(f"Chemins MLflow mis à jour pour wine-mlops ({count} exécutions).")


if __name__ == "__main__":
    main()
