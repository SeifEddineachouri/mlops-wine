from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from .common import CLASSES, FEATURES, ID, TARGET, load_params, sha256_file, write_json


def validate(frame, *, labeled=True, allow_empty=False):
    columns = [ID, *FEATURES, *([TARGET] if labeled else [])]
    if len(frame.columns) != len(columns) or set(frame.columns) != set(columns):
        missing = sorted(set(columns) - set(frame.columns))
        unexpected = sorted(set(frame.columns) - set(columns))
        raise ValueError(f"Colonnes invalides. Absentes : {missing}. En trop : {unexpected}.")

    result = frame.loc[:, columns].copy()
    if result.empty:
        if labeled and allow_empty:
            return result
        raise ValueError("Le lot est vide.")

    identifiers = result[ID].astype("string").str.strip()
    if identifiers.isna().any() or identifiers.eq("").any():
        raise ValueError(f"Chaque {ID} doit être renseigné.")
    if not identifiers.is_unique:
        raise ValueError(f"Les {ID} doivent être uniques.")
    result[ID] = identifiers

    for feature in FEATURES:
        try:
            values = pd.to_numeric(result[feature], errors="raise")
            if np.iscomplexobj(values):
                raise ValueError("Une mesure doit être réelle.")
            values = values.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{feature} doit contenir des mesures numériques.") from exc
        present = values.dropna()
        if present.empty:
            raise ValueError(f"La colonne {feature} est entièrement manquante.")
        if not np.isfinite(present).all() or (present < 0).any():
            raise ValueError(f"Les mesures de {feature} doivent être finies et positives ou nulles.")
        result[feature] = values

    if labeled:
        try:
            targets = pd.to_numeric(result[TARGET], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Les classes permises sont {CLASSES}.") from exc
        if not targets.isin(CLASSES).all():
            raise ValueError(f"Les classes permises sont {CLASSES}.")
        result[TARGET] = targets.astype(int)
    return result


def read_data(path):
    return pd.read_csv(path, dtype={ID: "string"})


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)

    try:
        frame.to_csv(temporary, index=False, lineterminator="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ingest(root):
    raw_path = root / "data/raw/wine.csv"
    extra_path = root / "data/extra/labeled.csv"
    if raw_path.exists():
        raise FileExistsError(f"Le fichier {raw_path} existe déjà.")

    dataset = load_wine(as_frame=True)
    frame = dataset.frame.copy()
    frame.insert(0, ID, [f"wine-{index:03d}" for index in range(1, len(frame) + 1)])
    frame = validate(frame)

    if not extra_path.exists():
        write_csv(frame.iloc[:0], extra_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_path, index=False, lineterminator="\n", mode="x")
    return {"rows": len(frame), "columns": len(frame.columns), "data_sha256": sha256_file(raw_path)}


def prepare(root):
    params = load_params(root)
    seed = params["seed"]
    test_fraction = params["split"]["test"]
    validation_fraction = params["split"]["validation"]
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError("Les fractions de validation et de test doivent être positives et totaliser moins de 1.")

    raw_path = root / "data/raw/wine.csv"
    frame = validate(read_data(raw_path))
    remaining, test = train_test_split(
        frame, test_size=test_fraction, random_state=seed, stratify=frame[TARGET]
    )
    train, validation = train_test_split(
        remaining,
        test_size=validation_fraction / (1 - test_fraction),
        random_state=seed,
        stratify=remaining[TARGET],
    )
    partitions = {"train": train, "validation": validation, "test": test}
    manifest = {
        "dataset": raw_path.relative_to(root).as_posix(),
        "data_sha256": sha256_file(raw_path),
        "rows": len(frame),
        "seed": seed,
        "partitions": {},
    }
    assignments = []
    for name, partition in partitions.items():
        path = root / "data/processed" / f"{name}.csv"
        write_csv(partition, path)
        manifest["partitions"][name] = {
            "path": path.relative_to(root).as_posix(),
            "rows": len(partition),
            "sha256": sha256_file(path),
            "class_counts": {
                str(label): int((partition[TARGET] == label).sum()) for label in CLASSES
            },
        }
        assignments.append(partition[[ID]].assign(partition=name))

    assignments_path = root / "data/processed/assignments.csv"
    write_csv(pd.concat(assignments, ignore_index=True), assignments_path)
    manifest["assignments_sha256"] = sha256_file(assignments_path)
    audit = pd.DataFrame(
        {
            "column": frame.columns,
            "dtype": frame.dtypes.astype(str).to_numpy(),
            "missing_count": frame.isna().sum().to_numpy(),
            "missing_rate": frame.isna().mean().to_numpy(),
            "distinct_count": frame.nunique().to_numpy(),
        }
    )
    write_csv(audit, root / "reports/data_audit.csv")
    write_json(root / "reports/data_manifest.json", manifest)
    return manifest


def check_new_rows(new, history):
    repeated_ids = sorted(set(new[ID]).intersection(history[ID]))
    if repeated_ids:
        raise ValueError(f"Identifiants déjà présents : {repeated_ids}.")
    if not new[ID].is_unique:
        raise ValueError("Identifiants répétés dans le lot ajouté.")

    combined = pd.concat([history[FEATURES], new[FEATURES]], ignore_index=True)
    repeats = combined.duplicated().iloc[len(history):].to_numpy()
    if repeats.any():
        repeated_rows = new.loc[repeats, ID].tolist()
        raise ValueError(f"Mesures identiques à une autre observation : {repeated_rows}.")


def extend(root, batch):
    batch_path = root / Path(batch)
    pool_path = root / "data/extra/labeled.csv"
    original = validate(read_data(root / "data/raw/wine.csv"))
    pool = validate(read_data(pool_path), allow_empty=True)
    new = validate(read_data(batch_path))
    history = pd.concat([original, pool], ignore_index=True) if not pool.empty else original
    check_new_rows(new, history)

    updated = pd.concat([pool, new], ignore_index=True) if not pool.empty else new
    write_csv(updated, pool_path)
    return {"added_rows": len(new), "extra_rows": len(updated), "data_sha256": sha256_file(pool_path)}
