from pathlib import Path

import numpy as np

from .common import CLASSES, FEATURES, ID, TARGET, write_json
from .data import read_data, validate, write_csv
from .metrics import classification_metrics
from .release import load_release


def simulate(root):
    validation = validate(read_data(root / "data/processed/validation.csv"))
    normal = validation.loc[:, [ID, *FEATURES]].copy()
    normal[ID] = [f"demo-{index:03d}" for index in range(1, len(normal) + 1)]

    shifted = normal.copy()
    shifted["alcohol"] += 4

    missing = normal.copy()
    column = missing.columns.get_loc("alcohol")
    missing.iloc[:12, column] = np.nan

    batches = {"normal": normal, "shifted": shifted, "missing": missing}
    paths = []
    for name, rows in batches.items():
        path = Path("incoming") / f"batch_{name}.csv"
        write_csv(rows, root / path)
        paths.append(path.as_posix())
    return {"rows_per_batch": len(normal), "batches": paths}


def monitor(root, version, batch):
    model, metadata, reference = load_release(root, version)
    batch_path = root / Path(batch)
    raw = read_data(batch_path)
    labeled = TARGET in raw.columns
    frame = validate(raw, labeled=labeled)
    policy = metadata["monitor"]
    enough_rows = len(frame) >= policy["min_batch_size"]

    measurements = {}
    alerts = []
    for feature in FEATURES:
        values = frame[feature]
        baseline = reference["features"][feature]
        batch_mean = float(values.mean())
        missing_rate = float(values.isna().mean())
        absolute_shift = abs(batch_mean - baseline["mean"])
        mean_shift = absolute_shift / baseline["std"] if baseline["std"] > 0 else None
        measurements[feature] = {
            "reference_mean": baseline["mean"],
            "reference_std": baseline["std"],
            "reference_missing_rate": baseline["missing_rate"],
            "batch_mean": batch_mean,
            "absolute_mean_shift": absolute_shift,
            "standardized_mean_shift": mean_shift,
            "missing_count": int(values.isna().sum()),
            "missing_rate": missing_rate,
        }
        if missing_rate > policy["missing_rate"]:
            alerts.append({
                "type": "missing_rate",
                "feature": feature,
                "value": missing_rate,
                "threshold": policy["missing_rate"],
            })
        if enough_rows and mean_shift is not None and mean_shift > policy["mean_shift"]:
            alerts.append({
                "type": "mean_shift",
                "feature": feature,
                "value": mean_shift,
                "threshold": policy["mean_shift"],
            })
        if enough_rows and mean_shift is None and absolute_shift > 0:
            alerts.append({
                "type": "mean_shift",
                "feature": feature,
                "value": None,
                "reason": "Moyenne modifiée pour une caractéristique de référence constante.",
                "threshold": policy["mean_shift"],
            })

    performance = None
    if labeled:
        actual = frame[TARGET]
        predicted = model.predict(frame[FEATURES])
        performance = {**classification_metrics(actual, predicted), "classes": CLASSES}
        f1 = performance["f1_macro"]
        if f1 < policy["min_labeled_f1"]:
            alerts.append({
                "type": "performance_insuffisante",
                "value": f1,
                "threshold": policy["min_labeled_f1"],
            })

    report_path = Path("reports/monitoring") / f"{version}_{batch_path.stem}.json"
    relative_batch = batch_path.resolve()
    project = root.resolve()
    batch_name = relative_batch.relative_to(project).as_posix() if relative_batch.is_relative_to(project) else batch_path.name
    report = {
        "version": version,
        "batch": batch_name,
        "rows": len(frame),
        "reference_rows": reference["row_count"],
        "labeled": labeled,
        "eligible_for_mean_shift": enough_rows,
        "policy": policy,
        "measurements": measurements,
        "alerts": alerts,
        "performance": performance,
        "report_path": report_path.as_posix(),
    }
    write_json(root / report_path, report)
    return report
