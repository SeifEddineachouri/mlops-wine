import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from wine_mlops.common import CLASSES, FEATURES, read_json
from wine_mlops.release import load_release


logger = logging.getLogger("uvicorn.error")
MAX_ROWS = 100
Measurement = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[dict[str, Measurement | None]] = Field(min_length=1, max_length=MAX_ROWS)

    @field_validator("rows")
    @classmethod
    def require_feature_keys(cls, rows):
        expected = set(FEATURES)
        for index, row in enumerate(rows, start=1):
            missing = expected - row.keys()
            extra = row.keys() - expected
            if missing or extra:
                raise ValueError(f"Ligne {index}, clés manquantes {sorted(missing)}, supplémentaires {sorted(extra)}.")
        return rows


def create_app(root: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        project = Path.cwd() if root is None else Path(root)
        version = os.environ.get("MODEL_VERSION")
        if version is None:
            version = read_json(project / "runtime" / "active.json")["version"]
        model, _, _ = load_release(project, version)
        if list(model.classes_) != CLASSES:
            raise ValueError("Les classes de la version sont incompatibles avec le contrat de l'API.")
        app.state.model = model
        app.state.model_version = version
        yield

    app = FastAPI(title="Classification Wine", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.model_version}

    @app.get("/schema")
    def schema():
        return {"features": FEATURES, "classes": CLASSES, "max_rows": MAX_ROWS}

    @app.post("/predict")
    def predict(payload: PredictionRequest):
        start = perf_counter()
        frame = pd.DataFrame(payload.rows, columns=FEATURES, dtype=float)
        probabilities = app.state.model.predict_proba(frame)
        classes = app.state.model.classes_
        version = app.state.model_version
        predictions = classes[np.argmax(probabilities, axis=1)].tolist()
        logger.info("Prediction version=%s observations=%d latency_ms=%.2f",
                    version, len(frame), (perf_counter() - start) * 1000)
        return {"model_version": version, "classes": classes.tolist(), "predictions": predictions,
                "probabilities": probabilities.tolist()}

    return app


app = create_app()
