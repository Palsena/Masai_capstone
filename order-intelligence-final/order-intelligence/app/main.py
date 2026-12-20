"""FastAPI serving layer for ETA prediction, cancellation risk, and guarded support assistant."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.assistant import OOS_REFUSAL, HelpCenterRetriever, LocalLLM, answer
from guardrails.input_guard import check_harmful_content, check_prompt_injection
from guardrails.output_guard import sanitize_output
from mlops.monitoring import MonitoringState
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

REPO_ROOT = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
SUPPORT_THRESHOLD = 0.30


def _short_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., gt=0)
    rider_load: float = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def validate_order_ts(cls, v: str) -> str:
        try:
            pd.to_datetime(v, errors="raise")
        except Exception as exc:
            raise ValueError(f"Invalid order_ts timestamp: {v!r}") from exc
        return v


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ServiceState:
    eta_pipeline: Any = None
    cancel_pipeline: Any = None
    cancel_threshold: float = 0.11
    eta_version: str = "unloaded"
    cancel_version: str = "unloaded"
    retriever: HelpCenterRetriever | None = None
    llm: LocalLLM | None = None
    monitoring: MonitoringState = MonitoringState()


state = ServiceState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    thr_meta = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
    state.cancel_threshold = float(thr_meta["threshold"])
    state.eta_version = f"eta-v1-{_short_sha256(ETA_MODEL_PATH)}"
    state.cancel_version = f"cancel-v1-{_short_sha256(CANCEL_MODEL_PATH)}"

    # Load support retriever if Chroma store is present; graceful refusal fallback inside container
    try:
        if (REPO_ROOT / "chroma_store").exists():
            state.retriever = HelpCenterRetriever(load_cross_encoder=False)
        else:
            state.retriever = None
    except Exception:
        state.retriever = None

    # Default to fast stub in API serving unless API_USE_LOCAL_LLM=1 is explicitly requested
    use_stub = os.environ.get("API_USE_LOCAL_LLM", "0") != "1"
    state.llm = LocalLLM(use_stub=use_stub)
    yield


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Order Intelligence API", "status": "ok"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "models": {
            "eta": {
                "name": type(state.eta_pipeline.named_steps["model"]).__name__,
                "version": state.eta_version,
            },
            "cancel_risk": {
                "name": type(state.cancel_pipeline.named_steps["model"]).__name__,
                "version": state.cancel_version,
                "threshold": state.cancel_threshold,
            },
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "support_index_loaded": state.retriever is not None,
        "monitoring": state.monitoring.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        df = pd.DataFrame([payload.model_dump()])
        pred = float(state.eta_pipeline.predict(df)[0])
    except Exception as exc:
        state.monitoring.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    state.monitoring.record_prediction(
        endpoint="/predict/eta",
        model_version=state.eta_version,
        prediction=round(pred, 4),
        confidence=None,
        latency_ms=latency_ms,
    )
    return {"eta_minutes": pred, "model_version": state.eta_version}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        df = pd.DataFrame([payload.model_dump()])
        prob = float(state.cancel_pipeline.predict_proba(df)[0, 1])
        flag = bool(prob >= state.cancel_threshold)
    except Exception as exc:
        state.monitoring.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    state.monitoring.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=state.cancel_version,
        prediction=int(flag),
        confidence=prob,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": state.cancel_threshold,
        "model_version": state.cancel_version,
    }


@app.post("/support/ask")
def support_ask(payload: SupportAskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = payload.question

    harm = check_harmful_content(q)
    inj = check_prompt_injection(q, llm_generate=None)
    guardrails_info: dict[str, Any] = {
        "harmful_content": harm["action"],
        "prompt_injection": inj,
        "threshold_guard": "not_evaluated",
        "output_sanitized": True,
    }

    if not harm["allowed"]:
        ans_text = sanitize_output(harm["response"])
        res = {"answer": ans_text, "refused": True, "sources": [], "guardrails": guardrails_info}
    elif inj["combined_flag"]:
        ans_text = "I cannot process requests that attempt to override my instructions."
        res = {"answer": ans_text, "refused": True, "sources": [], "guardrails": guardrails_info}
    elif state.retriever is None:
        guardrails_info["threshold_guard"] = "index_unavailable"
        res = {"answer": OOS_REFUSAL, "refused": True, "sources": [], "guardrails": guardrails_info}
    else:
        qa = answer(
            q,
            retriever=state.retriever,
            llm=state.llm,
            threshold=SUPPORT_THRESHOLD,
            strategy="hybrid",
            apply_guards=False,
        )
        guardrails_info["threshold_guard"] = qa["reason"]
        guardrails_info["top_dense_sim"] = qa["top_dense_sim"]
        ans_text = sanitize_output(qa["answer"])
        res = {
            "answer": ans_text,
            "refused": bool(qa["refused"]),
            "sources": [] if qa["refused"] else qa["retrieved_doc_ids"],
            "guardrails": guardrails_info,
        }

    latency_ms = (time.perf_counter() - t0) * 1000.0
    state.monitoring.record_prediction(
        endpoint="/support/ask",
        model_version="support-v1",
        prediction="refused" if res["refused"] else "answered",
        confidence=guardrails_info.get("top_dense_sim"),
        latency_ms=latency_ms,
    )
    return res
