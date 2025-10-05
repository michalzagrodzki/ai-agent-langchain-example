from __future__ import annotations

import logging
from os import getenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from orchestrator.graph import graph
from orchestrator.intent import prepare_state
from orchestrator.models import QueryRequest, QueryResponse

LOG_LEVEL = getenv("ORCHESTRATOR_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("orchestrator.app")


app = FastAPI(title="Agentic Orchestrator")


allowed_origins = getenv("CORS_ALLOW_ORIGINS", "*")
allow_credentials_env = getenv("CORS_ALLOW_CREDENTIALS", "false").lower()
allow_credentials = allow_credentials_env in {"1", "true", "yes"}

if allowed_origins == "*":
    cors_origins = ["*"]
else:
    cors_origins = [origin.strip() for origin in allowed_origins.split(",") if origin.strip()]

if not cors_origins:
    cors_origins = ["*"]

if cors_origins == ["*"] and allow_credentials:
    allow_credentials = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic readiness probe for container orchestration."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_orchestrator(payload: QueryRequest) -> QueryResponse:
    """Kick off the LangChain orchestration for a given request."""
    logger.info("Received query request", extra={"query_text": payload.message})
    try:
        state = prepare_state(payload.message)
        logger.info(
            "State prepared for query",
            extra={
                "limit": state.limit,
                "fetch_url": state.fetch_url,
                "sink_url": state.sink_url,
            },
        )
    except ValueError as exc:  # noqa: BLE001 - surface validation issues to client
        logger.warning("Invalid query payload", exc_info=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info("Starting orchestration run")
    result_state = graph.run(state)
    logger.info(
        "Orchestration finished",
        extra={
            "status": result_state.status,
            "records": len(result_state.transformed_records),
        },
    )

    if result_state.status == "error":
        logger.error("Orchestration completed with errors", extra={"errors": result_state.errors})
        raise HTTPException(status_code=502, detail=result_state.errors)

    return QueryResponse(
        status=result_state.status,
        records=result_state.transformed_records,
        sink_result=result_state.sink_result,
        errors=result_state.errors,
        limit=result_state.limit,
    )
