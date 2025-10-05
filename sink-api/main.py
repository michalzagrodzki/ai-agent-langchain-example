from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


LOG_LEVEL = os.getenv("SINK_API_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("sink_api")


app = FastAPI(title="Sink API")


class Record(BaseModel):
    source_id: int | None = None
    title: str
    status: str


class RecordsPayload(BaseModel):
    records: list[Record] = Field(default_factory=list)
    prompt: str | None = None


class RecordsResponse(BaseModel):
    count: int
    records: list[Record]


DATABASE: list[Record] = []


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health endpoint for the sink service."""
    logger.info("Health check requested")
    return {"status": "ok"}


@app.get("/records", response_model=RecordsResponse)
def list_records() -> RecordsResponse:
    """Return all stored records."""
    logger.info("Listing records", extra={"count": len(DATABASE)})
    return RecordsResponse(count=len(DATABASE), records=DATABASE)


@app.post("/records", response_model=RecordsResponse, status_code=201)
def ingest_records(payload: RecordsPayload) -> RecordsResponse:
    """Store records sent by the orchestrator."""
    logger.info("Ingest request received", extra={"count": len(payload.records)})
    if not payload.records:
        logger.warning("Rejecting ingest due to missing records")
        raise HTTPException(status_code=400, detail="No records supplied")

    DATABASE.extend(payload.records)
    logger.info("Records ingested", extra={"stored": len(payload.records), "total": len(DATABASE)})
    return RecordsResponse(count=len(payload.records), records=payload.records)
