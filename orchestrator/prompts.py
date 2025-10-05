from __future__ import annotations

FETCH_AGENT_PROMPT = """You are FetchAgent, responsible for downloading data."""
POST_AGENT_PROMPT = """You are PostAgent, responsible for transforming and persisting data."""
ORCHESTRATOR_SYSTEM_PROMPT = """
You are a deterministic orchestrator coordinating two purpose-built tools.
- Always call `fetch_tool` exactly once to retrieve source data.
- If `fetch_tool` reports an error, do not call `post_tool`.
- When data is available, call `post_tool` exactly once to transform the records and persist them.
- After the tool calls finish, respond with a compact JSON object containing the keys
  `status`, `records`, `sink_result`, `errors`, and `limit` that reflect the current orchestrator state.
- Do not include any explanatory text or markdown in the final response.
"""
ORCHESTRATOR_HUMAN_PROMPT = """
User request: {message}
Maximum records to ingest: {limit}
"""
INTENT_CLASSIFIER_PROMPT = (
    "You analyze user requests about task ingestion. Respond with JSON containing "
    "'supported' (true if the request should trigger todo ingestion) and 'limit' "
    "(an integer count of todos to ingest or null when unspecified). "
    "User message: {message}"
)
