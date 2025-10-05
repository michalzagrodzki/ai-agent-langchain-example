from __future__ import annotations

import json
import logging
import os
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import Tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate

from orchestrator import prompts, tools
from orchestrator.models import OrchestratorState


logger = logging.getLogger("orchestrator.graph")


class _DeterministicToolLLM(BaseChatModel):
    """Synthetic chat model that deterministically drives tool execution."""

    def __init__(self, state: OrchestratorState) -> None:
        super().__init__()
        self._state = state
        self._step = 0

    @property
    def _llm_type(self) -> str:
        return "deterministic_tool_llm"

    def _generate(
        self,
        messages: list[Any],  # noqa: D401 - signature required by base class
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._next_message()
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages=messages, stop=stop, run_manager=run_manager, **kwargs)

    def _next_message(self) -> AIMessage:
        if self._step == 0:
            self._step = 1
            logger.info("LLM requesting fetch_tool execution")
            return AIMessage(
                content="",
                tool_calls=[{"name": "fetch_tool", "args": {}, "id": "fetch_tool_call"}],
            )

        if self._step == 1:
            if self._state.status == "error":
                logger.info("LLM emitting final state after fetch error")
                self._step = 3
                return AIMessage(content=self._render_state())
            self._step = 2
            logger.info("LLM requesting post_tool execution")
            return AIMessage(
                content="",
                tool_calls=[{"name": "post_tool", "args": {}, "id": "post_tool_call"}],
            )

        logger.info("LLM emitting final orchestrator state")
        self._step = 3
        return AIMessage(content=self._render_state())

    def _render_state(self) -> str:
        payload = {
            "status": self._state.status,
            "records": self._state.transformed_records,
            "sink_result": self._state.sink_result,
            "errors": self._state.errors,
            "limit": self._state.limit,
        }
        return json.dumps(payload)


class _Toolset:
    """Wraps business logic so LangChain tools can mutate orchestrator state."""

    def __init__(self, state: OrchestratorState) -> None:
        self.state = state

    def fetch_tool(self, _: str = "") -> str:
        logger.info("FetchAgent started")
        self.state.status = "fetching"
        fetch_url = self.state.fetch_url or os.getenv("FETCH_URL")
        if not fetch_url:
            return self._record_error("FETCH_URL environment variable is not set")

        logger.info("FetchAgent requesting source", extra={"url": fetch_url})
        try:
            fetched_data = tools.fetch_from_source(fetch_url)
        except Exception as exc:  # noqa: BLE001 - surface to orchestrator client
            logger.exception("FetchAgent request failed")
            return self._record_error(f"FetchAgent failed: {exc}")

        self.state.fetched_data = fetched_data
        self.state.status = "fetched"
        logger.info("FetchAgent completed", extra={"items": len(fetched_data)})
        return f"FetchAgent retrieved {len(fetched_data)} items"

    def post_tool(self, _: str = "") -> str:
        if self.state.status == "error":
            logger.warning("PostAgent skipped due to prior error")
            return "PostAgent skipped due to prior error"

        fetched_data = self.state.fetched_data
        if not fetched_data:
            return self._record_error("FetchAgent did not supply data")

        limit = self.state.limit or 5
        logger.info("PostAgent transforming records", extra={"limit": limit})
        transformed_records = [
            {
                "source_id": item.get("id"),
                "title": item.get("title"),
                "status": "done" if item.get("completed") else "inbox",
            }
            for item in fetched_data[:limit]
            if isinstance(item, dict)
        ]

        if not transformed_records:
            return self._record_error("No valid records found in fetched data")

        sink_url = self.state.sink_url or os.getenv("SINK_URL")
        if not sink_url:
            return self._record_error("SINK_URL environment variable is not set")

        payload = {
            "records": transformed_records,
            "prompt": prompts.POST_AGENT_PROMPT,
        }

        logger.info(
            "PostAgent posting to sink",
            extra={"url": sink_url, "records": len(transformed_records)},
        )
        self.state.transformed_records = transformed_records
        try:
            sink_response = tools.post_to_sink(sink_url, payload)
        except Exception as exc:  # noqa: BLE001 - propagate context back to caller
            logger.exception("PostAgent request failed")
            return self._record_error(f"PostAgent failed: {exc}")

        self.state.sink_result = sink_response
        self.state.status = "completed"
        logger.info("PostAgent completed", extra={"sink_keys": list(sink_response.keys())})
        return "PostAgent stored transformed records"

    def _record_error(self, message: str) -> str:
        self.state.status = "error"
        self.state.errors.append(message)
        logger.error("Orchestrator error", extra={"error_message": message})
        return message


class OrchestratorAgent:
    """LangChain agent wrapper orchestrating FetchAgent and PostAgent tools."""

    def __init__(self) -> None:
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", prompts.ORCHESTRATOR_SYSTEM_PROMPT),
                ("human", prompts.ORCHESTRATOR_HUMAN_PROMPT),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )

    def run(self, state: OrchestratorState | dict[str, Any]) -> OrchestratorState:
        orchestrator_state = self._ensure_state(state)
        logger.info(
            "Agent invocation started",
            extra={"status": orchestrator_state.status, "limit": orchestrator_state.limit},
        )

        toolset = _Toolset(orchestrator_state)
        tools_array = self._build_tools(toolset)
        llm = _DeterministicToolLLM(orchestrator_state)
        agent = create_tool_calling_agent(llm=llm, tools=tools_array, prompt=self._prompt)
        executor = AgentExecutor(agent=agent, tools=tools_array, verbose=False)

        executor.invoke(
            {
                "message": orchestrator_state.message,
                "limit": orchestrator_state.limit,
            }
        )

        logger.info(
            "Agent invocation completed",
            extra={
                "status": orchestrator_state.status,
                "records": len(orchestrator_state.transformed_records),
            },
        )
        return orchestrator_state

    def _ensure_state(self, state: OrchestratorState | dict[str, Any]) -> OrchestratorState:
        if isinstance(state, OrchestratorState):
            return state
        if not isinstance(state, dict):
            message = f"Unsupported state payload type: {type(state)!r}"
            logger.error(message)
            raise TypeError(message)
        return OrchestratorState(**state)

    def _build_tools(self, toolset: _Toolset) -> list[Tool]:
        fetch_tool = Tool(
            name="fetch_tool",
            func=toolset.fetch_tool,
            description="Retrieve todos from the configured source API.",
        )
        post_tool = Tool(
            name="post_tool",
            func=toolset.post_tool,
            description="Transform the fetched todos and persist them to the sink API.",
        )
        return [fetch_tool, post_tool]


graph = OrchestratorAgent()
