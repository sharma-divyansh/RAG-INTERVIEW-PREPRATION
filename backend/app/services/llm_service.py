
"""Modular LLM service supporting Groq and Hugging Face providers.

* Provider and model are selected through environment settings.
* Retries with backoff on rate limits, server errors and timeouts.
* Supports asynchronous invocation, streaming and structured JSON output.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import threading
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.errors import (
    LLMConfigError,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMUnavailableError,
)
from app.utils.jsonparse import extract_json

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

RETRYABLE = {408, 425, 429, 500, 502, 503, 504}

_STATUS_RE = re.compile(
    r"\b([45]\d\d)\s+(?:Client|Server)\s+Error|status(?:\s+code)?[:=\s]+([45]\d\d)",
    re.I,
)


def msgs(system: str, user: str) -> list[BaseMessage]:
    return [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]


def _status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 400 <= value < 600:
            return value

    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)

    if isinstance(value, int):
        return value

    match = _STATUS_RE.search(str(exc)[:400])

    return int(match.group(1) or match.group(2)) if match else None


def _is_retryable(exc: BaseException, code: int | None) -> bool:
    if code is not None:
        return code in RETRYABLE

    name = type(exc).__name__.lower()

    return any(
        term in name
        for term in ("timeout", "connect", "readerror", "remoteprotocol")
    ) or isinstance(exc, (asyncio.TimeoutError, ConnectionError))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )

    return str(content or "")


def _to_error(exc: BaseException, code: int | None) -> LLMError:
    if code in (401, 403):
        return LLMConfigError(
            "The LLM provider rejected the API key or request. "
            "Check your provider credentials and permissions."
        )

    if code == 404 or (
        code == 400 and "not supported" in str(exc).lower()
    ):
        return LLMConfigError(
            "The selected model is unavailable from the configured provider. "
            "Check LLM_PROVIDER and LLM_MODEL_ID."
        )

    if code == 429:
        return LLMRateLimitError(
            "The LLM provider is rate limiting requests. Please retry shortly."
        )

    return LLMUnavailableError(
        "The LLM is temporarily unavailable. Please retry."
    )


class LLMService:
    def __init__(
        self,
        settings: Settings | None = None,
        model: Any = None,
    ):
        self.settings = settings or get_settings()
        self._model = model
        self._lock = threading.Lock()

    @property
    def model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._build()

        return self._model

    def _build(self) -> Any:
        settings = self.settings
        provider = settings.llm_provider.strip().lower()

        if provider == "groq":
            if not settings.groq_api_key:
                raise LLMConfigError(
                    "GROQ_API_KEY is not configured. "
                    "Please check your root .env file."
                )

            from langchain_groq import ChatGroq

            return ChatGroq(
                model=settings.llm_model_id,
                api_key=settings.groq_api_key,
                temperature=max(settings.llm_temperature, 0.01),
                max_tokens=settings.llm_max_new_tokens,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )

        if provider == "huggingface":
            if not settings.hf_token:
                raise LLMConfigError(
                    "HF_TOKEN is not configured. "
                    "Please check your root .env file."
                )

            from langchain_huggingface import (
                ChatHuggingFace,
                HuggingFaceEndpoint,
            )

            kwargs: dict[str, Any] = {
                "repo_id": settings.llm_model_id,
                "task": "conversational",
                "huggingfacehub_api_token": settings.hf_token,
                "max_new_tokens": settings.llm_max_new_tokens,
                "temperature": max(settings.llm_temperature, 0.01),
                "timeout": settings.llm_timeout_seconds,
            }

            if settings.hf_provider:
                kwargs["provider"] = settings.hf_provider

            return ChatHuggingFace(
                llm=HuggingFaceEndpoint(**kwargs)
            )

        raise LLMConfigError(
            f"Unsupported LLM_PROVIDER: {provider}. "
            "Use 'groq' or 'huggingface'."
        )

    # ---------------------------------------------------------------
    # Standard text generation
    # ---------------------------------------------------------------
    async def ainvoke_text(
        self,
        messages: list[BaseMessage],
    ) -> str:
        attempts = self.settings.llm_max_retries + 1

        for attempt in range(attempts):
            try:
                response = await self.model.ainvoke(messages)
                return _text(response.content)

            except LLMError:
                raise

            except Exception as exc:
                code = _status(exc)

                if (
                    attempt + 1 >= attempts
                    or not _is_retryable(exc, code)
                ):
                    log.warning(
                        "LLM call failed (%s): %s",
                        code,
                        exc,
                    )
                    raise _to_error(exc, code) from exc

                await asyncio.sleep(
                    min(2**attempt, 8) + random.random() * 0.3
                )

        raise LLMUnavailableError()  # pragma: no cover

    # ---------------------------------------------------------------
    # Streaming text generation
    # ---------------------------------------------------------------
    async def astream_text(
        self,
        messages: list[BaseMessage],
    ) -> AsyncIterator[str]:
        attempts = self.settings.llm_max_retries + 1

        for attempt in range(attempts):
            started = False

            try:
                async for chunk in self.model.astream(messages):
                    piece = _text(chunk.content)

                    if piece:
                        started = True
                        yield piece

                return

            except LLMError:
                raise

            except Exception as exc:
                code = _status(exc)

                # Never retry after emitting tokens, to avoid duplicate output.
                if (
                    started
                    or attempt + 1 >= attempts
                    or not _is_retryable(exc, code)
                ):
                    log.warning(
                        "LLM stream failed (%s): %s",
                        code,
                        exc,
                    )
                    raise _to_error(exc, code) from exc

                await asyncio.sleep(
                    min(2**attempt, 8) + random.random() * 0.3
                )

    # ---------------------------------------------------------------
    # Structured JSON generation
    # ---------------------------------------------------------------
    async def ajson(
        self,
        system: str,
        user: str,
        schema: type[T],
    ) -> T:
        instructions = (
            "\n\nRespond with ONLY one JSON object "
            "(no prose, no markdown fences) matching this JSON schema:\n"
            + json.dumps(schema.model_json_schema())
        )

        messages = msgs(system + instructions, user)
        last_error = ""

        for attempt in range(2):
            raw = await self.ainvoke_text(messages)

            try:
                return schema.model_validate(extract_json(raw))

            except (ValueError, ValidationError) as exc:
                last_error = str(exc)[:300]

                messages = messages + [
                    AIMessage(content=raw[:3000]),
                    HumanMessage(
                        content=(
                            f"That was not valid for the schema ({last_error}). "
                            "Reply again with ONLY the corrected JSON object."
                        )
                    ),
                ]

        raise LLMOutputError(
            f"Model returned invalid structured output: {last_error}"
        )
