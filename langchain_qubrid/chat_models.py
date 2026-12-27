"""Qubrid AI chat models."""

from __future__ import annotations

from typing import Any, Literal

import openai
from langchain_core.language_models import LangSmithParams, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_API_BASE = "https://api.qubrid.com/v1"

# With output_version="v1", LangChain numbers streamed thinking and text blocks from
# 0 and joins blocks that share a number. Tool calls also start at 0, so they are
# moved out of the way, or a tool call would be joined to the thinking before it.
_TOOL_CALL_INDEX_OFFSET = 10_000


class ChatQubrid(BaseChatOpenAI):
    """Chat models served by Qubrid AI.

    Setup:
        Install the package and set your API key, created at
        https://app.qubrid.com.

        ```bash
        pip install -U langchain-qubrid
        export QUBRID_API_KEY="your-qubrid-api-key"
        ```

    Instantiate:
        ```python
        from langchain_qubrid import ChatQubrid

        model = ChatQubrid(model="openai/gpt-oss-120b", max_tokens=2000)
        ```

    Invoke:
        ```python
        model.invoke("Say hello in five words").text
        ```

    Models that think before they answer return that text in
    `additional_kwargs["reasoning_content"]` and as `reasoning` content blocks.
    Thinking counts toward `max_tokens`, so leave room for both.
    """

    model_name: str = Field(alias="model")
    """Model ID, from https://www.qubrid.com/models."""

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("QUBRID_API_KEY", default=None),
    )
    """Qubrid API key. Read from `QUBRID_API_KEY` if not given."""

    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("QUBRID_API_BASE", default=DEFAULT_API_BASE),
    )
    """API address. Read from `QUBRID_API_BASE` if not given."""

    stream_usage: bool | None = True
    """Whether a streamed reply ends with its token counts."""

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        return "chat-qubrid"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map constructor arguments to the names of their secrets."""
        return {"api_key": "QUBRID_API_KEY"}

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "qubrid"
        return params

    @model_validator(mode="after")
    def validate_environment(self) -> ChatQubrid:
        """Check the API key and create the clients."""
        key = self.api_key.get_secret_value() if self.api_key else ""
        if not key:
            msg = (
                "No Qubrid API key. Set QUBRID_API_KEY or pass api_key. "
                "Create a key at https://app.qubrid.com."
            )
            raise ValueError(msg)
        params: dict[str, Any] = {
            "api_key": key,
            "base_url": self.api_base,
            "timeout": self.request_timeout,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            params["max_retries"] = self.max_retries
        if not self.client:
            self.root_client = openai.OpenAI(**params, http_client=self.http_client)
            self.client = self.root_client.chat.completions
        if not self.async_client:
            self.root_async_client = openai.AsyncOpenAI(
                **params, http_client=self.http_async_client
            )
            self.async_client = self.root_async_client.chat.completions
        return self

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Build the request, sending earlier thinking back with tool calls.

        Some models need the thinking that led to a tool call when they get the
        tool's result, and the OpenAI message format has no place for it.
        """
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for message, sent in zip(messages, payload["messages"], strict=True):
            if isinstance(message, AIMessage) and message.tool_calls:
                thinking = message.additional_kwargs.get("reasoning_content")
                if thinking:
                    sent["reasoning_content"] = thinking
        return payload

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        body = response if isinstance(response, dict) else response.model_dump()
        choices = body.get("choices") or []
        for generation, choice in zip(result.generations, choices, strict=False):
            message = generation.message
            message.response_metadata["model_provider"] = "qubrid"
            thinking = (choice.get("message") or {}).get("reasoning_content")
            if thinking and isinstance(message, AIMessage):
                message.additional_kwargs["reasoning_content"] = thinking
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices")
        if generation and choices and isinstance(generation.message, AIMessageChunk):
            message = generation.message
            message.response_metadata = {
                **message.response_metadata,
                "model_provider": "qubrid",
            }
            thinking = (choices[0].get("delta") or {}).get("reasoning_content")
            if thinking:
                message.additional_kwargs["reasoning_content"] = thinking
            if self.output_version == "v1":
                for call in message.tool_call_chunks:
                    if call["index"] is not None:
                        call["index"] += _TOOL_CALL_INDEX_OFFSET
        return generation

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel] | type | None = None,
        *,
        method: Literal[
            "function_calling", "json_mode", "json_schema"
        ] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        """Return a model whose replies match `schema`.

        Args:
            schema: A Pydantic class, `TypedDict`, JSON Schema, or tool schema.
            method: How to ask for it. `function_calling` works with every model
                that can call tools. `json_schema` and `json_mode` depend on the
                model.
            include_raw: Also return the raw reply and any parsing error.
            strict: Ask for strict schema checks, where the model has them.
            **kwargs: Passed on to the parent method.

        """
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )
