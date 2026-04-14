from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator, Literal, TypeVar
import math
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.services.model_config import AIProvider, get_provider_label
from app.services.pricing import GenerationTokenUsage, normalize_generation_usage
from app.utils.format_message import format_user_message

load_dotenv()

ReasoningEffort = Literal["low", "medium", "high"]
StructuredOutputModel = TypeVar("StructuredOutputModel", bound=BaseModel)


class OpenAIService:
    def __init__(self):
        self.default_openai_api_key = os.getenv("OPENAI_API_KEY")
        self.default_openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        self.default_lmstudio_api_key = os.getenv("LMSTUDIO_API_KEY")

    def _resolve_api_key(
        self,
        provider: AIProvider,
        override_api_key: str | None = None,
    ) -> str:
        default_api_key = (
            self.default_openrouter_api_key
            if provider == "openrouter"
            else self.default_lmstudio_api_key
            if provider == "lmstudio"
            else self.default_openai_api_key
        )
        api_key = (override_api_key or default_api_key or "").strip()
        if provider == "lmstudio":
            return api_key or "lm-studio"
        if not api_key:
            raise ValueError(
                f"Missing {get_provider_label(provider)} API key. Set "
                f"{'OPENROUTER_API_KEY' if provider == 'openrouter' else 'OPENAI_API_KEY'} "
                "or provide api_key in request."
            )
        return api_key

    @staticmethod
    def estimate_tokens(text: str) -> int:
        # Conservative local estimate used when we deliberately avoid billable count calls.
        return 0 if len(text) == 0 else math.ceil(len(text) / 3) + 32

    @staticmethod
    def _build_input(system_prompt: str, user_prompt: str) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _get_response_failure_message(response: object | None) -> str:
        error = getattr(response, "error", None)
        message = getattr(error, "message", None)
        if isinstance(message, str) and message.strip():
            return message

        incomplete_details = getattr(response, "incomplete_details", None)
        reason = getattr(incomplete_details, "reason", None)
        if isinstance(reason, str) and reason.strip():
            return f"OpenAI response incomplete: {reason}."

        return "OpenAI response did not complete successfully."

    @staticmethod
    def _is_recoverable_max_output_incomplete(
        response: object | None,
        *,
        has_visible_output: bool,
    ) -> bool:
        incomplete_details = getattr(response, "incomplete_details", None)
        reason = getattr(incomplete_details, "reason", None)
        return has_visible_output and reason == "max_output_tokens"

    @staticmethod
    def _create_client(provider: AIProvider, api_key: str) -> AsyncOpenAI:
        client_kwargs: dict = {
            "api_key": api_key,
            "max_retries": 0,
            "timeout": 600,
        }
        if provider == "openrouter":
            default_headers: dict[str, str] = {}
            site_url = os.getenv("OPENROUTER_SITE_URL", "").strip()
            app_name = os.getenv("OPENROUTER_APP_NAME", "").strip() or "GitDiagram"
            if site_url:
                default_headers["HTTP-Referer"] = site_url
            if app_name:
                default_headers["X-OpenRouter-Title"] = app_name

            client_kwargs["base_url"] = "https://openrouter.ai/api/v1"
            client_kwargs["default_headers"] = default_headers
        elif provider == "lmstudio":
            client_kwargs["base_url"] = (
                os.getenv("LMSTUDIO_BASE_URL", "").strip()
                or "http://127.0.0.1:1234/v1"
            )

        return AsyncOpenAI(**client_kwargs)

    @staticmethod
    def _uses_chat_completions_fallback(provider: AIProvider) -> bool:
        return provider == "lmstudio"

    @staticmethod
    def _extract_json_candidate(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            inner_lines = lines[1:-1] if len(lines) >= 2 else []
            stripped = "\n".join(inner_lines).strip()

        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            return stripped[first_brace : last_brace + 1].strip()
        return stripped

    @staticmethod
    def _build_lmstudio_schema_instruction(
        text_format: type[StructuredOutputModel], schema_name: str
    ) -> str:
        return "\n".join(
            [
                f'Return exactly one JSON object for schema "{schema_name}".',
                "The response must contain JSON only.",
                "Do not wrap the JSON in markdown fences.",
                "Do not add commentary before or after the JSON.",
                "Every required property must be present.",
                "When a nullable field does not apply, set it to null instead of omitting it.",
                "JSON Schema:",
                json.dumps(text_format.model_json_schema(), ensure_ascii=False, indent=2),
            ]
        )

    @staticmethod
    def _build_raw_output_preview(raw_text: str) -> str:
        normalized = " ".join(raw_text.strip().split())
        return normalized if len(normalized) <= 320 else f"{normalized[:317]}..."

    async def stream_completion(
        self,
        *,
        provider: AIProvider,
        model: str,
        system_prompt: str,
        data: dict[str, str | None],
        api_key: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[AsyncGenerator[str, None], asyncio.Future[GenerationTokenUsage | None]]:
        user_prompt = format_user_message(data)
        resolved_api_key = self._resolve_api_key(provider, api_key)

        if self._uses_chat_completions_fallback(provider):
            client = self._create_client(provider, resolved_api_key)
            stream = await client.chat.completions.create(
                model=model,
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_output_tokens,
                stream_options={"include_usage": True},
            )
            loop = asyncio.get_running_loop()
            usage_future: asyncio.Future[GenerationTokenUsage | None] = loop.create_future()

            async def text_stream() -> AsyncGenerator[str, None]:
                final_usage: GenerationTokenUsage | None = None
                try:
                    async for chunk in stream:
                        usage = getattr(chunk, "usage", None)
                        if usage is not None:
                            final_usage = normalize_generation_usage(usage)

                        choices = getattr(chunk, "choices", None) or []
                        if not choices:
                            continue
                        delta = getattr(choices[0].delta, "content", None)
                        if isinstance(delta, str) and delta:
                            yield delta

                    if not usage_future.done():
                        usage_future.set_result(final_usage)
                except Exception as exc:
                    if not usage_future.done():
                        usage_future.set_exception(exc)
                    raise
                finally:
                    if not usage_future.done():
                        usage_future.set_result(None)
                    await stream.close()
                    await client.close()

            return text_stream(), usage_future

        payload: dict = {
            "model": model,
            "stream": True,
            "input": self._build_input(system_prompt, user_prompt),
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        if max_output_tokens:
            payload["max_output_tokens"] = max_output_tokens

        client = self._create_client(provider, resolved_api_key)
        stream = await client.responses.create(**payload)
        loop = asyncio.get_running_loop()
        usage_future: asyncio.Future[GenerationTokenUsage | None] = loop.create_future()

        async def text_stream() -> AsyncGenerator[str, None]:
            response_id: str | None = None
            final_usage: GenerationTokenUsage | None = None
            has_visible_output = False
            try:
                async for event in stream:
                    response = getattr(event, "response", None)
                    event_response_id = getattr(response, "id", None)
                    if isinstance(event_response_id, str) and event_response_id:
                        response_id = event_response_id

                    if event.type == "response.output_text.delta":
                        delta = getattr(event, "delta", None)
                        if isinstance(delta, str) and delta:
                            has_visible_output = True
                            yield delta
                        continue

                    if event.type == "response.completed":
                        final_usage = normalize_generation_usage(
                            getattr(response, "usage", None)
                        )
                        continue

                    if event.type == "response.failed":
                        raise ValueError(self._get_response_failure_message(response))

                    if event.type == "response.incomplete":
                        if self._is_recoverable_max_output_incomplete(
                            response,
                            has_visible_output=has_visible_output,
                        ):
                            final_usage = (
                                normalize_generation_usage(
                                    getattr(response, "usage", None)
                                )
                                or final_usage
                            )
                            continue

                        raise ValueError(self._get_response_failure_message(response))

                    if event.type == "error":
                        message = getattr(event, "message", None) or "OpenAI stream failed."
                        raise ValueError(str(message))

                if final_usage is None and response_id:
                    try:
                        response = await client.responses.retrieve(response_id)
                        final_usage = normalize_generation_usage(
                            getattr(response, "usage", None)
                        )
                    except Exception:
                        final_usage = None

                if not usage_future.done():
                    usage_future.set_result(final_usage)
            except Exception as exc:
                if not usage_future.done():
                    usage_future.set_exception(exc)
                raise
            finally:
                if not usage_future.done():
                    usage_future.set_result(None)
                await stream.close()
                await client.close()

        return text_stream(), usage_future

    async def count_input_tokens(
        self,
        *,
        provider: AIProvider,
        model: str,
        system_prompt: str,
        data: dict[str, str | None],
        api_key: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> int:
        user_prompt = format_user_message(data)
        resolved_api_key = self._resolve_api_key(provider, api_key)
        payload: dict = {
            "model": model,
            "input": self._build_input(system_prompt, user_prompt),
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}

        client = self._create_client(provider, resolved_api_key)
        try:
            response = await client.responses.input_tokens.count(**payload)
            input_tokens = getattr(response, "input_tokens", None)
            if not isinstance(input_tokens, int):
                raise ValueError("OpenAI input token count returned invalid payload.")
            return input_tokens
        finally:
            await client.close()

    async def generate_structured_output(
        self,
        *,
        provider: AIProvider,
        model: str,
        system_prompt: str,
        data: dict[str, str | None],
        text_format: type[StructuredOutputModel],
        api_key: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[StructuredOutputModel, str, GenerationTokenUsage | None]:
        user_prompt = format_user_message(data)
        resolved_api_key = self._resolve_api_key(provider, api_key)

        if self._uses_chat_completions_fallback(provider):
            client = self._create_client(provider, resolved_api_key)
            try:
                schema_instruction = self._build_lmstudio_schema_instruction(
                    text_format, text_format.__name__
                )
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": f"{system_prompt}\n\n{schema_instruction}",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"{user_prompt}\n\n"
                                "Return only the JSON object that matches the schema."
                            ),
                        },
                    ],
                    max_tokens=max_output_tokens,
                    temperature=0,
                )
                message = response.choices[0].message.content if response.choices else None
                raw_text = message.strip() if isinstance(message, str) else ""
                if not raw_text:
                    raise ValueError("LM Studio structured output returned no text.")

                try:
                    parsed_payload = json.loads(self._extract_json_candidate(raw_text))
                except Exception as exc:
                    raise ValueError(
                        "LM Studio structured output was not valid JSON: "
                        f"{exc}. Raw output preview: {self._build_raw_output_preview(raw_text)}"
                    ) from exc

                parsed = text_format.model_validate(parsed_payload)
                return parsed, raw_text, normalize_generation_usage(getattr(response, "usage", None))
            except Exception as exc:
                raise ValueError(
                    f"LM Studio structured output did not match the expected schema: {exc}"
                ) from exc
            finally:
                await client.close()

        payload: dict = {
            "model": model,
            "input": self._build_input(system_prompt, user_prompt),
            "text_format": text_format,
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        if max_output_tokens:
            payload["max_output_tokens"] = max_output_tokens

        client = self._create_client(provider, resolved_api_key)
        try:
            response = await client.responses.parse(**payload)
            parsed = getattr(response, "output_parsed", None)
            if parsed is None:
                raise ValueError("Structured output parsing returned no parsed payload.")
            output_text = getattr(response, "output_text", None)
            raw_text = output_text.strip() if isinstance(output_text, str) and output_text.strip() else parsed.model_dump_json(indent=2)
            return parsed, raw_text, normalize_generation_usage(getattr(response, "usage", None))
        except Exception as exc:
            if provider == "openrouter":
                raise ValueError(
                    f"OpenRouter model does not support the required structured graph output: {exc}"
                ) from exc
            raise
        finally:
            await client.close()
