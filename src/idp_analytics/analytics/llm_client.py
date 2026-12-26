"""Provider-agnostic LLM client abstractions for Gemini, OpenAI, Groq, and Ollama."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from idp_analytics.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)

_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_llm_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
        "none",
        "null",
    }
)
_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
_FENCE_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
logger = logging.getLogger(__name__)


class MissingAPIKeyError(RuntimeError):
    """Raised when a cloud LLM provider is invoked without a valid API key."""


class LLMResponseFormatError(ValueError):
    """Raised when an LLM response cannot be parsed or validated as structured JSON."""


def is_missing_api_key(api_key: str | None) -> bool:
    """Return True if `api_key` is blank or an unconfigured template placeholder."""
    if api_key is None:
        return True
    return api_key.strip().lower() in _PLACEHOLDER_KEYS


def strip_markdown_fences(raw: str) -> str:
    """Strip surrounding ```lang ... ``` markdown fences and outer whitespace."""
    text = raw.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _extract_json_payload(raw: str) -> Any:
    cleaned = strip_markdown_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back to outermost object or array slice when model emits brief prose around JSON
    obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
    arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")
    candidates: list[tuple[int, str]] = []
    if 0 <= obj_start < obj_end:
        candidates.append((obj_start, cleaned[obj_start : obj_end + 1]))
    if 0 <= arr_start < arr_end:
        candidates.append((arr_start, cleaned[arr_start : arr_end + 1]))
    candidates.sort(key=lambda item: item[0])

    for _, snippet in candidates:
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            continue
    raise LLMResponseFormatError(f"Failed to parse JSON from LLM output: {cleaned[:200]!r}")


def _normalize_openai_v1_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    return trimmed if trimmed.endswith("/v1") else f"{trimmed}/v1"


@runtime_checkable
class LLMClient(Protocol):
    """Structural interface shared by all Phase 5 LLM adapters and test mocks."""

    provider: str
    model: str

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str: ...

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_model: type[TModel] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | TModel: ...

    def as_rag_generator(self) -> Callable[[str, str], str]: ...


class BaseLLMClient:
    """Shared JSON parsing, schema validation, and RAG generator adapter."""

    provider: str = "base"
    model: str = ""

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        raise NotImplementedError

    def _generate_json_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self.generate_text(prompt, system_prompt=system_prompt, temperature=temperature)

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_model: type[TModel] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | TModel:
        raw = self._generate_json_raw(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        parsed = _extract_json_payload(raw)
        if response_model is not None:
            try:
                return response_model.model_validate(parsed)
            except Exception as exc:
                raise LLMResponseFormatError(
                    f"JSON failed validation against {response_model.__name__}: {exc}"
                ) from exc
        if not isinstance(parsed, dict):
            raise LLMResponseFormatError(
                f"Expected JSON object from LLM, got {type(parsed).__name__}"
            )
        return parsed

    def as_rag_generator(self) -> Callable[[str, str], str]:
        """Return a `(query, context) -> str` callable compatible with `RAGRetriever`."""
        system_prompt = (
            "You are DocuMind AI. Answer the user's receipt/invoice question strictly using "
            "the retrieved context sources. Cite relevant [Source N] entries and clearly state "
            "if the retrieved receipts do not contain enough evidence."
        )

        def _generate(query: str, context: str) -> str:
            if not context.strip():
                return "No matching receipts were retrieved from the knowledge base."
            user_prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
            return self.generate_text(user_prompt, system_prompt=system_prompt, temperature=0.0)

        return _generate


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini adapter backed by the official `google-genai` SDK."""

    def __init__(self, *, model: str, api_key: str) -> None:
        self.provider = "gemini"
        self.model = model
        self.api_key = api_key

    def _require_key(self) -> None:
        if is_missing_api_key(self.api_key):
            raise MissingAPIKeyError(
                "LLM_API_KEY is not configured for provider 'gemini'. "
                "Set a valid key in .env before invoking live Gemini generation."
            )

    def _call_gemini(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        json_mode: bool,
    ) -> str:
        self._require_key()
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        config_kwargs: dict[str, Any] = {"temperature": float(temperature)}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return (getattr(response, "text", None) or "").strip()

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self._call_gemini(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
        )

    def _generate_json_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self._call_gemini(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
        )


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Adapter for OpenAI, Groq, and local Ollama OpenAI-compatible chat endpoints."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        base_url: str | None = None,
        require_api_key: bool = True,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.require_api_key = require_api_key

    def _require_key(self) -> str:
        if self.require_api_key and is_missing_api_key(self.api_key):
            raise MissingAPIKeyError(
                f"LLM_API_KEY is not configured for provider '{self.provider}'. "
                "Set a valid key in .env before invoking live generation."
            )
        return self.api_key.strip() if not is_missing_api_key(self.api_key) else "ollama"

    def _chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        temperature: float,
        json_mode: bool,
    ) -> str:
        from openai import OpenAI

        resolved_key = self._require_key()
        client_kwargs: dict[str, Any] = {"api_key": resolved_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs)

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        req_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
        }
        if json_mode:
            req_kwargs["response_format"] = {"type": "json_object"}

        resp = client.chat.completions.create(**req_kwargs)
        content = resp.choices[0].message.content if resp.choices else ""
        return (content or "").strip()

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self._chat(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
        )

    def _generate_json_raw(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self._chat(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
        )


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM client for unit tests."""

    def __init__(
        self,
        responses: str | dict[str, Any] | Sequence[str | dict[str, Any]] | Callable[..., Any] = "",
        *,
        provider: str = "mock",
        model: str = "mock-model",
    ) -> None:
        self.provider = provider
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self._callable = responses if callable(responses) else None
        if self._callable is not None:
            self._queue: list[str] = []
        elif isinstance(responses, (str, dict)):
            self._queue = [
                json.dumps(responses) if isinstance(responses, dict) else responses
            ]
        else:
            self._queue = [
                json.dumps(item) if isinstance(item, dict) else str(item) for item in responses
            ]
        self._cursor = 0

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
            }
        )
        if self._callable is not None:
            out = self._callable(prompt, system_prompt=system_prompt, temperature=temperature)
            return json.dumps(out) if isinstance(out, dict) else str(out)
        if not self._queue:
            return ""
        idx = min(self._cursor, len(self._queue) - 1)
        self._cursor += 1
        return self._queue[idx]


StaticLLMClient = MockLLMClient


class FallbackLLMClient(BaseLLMClient):
    """Opt-in wrapper that falls back to a secondary LLM client on primary failure."""

    def __init__(self, primary: BaseLLMClient, fallback: BaseLLMClient) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider = primary.provider
        self.model = primary.model

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        try:
            return self.primary.generate_text(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning(
                "Primary LLM (%s/%s) failed in generate_text (%s: %s); retrying once on fallback (%s/%s).",
                self.primary.provider,
                self.primary.model,
                type(exc).__name__,
                exc,
                self.fallback.provider,
                self.fallback.model,
            )
            return self.fallback.generate_text(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
            )

    def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_model: type[TModel] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any] | TModel:
        try:
            return self.primary.generate_json(
                prompt,
                system_prompt=system_prompt,
                response_model=response_model,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning(
                "Primary LLM (%s/%s) failed in generate_json (%s: %s); retrying once on fallback (%s/%s).",
                self.primary.provider,
                self.primary.model,
                type(exc).__name__,
                exc,
                self.fallback.provider,
                self.fallback.model,
            )
            return self.fallback.generate_json(
                prompt,
                system_prompt=system_prompt,
                response_model=response_model,
                temperature=temperature,
            )


def _build_single_llm_client(
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str | None,
    ollama_base_url: str,
) -> BaseLLMClient:
    eff_provider = provider.strip().lower()
    eff_model = model.strip()
    if eff_provider == "gemini":
        return GeminiLLMClient(model=eff_model, api_key=api_key)
    if eff_provider == "openai":
        return OpenAICompatibleLLMClient(
            provider="openai",
            model=eff_model,
            api_key=api_key,
            base_url=base_url or None,
            require_api_key=True,
        )
    if eff_provider == "groq":
        return OpenAICompatibleLLMClient(
            provider="groq",
            model=eff_model,
            api_key=api_key,
            base_url=base_url or _GROQ_BASE_URL,
            require_api_key=True,
        )
    if eff_provider == "ollama":
        ollama_root = base_url or ollama_base_url
        return OpenAICompatibleLLMClient(
            provider="ollama",
            model=eff_model,
            api_key=api_key,
            base_url=_normalize_openai_v1_url(ollama_root),
            require_api_key=False,
        )
    raise ValueError(
        f"Unsupported llm_provider {eff_provider!r}; expected gemini, openai, groq, or ollama."
    )


def create_llm_client(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
    fallback_api_key: str | None = None,
    fallback_base_url: str | None = None,
) -> BaseLLMClient:
    """Instantiate the configured LLM client from `.env` / Settings without network I/O."""
    cfg = settings or get_settings()
    eff_provider = (provider or cfg.llm_provider).strip().lower()
    eff_model = (model or cfg.llm_model).strip()
    eff_key = api_key if api_key is not None else cfg.llm_api_key
    eff_base_url = base_url if base_url is not None else (cfg.llm_base_url or os.getenv("LLM_BASE_URL"))

    primary = _build_single_llm_client(
        provider=eff_provider,
        model=eff_model,
        api_key=eff_key,
        base_url=eff_base_url,
        ollama_base_url=cfg.ollama_base_url,
    )

    eff_fb_provider = (
        fallback_provider if fallback_provider is not None else cfg.llm_fallback_provider
    ).strip().lower()
    if not eff_fb_provider:
        return primary

    eff_fb_model = (
        fallback_model if fallback_model is not None else cfg.llm_fallback_model
    ).strip()
    if not eff_fb_model:
        raise ValueError(
            "llm_fallback_model must be configured when llm_fallback_provider is set."
        )
    eff_fb_key = fallback_api_key if fallback_api_key is not None else cfg.llm_fallback_api_key
    eff_fb_base_url = (
        fallback_base_url
        if fallback_base_url is not None
        else (cfg.llm_fallback_base_url or None)
    )
    fallback = _build_single_llm_client(
        provider=eff_fb_provider,
        model=eff_fb_model,
        api_key=eff_fb_key,
        base_url=eff_fb_base_url,
        ollama_base_url=cfg.ollama_base_url,
    )
    return FallbackLLMClient(primary=primary, fallback=fallback)
