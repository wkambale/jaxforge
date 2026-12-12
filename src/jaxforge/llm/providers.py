"""Multi-provider LLM adapters (OpenAI, OpenRouter, Ollama/vLLM, Anthropic, LiteLLM)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from copy import deepcopy
from typing import Any, ClassVar

from jaxforge.config import JaxForgeConfig
from jaxforge.exceptions import JaxForgeConfigError, JaxForgeLLMError
from jaxforge.llm.base import AbstractLLM, LLMUsage
from jaxforge.llm.gemini import GeminiLLM, _open_and_read_with_retry

_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4")


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    match = _FENCE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def _normalize_openai_messages(
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    sys_parts: list[str] = []
    chat_turns: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("system"):
            sys_parts.extend(str(p) for p in msg.get("parts", []))
            continue
        if msg.get("system_ack"):
            continue
        role = msg.get("role", "user")
        oai_role = "assistant" if role in ("model", "assistant") else "user"
        content = "\n".join(str(p) for p in msg.get("parts", []))
        chat_turns.append({"role": oai_role, "content": content})

    if schema:
        sys_parts.append(
            "Respond ONLY with a valid JSON object adhering to this JSON schema: "
            f"{json.dumps(schema)}"
        )

    out: list[dict[str, str]] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(chat_turns)
    return out


def _normalize_anthropic_payload(
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None = None,
) -> tuple[str | None, list[dict[str, str]]]:
    sys_parts: list[str] = []
    chat_turns: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("system"):
            sys_parts.extend(str(p) for p in msg.get("parts", []))
            continue
        if msg.get("system_ack"):
            continue
        role = msg.get("role", "user")
        ant_role = "assistant" if role in ("model", "assistant") else "user"
        content = "\n".join(str(p) for p in msg.get("parts", []))
        if chat_turns and chat_turns[-1]["role"] == ant_role:
            chat_turns[-1]["content"] = f"{chat_turns[-1]['content']}\n\n{content}"
        else:
            chat_turns.append({"role": ant_role, "content": content})

    if schema:
        sys_parts.append(
            "Respond strictly with raw JSON (no markdown fences) matching schema: "
            f"{json.dumps(schema)}"
        )
    sys_text = "\n\n".join(p for p in sys_parts if p).strip() or None
    if not chat_turns:
        chat_turns = [{"role": "user", "content": sys_text or "Generate valid JSON."}]
        sys_text = None
    elif chat_turns[0]["role"] != "user":
        chat_turns.insert(0, {"role": "user", "content": "Continue from the previous context."})
    return sys_text, chat_turns


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: int,
    provider_label: str,
) -> dict[str, Any]:
    if not url.startswith(("http://", "https://")):
        raise JaxForgeConfigError(f"Unsupported URL scheme for {provider_label}: {url!r}")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        raw_bytes = _open_and_read_with_retry(req, timeout=timeout_seconds)
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise JaxForgeLLMError(f"{provider_label} returned non-object response.")
        return data
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300] if e.fp else str(e)
        raise JaxForgeLLMError(f"{provider_label} HTTP {e.code}: {detail}") from e
    except JaxForgeLLMError:
        raise
    except Exception as e:
        raise JaxForgeLLMError(f"{provider_label} request failed: {e}") from e


class OpenAICompatibleLLM(AbstractLLM):
    """Adapter for OpenAI, OpenRouter, Ollama, vLLM, and OpenAI-compatible endpoints."""

    DEFAULT_BASE_URLS: ClassVar[dict[str, str]] = {
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "ollama": "http://localhost:11434/v1",
    }

    def __init__(self, config: JaxForgeConfig, provider: str = "openai"):
        self._config = config
        self._provider = provider
        self.last_usage: LLMUsage | None = None

    def _endpoint(self) -> str:
        base = (self._config.base_url or self.DEFAULT_BASE_URLS[self._provider]).strip()
        return f"{base.rstrip('/')}/chat/completions"

    def _headers(self) -> dict[str, str]:
        key = self._config.get_effective_api_key()
        if not key and self._provider != "ollama":
            raise JaxForgeConfigError(
                f"No API key found for provider '{self._provider}'. "
                "Set api_key in config or export the provider environment variable."
            )
        headers: dict[str, str] = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
        model_id = self._config.resolve_model_id()
        start = time.monotonic()
        is_reasoning = self._provider == "openai" and model_id.lower().startswith(
            _REASONING_MODEL_PREFIXES
        )
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": _normalize_openai_messages(messages, schema=schema),
            "response_format": {"type": "json_object"},
        }
        if is_reasoning:
            payload["max_completion_tokens"] = self._config.max_output_tokens
        else:
            payload["temperature"] = self._config.temperature
            payload["max_tokens"] = self._config.max_output_tokens
        try:
            body = _post_json(
                self._endpoint(),
                payload,
                self._headers(),
                self._config.timeout_seconds,
                self._provider,
            )
        except JaxForgeLLMError as exc:
            if (
                "HTTP 400" in str(exc)
                and "response_format" in payload
                and self._provider != "openai"
            ):
                fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
                body = _post_json(
                    self._endpoint(),
                    fallback_payload,
                    self._headers(),
                    self._config.timeout_seconds,
                    self._provider,
                )
            else:
                raise
        choices = body.get("choices") or []
        if not choices:
            raise JaxForgeLLMError(f"{self._provider} returned no choices.")
        raw_content = str((choices[0].get("message") or {}).get("content") or "")
        cleaned = _strip_json_fences(raw_content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise JaxForgeLLMError(
                f"{self._provider} returned invalid JSON: {e}",
                raw_response=raw_content,
            ) from e
        if not isinstance(parsed, dict):
            raise JaxForgeLLMError(
                f"{self._provider} returned a non-object JSON payload.",
                raw_response=raw_content,
            )
        usage = body.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens", 0))
        comp_tok = int(usage.get("completion_tokens", 0))
        self.last_usage = LLMUsage(
            provider=self._provider,
            model=model_id,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=int(usage.get("total_tokens", prompt_tok + comp_tok)),
            latency_ms=(time.monotonic() - start) * 1000.0,
        )
        return parsed

    def is_available(self) -> bool:
        try:
            self.generate(
                [{"role": "user", "parts": ['Return {"ok": true}']}],
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )
            return True
        except Exception:
            return False


class AnthropicLLM(AbstractLLM):
    """Adapter for Anthropic Messages API."""

    def __init__(self, config: JaxForgeConfig):
        self._config = config
        self.last_usage: LLMUsage | None = None

    def _headers(self) -> dict[str, str]:
        key = self._config.get_effective_api_key()
        if not key:
            raise JaxForgeConfigError(
                "No Anthropic API key found. Set api_key in config or export ANTHROPIC_API_KEY."
            )
        return {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }

    def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
        model_id = self._config.resolve_model_id()
        start = time.monotonic()
        base = (self._config.base_url or "https://api.anthropic.com/v1").rstrip("/")
        sys_text, norm = _normalize_anthropic_payload(messages, schema=schema)
        payload: dict[str, Any] = {
            "model": model_id,
            "max_tokens": self._config.max_output_tokens,
            "temperature": self._config.temperature,
            "messages": norm,
        }
        if sys_text:
            payload["system"] = sys_text
        body = _post_json(
            f"{base}/messages",
            payload,
            self._headers(),
            self._config.timeout_seconds,
            "anthropic",
        )
        content_blocks = body.get("content") or []
        raw_text = "".join(
            str(b.get("text", "")) for b in content_blocks if isinstance(b, dict)
        ).strip()
        if not raw_text:
            raise JaxForgeLLMError("anthropic returned an empty response payload.")
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise JaxForgeLLMError(
                f"anthropic returned invalid JSON: {e}",
                raw_response=raw_text,
            ) from e
        if not isinstance(parsed, dict):
            raise JaxForgeLLMError(
                "anthropic returned a non-object JSON payload.",
                raw_response=raw_text,
            )
        usage = body.get("usage") or {}
        prompt_tok = int(usage.get("input_tokens", 0))
        comp_tok = int(usage.get("output_tokens", 0))
        self.last_usage = LLMUsage(
            provider="anthropic",
            model=model_id,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=prompt_tok + comp_tok,
            latency_ms=(time.monotonic() - start) * 1000.0,
        )
        return parsed

    def is_available(self) -> bool:
        try:
            self.generate(
                [{"role": "user", "parts": ['Return {"ok": true}']}],
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )
            return True
        except Exception:
            return False


class LiteLLMBackend(AbstractLLM):
    """Optional adapter delegating to litellm.completion when litellm is installed."""

    def __init__(self, config: JaxForgeConfig):
        self._config = config
        self.last_usage: LLMUsage | None = None

    def generate(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
        try:
            import litellm
        except ImportError as e:
            raise JaxForgeConfigError(
                "litellm provider selected, but litellm is not installed. "
                "Install with: pip install 'jaxforge[litellm]'."
            ) from e

        model_id = self._config.resolve_model_id()
        start = time.monotonic()
        try:
            resp = litellm.completion(
                model=model_id,
                messages=_normalize_openai_messages(messages, schema=schema),
                temperature=self._config.temperature,
                max_tokens=self._config.max_output_tokens,
                timeout=self._config.timeout_seconds,
                api_key=self._config.get_effective_api_key(),
                api_base=self._config.base_url.strip() if self._config.base_url else None,
                response_format={"type": "json_object"},
            )
        except Exception as e:
            raise JaxForgeLLMError(f"litellm request failed: {e}") from e
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise JaxForgeLLMError("litellm returned no choices.")
        raw_text = str(choices[0].message.content or "")
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise JaxForgeLLMError(
                f"litellm returned invalid JSON: {e}",
                raw_response=raw_text,
            ) from e
        if not isinstance(parsed, dict):
            raise JaxForgeLLMError(
                "litellm returned a non-object JSON payload.",
                raw_response=raw_text,
            )
        usage = getattr(resp, "usage", None)
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        self.last_usage = LLMUsage(
            provider="litellm",
            model=model_id,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=prompt_tok + comp_tok,
            latency_ms=(time.monotonic() - start) * 1000.0,
        )
        return parsed

    def is_available(self) -> bool:
        try:
            self.generate(
                [{"role": "user", "parts": ['Return {"ok": true}']}],
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )
            return True
        except Exception:
            return False


class RouterLLM(AbstractLLM):
    """Routes initial heavy planning to primary LLM and quick fixes to optional fast LLM."""

    def __init__(self, primary: AbstractLLM, fast: AbstractLLM | None = None):
        self._primary = primary
        self._fast = fast
        self.usage_history: list[LLMUsage] = []
        self.last_usage: LLMUsage | None = None

    def generate(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        use_fast: bool = False,
    ) -> dict[str, Any]:
        backend = self._fast if (use_fast and self._fast is not None) else self._primary
        result = backend.generate(messages, schema)
        if backend.last_usage is not None:
            self.last_usage = backend.last_usage
            self.usage_history.append(backend.last_usage)
        return result

    def is_available(self) -> bool:
        return self._primary.is_available()


def _infer_override_provider(model_override: str, base_provider: str) -> str:
    """Detect if an unprefixed model_override unmistakably targets a different provider."""
    lower = model_override.strip().lower()
    if ":" in lower:
        return "auto"
    if lower.startswith(("claude", "anthropic/")):
        return "anthropic"
    if lower.startswith(("gpt-", "o1", "o3", "o4", "openai/")):
        return "openai"
    if lower.startswith("gemini"):
        return "google"
    if lower.startswith("openrouter/"):
        return "openrouter"
    if lower.startswith(("ollama/", "llama", "qwen", "deepseek", "mistral", "codellama")):
        return "ollama"
    return base_provider


def create_llm(config: JaxForgeConfig, model_override: str | None = None) -> AbstractLLM:
    """Instantiate the configured LLM backend from JaxForgeConfig."""
    base_prov = config.resolve_provider()
    cfg = deepcopy(config)
    if model_override:
        cfg.model_name = model_override
        inferred = _infer_override_provider(model_override, base_prov)
        cfg.provider = inferred
    prov = cfg.resolve_provider()
    if model_override and prov != base_prov:
        # Never forward explicit credentials or custom base_url across distinct providers.
        cfg.api_key = None
        cfg.gemini_api_key = None
        cfg.base_url = None
    if prov == "google":
        return GeminiLLM(cfg)
    if prov in ("openai", "ollama", "openrouter"):
        return OpenAICompatibleLLM(cfg, provider=prov)
    if prov == "anthropic":
        return AnthropicLLM(cfg)
    if prov == "litellm":
        return LiteLLMBackend(cfg)
    raise JaxForgeConfigError(f"Unsupported LLM provider: '{prov}'")
