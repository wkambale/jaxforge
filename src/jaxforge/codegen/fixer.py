"""Error redaction, JAX diagnostic hints, and retry prompt formatting."""

import re

from jaxforge.codegen.validator import _CORE_ML_IMPORTS, INTENT_ALLOWED_IMPORTS

_ABS_PATH_RE = re.compile(r'File "([^"]+)"')
_BARE_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:Users|home|var|tmp|etc|opt|root|srv|private)/[^\s'\",;:)}\]]+"
)
_BARE_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s'\",;:)}\]]+")
_API_KEY_RE = re.compile(
    r"AIza[0-9A-Za-z_\-]{20,}|sk-[0-9A-Za-z_\-]{20,}|hf_[0-9A-Za-z]{20,}"
    r"|ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|e2b_[0-9A-Za-z_\-]{16,}"
    r"|AKIA[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z\-]{10,}"
    r"|eyJ[0-9A-Za-z_\-]{10,}\.[0-9A-Za-z_\-]{10,}\.[0-9A-Za-z_\-]{10,}"
)
_AUTH_TOKEN_RE = re.compile(
    r"(?i)(\b(?:bearer\s+|x-goog-api-key\s*[=:]\s*|x-api-key\s*[=:]\s*"
    r"|[A-Z0-9_]*(?:api[_-]?key|token|secret|password)\s*[=:]\s*|[?&]key=))([^\s'\",;&]+)"
)
_MAX_ERROR_CHARS = 1500
_MAX_CODE_CHARS = 20000


def _safe_fence(text: str) -> str:
    """Return a backtick fence longer than any backtick run in text."""
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=2)
    return "`" * max(4, longest + 1)


def sanitize_error_for_llm(error_message: str) -> str:
    """Redact host filesystem paths, secrets, control chars, and long tracebacks."""
    cleaned = error_message.replace("\x00", "")

    def _redact_file(match: re.Match[str]) -> str:
        raw_path = match.group(1)
        if raw_path == "<string>":
            return 'File "<sandbox>"'
        filename = raw_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        return f'File "<redacted>/{filename}"'

    def _redact_bare_path(match: re.Match[str]) -> str:
        raw_path = match.group(0)
        filename = raw_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        return f"<redacted>/{filename}" if filename else "<redacted>"

    redacted = _ABS_PATH_RE.sub(_redact_file, cleaned)
    redacted = _BARE_UNIX_PATH_RE.sub(_redact_bare_path, redacted)
    redacted = _BARE_WIN_PATH_RE.sub(_redact_bare_path, redacted)
    redacted = _API_KEY_RE.sub("<redacted-api-key>", redacted)
    redacted = _AUTH_TOKEN_RE.sub(r"\1<redacted>", redacted)
    if len(redacted) > _MAX_ERROR_CHARS:
        redacted = redacted[:_MAX_ERROR_CHARS] + "\n... [truncated]"
    return redacted


def _jax_diagnostic_hint(error_message: str) -> str:
    """Append concise actionable hints for common JAX/XLA compilation errors."""
    lower = error_message.lower()
    if "concretizationtypeerror" in lower:
        return (
            "JAX diagnostic hint: A traced array was used inside Python control flow or shape "
            "calculation inside @nnx.jit/@jax.jit. Use jnp.where or static integer constants."
        )
    if "shapes" in lower and ("not compatible" in lower or "incompatible" in lower):
        return (
            "JAX diagnostic hint: Check input feature dimensions and batch axes between layers."
        )
    if "unexpected keyword argument" in lower or "missing 1 required positional" in lower:
        return "JAX diagnostic hint: Verify the required entry function signature."
    return ""


class CodeFixer:
    @staticmethod
    def build_fix_prompt(
        original_prompt: str,
        failed_code: str,
        error_message: str,
        attempt: int,
        intent: str | None = None,
    ) -> str:
        """Build a sanitized correction prompt to send back to the LLM when code fails."""
        safe_code = failed_code[:_MAX_CODE_CHARS]
        safe_error = sanitize_error_for_llm(error_message)
        allowed = (
            INTENT_ALLOWED_IMPORTS.get(intent, _CORE_ML_IMPORTS)
            if intent
            else _CORE_ML_IMPORTS
        )
        allowed_list = ", ".join(sorted(allowed))

        code_fence = _safe_fence(safe_code)
        err_fence = _safe_fence(safe_error)
        prompt_fence = _safe_fence(original_prompt)
        hint = _jax_diagnostic_hint(safe_error)
        hint_section = f"\n\n{hint}" if hint else ""

        return (
            f"The previous code failed on attempt {attempt} for the user request below:\n"
            f"{prompt_fence}text\n{original_prompt}\n{prompt_fence}\n\n"
            f"Failed code:\n{code_fence}python\n{safe_code}\n{code_fence}\n\n"
            f"Error summary:\n{err_fence}text\n{safe_error}\n{err_fence}"
            f"{hint_section}\n\n"
            f"Please fix the code. Return ONLY corrected code in the same JSON format. "
            f"Do not change the function name or signature. "
            f"Only import from: {allowed_list}."
        )
