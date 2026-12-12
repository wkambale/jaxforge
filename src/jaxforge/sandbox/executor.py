"""Validated sandbox executor delegating to a configured ExecutionBackend."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax

from jaxforge.codegen.validator import CodeValidator
from jaxforge.exceptions import JaxForgeExecutionError
from jaxforge.sandbox.backends import (
    ExecutionBackend,
    ThreadSandboxBackend,
    _run_with_timeout,
    _SandboxTimeoutError,
    create_backend,
)

INTENT_FUNCTION_MAP: dict[str, str] = {
    "build": "build_model",
    "train": "train_model",
    "evaluate": "evaluate_model",
    "save": "save_model",
    "load": "load_model",
    "load_data": "load_data",
    "preprocess_data": "preprocess_data",
    "analyze_data": "analyze_data",
    "visualize_data": "visualize_data",
}

INTENT_DEFAULT_ARGS: dict[str, dict[str, Any]] = {
    "build": {},
    "train": {"dataset": None, "epochs": 5, "learning_rate": 1e-3},
    "evaluate": {"dataset": None},
    "save": {"path": "./checkpoint"},
    "load": {"path": "./checkpoint"},
}

__all__ = [
    "INTENT_DEFAULT_ARGS",
    "INTENT_FUNCTION_MAP",
    "SandboxExecutor",
    "_SandboxTimeoutError",
    "_run_with_timeout",
]


def resolve_build_call_args(
    code: str, provided_args: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve build_model runtime arguments matching Flax (rngs), Equinox (key), or 0-arg defs."""
    resolved: dict[str, Any] = dict(provided_args) if provided_args else {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return resolved

    fn_node = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "build_model"
        ),
        None,
    )
    if fn_node is None:
        return resolved

    param_names = [
        a.arg
        for a in fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs
    ]
    has_varkw = fn_node.args.kwarg is not None

    if not param_names and not has_varkw:
        return {}

    if "rngs" in param_names:
        if "rngs" not in resolved:
            resolved["rngs"] = nnx.Rngs(0)
        if not has_varkw and "key" not in param_names:
            resolved.pop("key", None)
    elif "key" in param_names:
        if "key" not in resolved:
            resolved["key"] = jax.random.PRNGKey(0)
        if not has_varkw and "rngs" not in param_names:
            resolved.pop("rngs", None)
    elif not has_varkw:
        # Preserve caller args that match declared params; drop mismatched default rngs/key.
        for auto_key in ("rngs", "key"):
            if auto_key not in param_names:
                resolved.pop(auto_key, None)

    return resolved


class SandboxExecutor:
    """Validates code via AST rules and delegates execution to a sandbox backend."""

    def __init__(self, backend: ExecutionBackend | None = None):
        self._backend = backend

    def run(
        self,
        code: str,
        intent: str,
        args: dict[str, Any] | None = None,
        allowed_dirs: tuple[Path | str, ...] | None = None,
        timeout_seconds: float = 60.0,
        backend_name: str = "thread",
        max_memory_mb: int | None = None,
        docker_image: str = "jaxforge-sandbox:latest",
    ) -> Any:
        """Validate ``code`` and run the intent handler function safely."""
        CodeValidator.validate(code, intent)
        fn_name = INTENT_FUNCTION_MAP.get(intent, "")
        if not fn_name:
            raise JaxForgeExecutionError(f"Unknown intent: {intent}")
        if intent == "build":
            call_args = resolve_build_call_args(code, args)
        else:
            call_args = {**INTENT_DEFAULT_ARGS.get(intent, {}), **(args or {})}
        backend = self._backend or (
            ThreadSandboxBackend()
            if backend_name == "thread"
            else create_backend(backend_name, docker_image=docker_image)
        )
        return backend.execute(
            code=code,
            intent=intent,
            fn_name=fn_name,
            call_args=call_args,
            allowed_dirs=allowed_dirs,
            timeout_seconds=timeout_seconds,
            max_memory_mb=max_memory_mb,
        )
