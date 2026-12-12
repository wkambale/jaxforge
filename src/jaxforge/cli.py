"""Command-line interface for Jax Forge."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence

import jaxforge
from jaxforge.agent import JaxForge
from jaxforge.codegen.validator import MAX_CODE_BYTES, CodeValidator
from jaxforge.config import SUPPORTED_BACKENDS, SUPPORTED_PROVIDERS, JaxForgeConfig
from jaxforge.contrib.sharding import device_summary
from jaxforge.exceptions import JaxForgeError, JaxForgeValidationError
from jaxforge.sandbox.backends import safe_repr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jaxforge",
        description="Model-agnostic natural language JAX engineering workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show version, supported providers, and execution backends.")
    sub.add_parser("devices", help="List available JAX compute devices as JSON.")

    val_p = sub.add_parser("validate", help="Run CodeValidator AST checks on a Python file.")
    val_p.add_argument("file", help="Path to Python source file.")
    val_p.add_argument("--intent", default="build", help="Target intent name (default: build).")

    prev_p = sub.add_parser("preview", help="Generate and preview JAX code without executing it.")
    prev_p.add_argument("prompt", help="Natural-language model or training instruction.")
    prev_p.add_argument("--model", default=None, help="Model or provider:model override.")
    prev_p.add_argument("--provider", default=None, help="Explicit LLM provider override.")
    prev_p.add_argument(
        "--framework", default=None, help="Modeling framework (flax, equinox, auto)."
    )
    prev_p.add_argument("--timeout", type=int, default=None, help="Request timeout in seconds.")
    prev_p.add_argument("--export", default=None, help="Optional directory to export code into.")

    run_p = sub.add_parser("run", help="Preview, approve, and run a natural-language prompt.")
    run_p.add_argument("prompt", help="Natural-language instruction.")
    run_p.add_argument("--model", default=None, help="Model or provider:model override.")
    run_p.add_argument("--provider", default=None, help="Explicit LLM provider override.")
    run_p.add_argument(
        "--framework", default=None, help="Modeling framework (flax, equinox, auto)."
    )
    run_p.add_argument("--backend", default=None, help="Execution backend override.")
    run_p.add_argument("--timeout", type=int, default=None, help="Execution timeout in seconds.")
    run_p.add_argument("--max-memory-mb", type=int, default=None, help="Sandbox memory limit (MB).")
    run_p.add_argument("--checkpoint-dir", default=None, help="Checkpoint base directory.")
    run_p.add_argument("--name", default=None, help="Checkpoint name for save/load prompts.")
    run_p.add_argument("--yes", action="store_true", help="Skip interactive confirmation gate.")

    mcp_p = sub.add_parser("mcp", help="Start the Jax Forge MCP tool server over stdio.")
    mcp_p.add_argument(
        "--allow-exec",
        action="store_true",
        help="Opt in to exposing tool_run_sandboxed_jax (read-only validate/devices by default).",
    )
    mcp_p.add_argument(
        "--backend",
        default="subprocess",
        help="Sandbox backend used when --allow-exec is enabled (default: subprocess).",
    )
    mcp_p.add_argument(
        "--max-memory-mb",
        type=int,
        default=None,
        help="Optional sandbox memory limit (MB) for MCP executions.",
    )
    return parser


def _apply_cli_config(args: argparse.Namespace) -> JaxForgeConfig:
    cfg = JaxForgeConfig()
    updates: dict[str, object] = {}
    for attr, key in (
        ("model", "model_name"),
        ("provider", "provider"),
        ("framework", "framework"),
        ("backend", "execution_backend"),
        ("timeout", "timeout_seconds"),
        ("max_memory_mb", "max_memory_mb"),
        ("checkpoint_dir", "checkpoint_dir"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            updates[key] = val
    if updates:
        cfg.set(updates)
    return cfg


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "info":
        payload = {
            "version": jaxforge.__version__,
            "providers": sorted(SUPPORTED_PROVIDERS - {"auto"}),
            "execution_backends": sorted(SUPPORTED_BACKENDS),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "devices":
        print(json.dumps(device_summary(), indent=2))
        return 0

    if args.command == "validate":
        src_path = pathlib.Path(args.file)
        if not src_path.is_file():
            raise FileNotFoundError(f"File not found: {src_path}")
        file_size = src_path.stat().st_size
        if file_size > MAX_CODE_BYTES:
            raise JaxForgeValidationError(
                f"Source file '{src_path}' is {file_size} bytes; maximum is {MAX_CODE_BYTES}."
            )
        code = src_path.read_text(encoding="utf-8")
        CodeValidator.validate(code, args.intent)
        print(f"Valid for intent '{args.intent}': {src_path}")
        return 0

    if args.command == "preview":
        cfg = _apply_cli_config(args)
        agent = JaxForge(cfg)
        plan = agent.preview(args.prompt)
        print(f"# Intent: {plan.intent} ({plan.provider}:{plan.model_name})\n")
        print(plan.code)
        if args.export:
            from jaxforge.exporter import export_project

            if plan.intent != "build":
                raise JaxForgeValidationError(
                    f"Cannot export standalone model package from '{plan.intent}' intent; "
                    "pass a 'build' prompt.",
                    code=plan.code,
                )
            export_project(
                args.export,
                model_code=plan.code,
                description=plan.description,
                framework=plan.framework,
            )
            print(f"\nExported standalone project to: {args.export}")
        return 0

    if args.command == "run":
        cfg = _apply_cli_config(args)
        agent = JaxForge(cfg)

        def _confirm(plan: jaxforge.GeneratedPlan) -> bool:
            if args.yes:
                return True
            print(f"\n--- Preview ({plan.intent}) ---\n{plan.code}\n")
            reply = input("Approve execution? [y/N]: ").strip().lower()
            return reply == "y"

        result = agent.run(args.prompt, name=args.name, approve=_confirm)
        print(safe_repr(result))
        return 0

    if args.command == "mcp":
        from jaxforge.mcp_server import serve_stdio

        serve_stdio(
            allow_exec=bool(args.allow_exec),
            backend=str(args.backend),
            max_memory_mb=args.max_memory_mb,
        )
        return 0

    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return _dispatch(args)
    except (EOFError, KeyboardInterrupt):
        print("Aborted.", file=sys.stderr)
        return 1
    except (JaxForgeError, OSError, UnicodeDecodeError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
