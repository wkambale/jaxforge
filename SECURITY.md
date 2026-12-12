# Security policy

## Supported versions

Security fixes are backported to the latest minor release line of `jaxforge` on `main`.

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a vulnerability

Please do not open public GitHub issues for suspected security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories at:
https://github.com/wkambale/jaxforge/security/advisories/new

Include as much of the following information as possible:

- Affected `jaxforge` version, Python version, OS, and execution backend (`thread`, `subprocess`, `docker`, `e2b`, or `modal`).
- Minimal reproduction snippet or proof-of-concept payload.
- Impact assessment (for example AST bypass, path escape, secret leakage, or resource exhaustion).

Maintainers aim to acknowledge private reports within 72 hours and provide an initial remediation timeline within 7 days.

## Threat model and isolation boundaries

`jaxforge` translates natural language prompts into executable Python and JAX code. Security controls are layered so users can select the isolation boundary appropriate for their environment:

- **`thread` backend (default)**: Runs AST-validated code inside a worker thread in the host Python process with `SAFE_BUILTINS`, read-only `_SafeModuleProxy` wrappers, symlink-confined file I/O, and trace-based deadlines. Suitable for single-user interactive notebooks and local prototyping; NOT a hard OS security boundary against malicious native C/XLA extensions or hostile untrusted tenants.
- **`subprocess` backend**: Isolates execution in a fresh child OS process with API-key environment variables stripped, non-executable `JFW1` wire serialization, and Linux `RLIMIT_AS` memory limits (`max_memory_mb`). Recommended for CI automation and local agent runs.
- **`docker`, `e2b`, and `modal` backends**: Provide OS container or remote microVM isolation with network egress disabled (`--network=none`, `allow_internet_access=False`, `block_network=True`), non-root execution, read-only root filesystems, and process/memory limits. Required for multi-tenant or public web deployments.
- **Approval gates**: `JaxForgeConfig.auto_approve` defaults to `True` for interactive ergonomics. For untrusted prompts or automated pipelines, set `auto_approve=False` and enforce an explicit `approve(plan) -> bool` callback or inspect plans via `preview()` / `dry_run=True` first.
- **MCP stdio server**: `jaxforge mcp` runs in read-only mode by default (exposing only `tool_validate_jax_code` and `tool_device_summary`). Execution via `tool_run_sandboxed_jax` requires explicit opt-in with `--allow-exec` and defaults to the `subprocess` backend.
