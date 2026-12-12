# Execution backends

Jax Forge separates static AST auditing from runtime isolation using the `ExecutionBackend` protocol. Switch backends with `execution_backend` in `JaxForgeConfig`:

```python
import jaxforge as jf

jf.config.set({
    "execution_backend": "subprocess",
    "max_memory_mb": 2048,
    "timeout_seconds": 60,
})
```

## Available backends

| Backend key | Isolation boundary | Recommended environment | Key options |
| --- | --- | --- | --- |
| `thread` | In-process worker thread, shared `sys.settrace` deadline, read-only module proxies | Local interactive notebooks | `timeout_seconds` |
| `subprocess` | Fresh OS child process with stripped API-key env, cross-platform Windows/GPU support, and Linux `RLIMIT_AS` memory cap | CI pipelines and local automation | `max_memory_mb`, `timeout_seconds` |
| `docker` | Ephemeral non-root Docker container (`--network=none`, `--read-only`, `--pids-limit=64`, `--user`, `--tmpfs /tmp`, `--memory`, read-only bind mounts on read-only intents) | Self-hosted multi-user APIs | `docker_image`, `max_memory_mb`, `timeout_seconds` |
| `e2b` | Remote cloud microVM (`e2b_code_interpreter` with `allow_internet_access=False`) | Managed SaaS sandboxes | `E2B_API_KEY`, `timeout_seconds` |
| `modal` | Ephemeral remote serverless sandbox (`modal` with `block_network=True`, `memory`, guaranteed cleanup) | Scalable burst compute | Modal CLI auth, `max_memory_mb`, `timeout_seconds` |

All out-of-process backends (`subprocess`, `docker`, `e2b`, and `modal`) transfer guest results back to the host using the non-executable `JFW1` JSON and raw numeric-array wire protocol rather than host-side unpickling of untrusted payloads.

## Building the reference Docker sandbox image

A hardened non-root `Dockerfile` is shipped at the repository root. Build the default `jaxforge-sandbox:latest` image locally with:

```bash
docker build -t jaxforge-sandbox:latest .
```

Then configure `execution_backend="docker"` alongside `max_memory_mb` and `timeout_seconds`.

## Custom backend implementations

Any class implementing `execute(...) -> Any` matching `ExecutionBackend` can be injected or tested without modifying `SandboxExecutor`. Before any backend receives code, `SandboxExecutor` runs `CodeValidator.validate()` fail-closed regardless of the selected backend.
