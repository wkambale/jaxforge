"""Pluggable execution backends: in-process thread, OS subprocess (rlimit), Docker, E2B, Modal."""

from __future__ import annotations

import base64
import inspect
import io
import json
import math
import os
import pickle
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np

from jaxforge.codegen.validator import (
    BANNED_ATTRIBUTES,
    BANNED_MODULE_PREFIXES,
    BANNED_NUMPY_ATTRIBUTES,
    INTENT_ALLOWED_IMPORTS,
    CodeValidator,
)
from jaxforge.exceptions import JaxForgeConfigError, JaxForgeExecutionError
from jaxforge.sandbox.namespace import get_execution_namespace

_RESULT_MARKER = "__JAXFORGE_RESULT_B64__:"
_WIRE_MAGIC = b"JFW1:"
_MAX_WIRE_BYTES = 100 * 1024 * 1024

_SAFE_UNPICKLE_BUILTINS = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "slice",
        "complex",
        "bytes",
        "bytearray",
        "str",
        "int",
        "float",
        "bool",
        "range",
    }
)
_SAFE_UNPICKLE_EXACT: frozenset[tuple[str, str]] = frozenset(
    {
        ("_codecs", "encode"),
        ("collections", "OrderedDict"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
    }
)


class _RestrictedUnpickler(pickle.Unpickler):
    """Confined unpickler enforcing an exact (module, name) allowlist."""

    def find_class(self, module: str, name: str) -> Any:
        if "." in name:
            raise pickle.UnpicklingError(
                f"Blocked dotted attribute traversal '{module}.{name}'."
            )
        if module == "builtins":
            if name in _SAFE_UNPICKLE_BUILTINS:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Blocked unpickling of builtin '{name}'.")
        if (module, name) in _SAFE_UNPICKLE_EXACT:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Blocked unpickling of untrusted class '{module}.{name}'."
        )


def _reconstruct_nnx_from_leaves(
    leaves: list[Any],
    code: str,
    intent: str,
    timeout_seconds: float = 15.0,
) -> Any:
    """Rehydrate an nnx.Module from raw numeric leaf arrays inside a timeout-bounded namespace."""
    if intent != "build":
        raise RuntimeError(
            f"Refusing host NNX leaf reconstruction outside 'build' intent (got '{intent}')."
        )
    if not code:
        raise RuntimeError("Cannot reconstruct nnx.Module without validated build code.")
    CodeValidator.validate(code, "build")

    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    ns = get_execution_namespace(intent="build", allowed_dirs=())

    def _build_host_skeleton() -> Any:
        exec(code, ns)
        build_fn = ns.get("build_model")
        if not callable(build_fn):
            raise RuntimeError("Cannot reconstruct nnx.Module without build_model in code.")
        return build_fn(nnx.Rngs(0))

    host_m = _run_with_timeout(_build_host_skeleton, timeout_seconds)
    graphdef, state = nnx.split(host_m)
    treedef = jax.tree_util.tree_structure(state)
    restored = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in leaves])
    return nnx.merge(graphdef, restored)


def _reconstruct_nnx_envelope(
    obj: Any, code: str, intent: str, timeout_seconds: float = 15.0
) -> Any:
    """Rehydrate ('__jaxforge_nnx_leaves__', leaves) envelopes safely."""
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and obj[0] == "__jaxforge_nnx_leaves__"
        and isinstance(obj[1], list)
    ):
        return _reconstruct_nnx_from_leaves(
            obj[1], code=code, intent=intent, timeout_seconds=timeout_seconds
        )
    if isinstance(obj, tuple):
        return tuple(
            _reconstruct_nnx_envelope(
                item, code=code, intent=intent, timeout_seconds=timeout_seconds
            )
            for item in obj
        )
    return obj


def _decode_wire_obj(
    val: Any, code: str, intent: str, timeout_seconds: float = 15.0
) -> Any:
    """Decode non-executable JSON wire payloads back into Python/NumPy/NNX objects."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, list):
        return [_decode_wire_obj(item, code, intent, timeout_seconds) for item in val]
    if isinstance(val, dict):
        tag = val.get("__jf_t__")
        if tag == "float_special":
            return float(val["v"])
        if tag == "bytes":
            return base64.b64decode(val["b64"])
        if tag == "tuple":
            return tuple(
                _decode_wire_obj(item, code, intent, timeout_seconds) for item in val["items"]
            )
        if tag == "list":
            return [_decode_wire_obj(item, code, intent, timeout_seconds) for item in val["items"]]
        if tag == "set":
            return {_decode_wire_obj(item, code, intent, timeout_seconds) for item in val["items"]}
        if tag == "dict":
            return {
                _decode_wire_obj(k, code, intent, timeout_seconds): _decode_wire_obj(
                    v, code, intent, timeout_seconds
                )
                for k, v in val["items"]
            }
        if tag == "ndarray":
            dt = np.dtype(str(val["dtype"]))
            if dt.hasobject or dt.kind == "O":
                raise ValueError("Object-dtype arrays are blocked in sandbox wire protocol.")
            raw = base64.b64decode(val["b64"])
            shape = tuple(int(d) for d in val["shape"])
            return np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        if tag == "nnx_leaves":
            leaves = [
                _decode_wire_obj(leaf, code, intent, timeout_seconds) for leaf in val["leaves"]
            ]
            return _reconstruct_nnx_from_leaves(
                leaves, code=code, intent=intent, timeout_seconds=timeout_seconds
            )
        return {
            k: _decode_wire_obj(v, code, intent, timeout_seconds) for k, v in val.items()
        }
    raise ValueError(f"Unsupported wire value type: {type(val).__name__}")


def _decode_wire_bytes(
    data: bytes, code: str = "", intent: str = "build", timeout_seconds: float = 15.0
) -> Any:
    """Deserialize a JFW1 non-executable JSON+ndarray wire payload safely."""
    if len(data) > _MAX_WIRE_BYTES:
        raise JaxForgeExecutionError(
            f"Sandbox output payload exceeds maximum size of {_MAX_WIRE_BYTES} bytes.",
            code=code,
        )
    if not data.startswith(_WIRE_MAGIC):
        raise JaxForgeExecutionError(
            "Sandbox output payload does not use the safe JFW1 wire format.",
            code=code,
        )
    try:
        parsed = json.loads(data[len(_WIRE_MAGIC) :].decode("utf-8"))
        return _decode_wire_obj(parsed, code=code, intent=intent, timeout_seconds=timeout_seconds)
    except Exception as e:
        raise JaxForgeExecutionError(
            f"Failed to deserialize sandbox result safely: {e}",
            code=code,
        ) from e


def _safe_pickle_loads(
    data: bytes, code: str = "", intent: str = "build", timeout_seconds: float = 15.0
) -> Any:
    """Deserialize sandbox output safely, preferring JFW1 wire format or strict unpickler."""
    if data.startswith(_WIRE_MAGIC):
        return _decode_wire_bytes(data, code=code, intent=intent, timeout_seconds=timeout_seconds)
    if len(data) > _MAX_WIRE_BYTES:
        raise JaxForgeExecutionError(
            f"Sandbox output payload exceeds maximum size of {_MAX_WIRE_BYTES} bytes.",
            code=code,
        )
    try:
        raw_obj = _RestrictedUnpickler(io.BytesIO(data)).load()
        return _reconstruct_nnx_envelope(
            raw_obj, code=code, intent=intent, timeout_seconds=timeout_seconds
        )
    except Exception as e:
        raise JaxForgeExecutionError(
            f"Failed to deserialize sandbox result safely: {e}",
            code=code,
        ) from e


def _encode_remote_payload(
    code: str,
    intent: str,
    fn_name: str,
    call_args: dict[str, Any],
) -> str:
    if intent not in INTENT_ALLOWED_IMPORTS:
        raise JaxForgeExecutionError(f"Unknown sandbox intent: '{intent}'", code=code)
    allowed = sorted(INTENT_ALLOWED_IMPORTS[intent])
    try:
        raw = pickle.dumps(
            {
                "code": code,
                "intent": intent,
                "fn_name": fn_name,
                "call_args": call_args,
                "allowed_imports": allowed,
                "banned_prefixes": sorted(BANNED_MODULE_PREFIXES),
                "banned_attrs": sorted(BANNED_ATTRIBUTES | BANNED_NUMPY_ATTRIBUTES),
            }
        )
    except Exception as e:
        raise JaxForgeExecutionError(
            f"Runtime arguments cannot be serialized for isolated backend: {e}",
            code=code,
        ) from e
    return base64.b64encode(raw).decode("ascii")


_WIRE_ENCODE_SNIPPET = (
    "def _jf_encode(v, _nnx=None, _jax=None, _np=None):\n"
    "    if v is None or isinstance(v, (bool, int, str)):\n"
    "        return v\n"
    "    if isinstance(v, float):\n"
    "        if math.isfinite(v):\n"
    "            return v\n"
    "        return {'__jf_t__': 'float_special', 'v': repr(v)}\n"
    "    if isinstance(v, bytes):\n"
    "        return {'__jf_t__': 'bytes', 'b64': base64.b64encode(v).decode('ascii')}\n"
    "    if isinstance(v, tuple):\n"
    "        return {'__jf_t__': 'tuple', 'items': [_jf_encode(i, _nnx, _jax, _np) for i in v]}\n"
    "    if isinstance(v, list):\n"
    "        return {'__jf_t__': 'list', 'items': [_jf_encode(i, _nnx, _jax, _np) for i in v]}\n"
    "    if isinstance(v, set):\n"
    "        return {'__jf_t__': 'set', 'items': [_jf_encode(i, _nnx, _jax, _np) for i in v]}\n"
    "    if isinstance(v, dict):\n"
    "        return {'__jf_t__': 'dict', 'items': [\n"
    "            [_jf_encode(k, _nnx, _jax, _np), _jf_encode(val, _nnx, _jax, _np)]\n"
    "            for k, val in v.items()\n"
    "        ]}\n"
    "    if _np is not None and isinstance(v, _np.generic):\n"
    "        return _jf_encode(v.item(), _nnx, _jax, _np)\n"
    "    _is_arr = _np is not None and (\n"
    "        isinstance(v, _np.ndarray)\n"
    "        or (hasattr(v, 'shape') and hasattr(v, 'dtype') and hasattr(v, '__array__'))\n"
    "    )\n"
    "    if _is_arr:\n"
    "        arr = _np.ascontiguousarray(_np.asarray(v))\n"
    "        if arr.dtype.hasobject or arr.dtype.kind == 'O':\n"
    "            raise ValueError('Object-dtype arrays cannot be returned from sandbox.')\n"
    "        return {\n"
    "            '__jf_t__': 'ndarray',\n"
    "            'dtype': str(arr.dtype),\n"
    "            'shape': list(arr.shape),\n"
    "            'b64': base64.b64encode(arr.tobytes()).decode('ascii'),\n"
    "        }\n"
    "    if _nnx is not None and isinstance(v, _nnx.Module):\n"
    "        _st = _nnx.state(v)\n"
    "        _lvs = [\n"
    "            _jf_encode(_np.asarray(x), _nnx, _jax, _np)\n"
    "            for x in _jax.tree_util.tree_leaves(_st)\n"
    "        ]\n"
    "        return {'__jf_t__': 'nnx_leaves', 'leaves': _lvs}\n"
    "    raise TypeError(f'Unsupported isolated sandbox return type: {type(v).__name__}')\n"
)


def _build_self_contained_runner(
    payload_b64: str,
    out_file: str | None = None,
    result_marker: str | None = None,
) -> str:
    """Build a self-contained proxied Python runner emitting non-executable JFW1 wire output."""
    marker = result_marker or _RESULT_MARKER
    sink_stmt = (
        f"    with open({out_file!r}, 'wb') as _f:\n        _f.write(_out_bytes)\n"
        if out_file
        else (
            "    sys.stdout.write('\\n' + "
            f"{marker!r} + base64.b64encode(_out_bytes).decode('ascii') + '\\n')\n"
        )
    )
    indented_enc = "\n".join("    " + ln for ln in _WIRE_ENCODE_SNIPPET.splitlines()) + "\n"
    return (
        "def _jf_main():\n"
        "    import base64, builtins, json, math, pickle, sys, types, weakref\n"
        f"    _payload = pickle.loads(base64.b64decode({payload_b64!r}))\n"
        "    _allowed = set(_payload['allowed_imports'])\n"
        "    _banned_prefixes = tuple(_payload['banned_prefixes'])\n"
        "    _banned_attrs = set(_payload['banned_attrs'])\n"
        "    _blocked_mod_attrs = {\n"
        "        'sys','os','io','builtins','subprocess','pathlib','shutil',\n"
        "        'socket','ctypes','importlib','pickle','marshal','tempfile',\n"
        "        'glob','multiprocessing'\n"
        "    }\n"
        "    _blocked_val_mods = (\n"
        "        'os','posix','nt','sys','io','subprocess','pathlib','etils.epath',\n"
        "        'shutil','importlib','pickle','marshal','ctypes','socket','urllib',\n"
        "        'http','tempfile','glob'\n"
        "    )\n"
        "    _proxy_state = weakref.WeakKeyDictionary()\n"
        "    def _bad_path(p):\n"
        "        if any(seg.startswith('_') for seg in p.split('.') if seg):\n"
        "            return True\n"
        "        return any(p == b or p.startswith(b + '.') for b in _banned_prefixes)\n"
        "    class _MiniProxy(types.ModuleType):\n"
        "        def __init__(self, target, overrides=None, blocked=()):\n"
        "            super().__init__(target.__name__)\n"
        "            _proxy_state[self] = (target, dict(overrides or {}), frozenset(blocked))\n"
        "        def __getattr__(self, name):\n"
        "            if (\n"
        "                name.startswith('_')\n"
        "                or name in _blocked_mod_attrs\n"
        "                or name in _banned_attrs\n"
        "            ):\n"
        "                raise AttributeError(f'Attribute {name!r} is blocked in sandbox.')\n"
        "            target, overrides, blocked = _proxy_state[self]\n"
        "            dotted = f'{target.__name__}.{name}'\n"
        "            if name in blocked or _bad_path(dotted):\n"
        "                raise AttributeError(f'Attribute {name!r} is blocked in sandbox.')\n"
        "            if name in overrides:\n"
        "                return overrides[name]\n"
        "            attr = getattr(target, name)\n"
        "            if isinstance(attr, types.ModuleType):\n"
        "                if isinstance(attr, _MiniProxy):\n"
        "                    return attr\n"
        "                aroot = attr.__name__.split('.')[0]\n"
        "                if aroot not in _allowed or _bad_path(attr.__name__):\n"
        "                    raise AttributeError(\n"
        "                        f'Module {attr.__name__!r} is blocked in sandbox.'\n"
        "                    )\n"
        "                return _MiniProxy(attr)\n"
        "            amod = getattr(attr, '__module__', '') or ''\n"
        "            if any(amod == p or amod.startswith(p + '.') for p in _blocked_val_mods):\n"
        "                raise AttributeError(f'Attribute {name!r} is blocked in sandbox.')\n"
        "            return attr\n"
        "        def __setattr__(self, k, v):\n"
        "            raise AttributeError('Sandbox module proxies are read-only.')\n"
        "        def __delattr__(self, k):\n"
        "            raise AttributeError('Sandbox module proxies are read-only.')\n"
        "    _safe_mods = {}\n"
        "    _raw_mods = {}\n"
        "    for _alias, _pkg in (('jax','jax'),('jnp','jax.numpy'),('flax','flax'),\n"
        "            ('nnx','flax.nnx'),('optax','optax'),('np','numpy')):\n"
        "        try:\n"
        "            _m = builtins.__import__(_pkg, fromlist=['*'])\n"
        "            _raw_mods[_alias] = _m\n"
        "        except ImportError:\n"
        "            pass\n"
        "    if 'np' in _raw_mods:\n"
        "        _raw_np = _raw_mods['np']\n"
        "        def _safe_np_load(file, *a, allow_pickle=False, **kw):\n"
        "            if allow_pickle or (len(a) >= 2 and bool(a[1])):\n"
        "                raise PermissionError('allow_pickle=True is blocked.')\n"
        "            if len(a) < 2:\n"
        "                kw['allow_pickle'] = False\n"
        "            return _raw_np.load(file, *a, **kw)\n"
        "        _safe_mods['numpy'] = _MiniProxy(_raw_np, overrides={'load': _safe_np_load})\n"
        "    if 'jnp' in _raw_mods:\n"
        "        _safe_mods['jax.numpy'] = _MiniProxy(_raw_mods['jnp'])\n"
        "    if 'jax' in _raw_mods:\n"
        "        _ov = {'numpy': _safe_mods['jax.numpy']} if 'jax.numpy' in _safe_mods else {}\n"
        "        _blk = ('profiler', 'distributed', 'config')\n"
        "        _safe_mods['jax'] = _MiniProxy(_raw_mods['jax'], overrides=_ov, blocked=_blk)\n"
        "    if 'nnx' in _raw_mods:\n"
        "        _safe_mods['flax.nnx'] = _MiniProxy(_raw_mods['nnx'])\n"
        "    if 'flax' in _raw_mods:\n"
        "        _ov = {'nnx': _safe_mods['flax.nnx']} if 'flax.nnx' in _safe_mods else {}\n"
        "        _safe_mods['flax'] = _MiniProxy(_raw_mods['flax'], overrides=_ov)\n"
        "    if 'optax' in _raw_mods:\n"
        "        _safe_mods['optax'] = _MiniProxy(_raw_mods['optax'])\n"
        "    def _safe_imp(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "        if level != 0:\n"
        "            raise ImportError('Relative imports are not allowed.')\n"
        "        root = name.split('.')[0]\n"
        "        if root not in _allowed or _bad_path(name):\n"
        "            raise ImportError(f'Import {name!r} is not allowed.')\n"
        "        for sym in (fromlist or ()):\n"
        "            if (\n"
        "                sym == '*'\n"
        "                or sym.startswith('_')\n"
        "                or sym in _banned_attrs\n"
        "                or sym in _blocked_mod_attrs\n"
        "                or _bad_path(f'{name}.{sym}')\n"
        "            ):\n"
        "                raise ImportError(f'Import {sym!r} is not allowed.')\n"
        "        if root in _safe_mods:\n"
        "            if '.' in name and name not in _safe_mods:\n"
        "                builtins.__import__(name, globals, locals, (), level)\n"
        "            if not fromlist:\n"
        "                return _safe_mods[root]\n"
        "            if name in _safe_mods:\n"
        "                return _safe_mods[name]\n"
        "            cur = _safe_mods[root]\n"
        "            for part in name.split('.')[1:]:\n"
        "                cur = getattr(cur, part)\n"
        "            return cur\n"
        "        mod = builtins.__import__(name, globals, locals, fromlist, level)\n"
        "        return _MiniProxy(mod) if isinstance(mod, types.ModuleType) else mod\n"
        "    _safe_builtins = {\n"
        "        k: getattr(builtins, k) for k in (\n"
        "            'print','range','len','enumerate','zip','map','filter','sorted','reversed',\n"
        "            'min','max','sum','abs','round','int','float','str','bool','list','dict',\n"
        "            'tuple','set','isinstance','hasattr','repr','True','False','None',\n"
        "            '__build_class__','Exception','ValueError','TypeError','RuntimeError',\n"
        "            'KeyError','PermissionError'\n"
        "        ) if hasattr(builtins, k)\n"
        "    }\n"
        "    _safe_builtins['__import__'] = _safe_imp\n"
        "    _ns = {'__builtins__': _safe_builtins, '__name__': 'jaxforge_sandbox'}\n"
        "    for _alias, _pkg in (('jax','jax'),('jnp','jax.numpy'),('flax','flax'),\n"
        "            ('nnx','flax.nnx'),('optax','optax'),('np','numpy')):\n"
        "        if _pkg in _safe_mods:\n"
        "            _ns[_alias] = _safe_mods[_pkg]\n"
        "    exec(_payload['code'], _ns)\n"
        "    _res = _ns[_payload['fn_name']](**_payload['call_args'])\n"
        + indented_enc
        + "    _encoded = _jf_encode(\n"
        + "        _res, _raw_mods.get('nnx'), _raw_mods.get('jax'), _raw_mods.get('np')\n"
        + "    )\n"
        + f"    _out_bytes = {_WIRE_MAGIC!r} + json.dumps(\n"
        + "        _encoded, allow_nan=False\n"
        + "    ).encode('utf-8')\n"
        + sink_stmt
        + "_jf_main()\n"
    )


def _decode_stdout_result(
    stdout_text: str,
    code: str,
    intent: str,
    marker: str | None = None,
    timeout_seconds: float = 15.0,
) -> Any:
    expected_marker = marker or _RESULT_MARKER
    for line in reversed(stdout_text.splitlines()):
        if line.startswith(expected_marker):
            b64_part = line[len(expected_marker) :].strip()
            raw = base64.b64decode(b64_part)
            return _decode_wire_bytes(
                raw, code=code, intent=intent, timeout_seconds=timeout_seconds
            )
    raise JaxForgeExecutionError(
        "Isolated sandbox completed without emitting a valid result payload.",
        code=code,
    )


class _SandboxTimeoutError(BaseException):
    """Unrecoverable timeout raised inside the sandbox so except Exception cannot swallow it."""


def _run_with_timeout(fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Execute ``fn`` in a daemon worker thread enforced by trace deadlines and join timeout."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    result_box: list[Any] = []
    error_box: list[BaseException] = []
    deadline = time.monotonic() + timeout_seconds

    def _trace_deadline(frame: FrameType, event: str, arg: Any) -> Any:
        if time.monotonic() > deadline:
            raise _SandboxTimeoutError(f"Execution timed out after {timeout_seconds}s")
        return _trace_deadline

    def _target() -> None:
        sys.settrace(_trace_deadline)
        try:
            result_box.append(fn())
        except BaseException as exc:
            error_box.append(exc)
        finally:
            sys.settrace(None)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout=timeout_seconds + 0.5)
    if worker.is_alive():
        raise _SandboxTimeoutError(f"Execution timed out after {timeout_seconds}s")
    if error_box:
        raise error_box[0]
    return result_box[0]


def safe_repr(obj: Any, timeout_seconds: float = 2.0, max_chars: int = 4096) -> str:
    """Compute a timeout-bounded, truncated repr() so untrusted __repr__ cannot hang the host."""
    try:
        rendered = str(_run_with_timeout(lambda: repr(obj), timeout_seconds))
    except _SandboxTimeoutError:
        return f"<{type(obj).__name__}: repr timed out>"
    except Exception as exc:
        return f"<{type(obj).__name__}: repr failed ({type(exc).__name__})>"
    if len(rendered) > max_chars:
        return rendered[:max_chars] + "... [truncated]"
    return rendered


class ExecutionBackend(ABC):
    """Interface for sandboxed JAX code execution environments."""

    @abstractmethod
    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        """Validate and run ``fn_name(**call_args)`` inside this backend."""
        ...


class ThreadSandboxBackend(ExecutionBackend):
    """Low-latency isolated namespace executed in a daemon thread with trace deadline."""

    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        if max_memory_mb is not None:
            warnings.warn(
                "ThreadSandboxBackend cannot enforce max_memory_mb; use subprocess or docker.",
                RuntimeWarning,
                stacklevel=2,
            )
        deadline = time.monotonic() + timeout_seconds
        namespace = get_execution_namespace(intent=intent, allowed_dirs=allowed_dirs)
        try:
            _run_with_timeout(lambda: exec(code, namespace), timeout_seconds)
        except (_SandboxTimeoutError, TimeoutError, Exception) as e:
            tb = traceback.format_exc()
            raise JaxForgeExecutionError(
                f"Code failed during definition phase: {e}\n\n{tb}",
                code=code,
                attempts=1,
            ) from e

        if fn_name not in namespace:
            raise JaxForgeExecutionError(
                f"Function '{fn_name}' not found in namespace after exec. "
                "This is a validator bug; please report it.",
                code=code,
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise JaxForgeExecutionError(
                f"Execution timed out after {timeout_seconds}s",
                code=code,
                attempts=1,
            )
        try:
            return _run_with_timeout(lambda: namespace[fn_name](**call_args), remaining)
        except (_SandboxTimeoutError, TimeoutError, Exception) as e:
            tb = traceback.format_exc()
            raise JaxForgeExecutionError(
                f"Function '{fn_name}' raised an error during execution:\n"
                f"{type(e).__name__}: {e}\n\nTraceback:\n{tb}",
                code=code,
                attempts=1,
            ) from e


_SUBPROCESS_PASSTHROUGH_ENV_VARS: tuple[str, ...] = (
    "PATH",
    "PYTHONPATH",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "LOCALAPPDATA",
    "USERPROFILE",
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "JAX_PLATFORMS",
    "XLA_FLAGS",
    "ROCM_PATH",
    "VIRTUAL_ENV",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
)
_READ_ONLY_DOCKER_INTENTS: frozenset[str] = frozenset({"build", "evaluate", "load", "analyze_data"})


def _build_subprocess_env(tmp_dir: str) -> dict[str, str]:
    """Build a minimal subprocess env preserving OS/GPU vars without leaking API keys."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": tmp_dir,
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    for key in _SUBPROCESS_PASSTHROUGH_ENV_VARS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


class SubprocessSandboxBackend(ExecutionBackend):
    """OS-process isolation enforcing CPU/memory rlimits and hard subprocess timeout."""

    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        CodeValidator.validate(code, intent)
        resolved_dirs = [
            str(Path(d).resolve())
            for d in (allowed_dirs if allowed_dirs is not None else (Path.cwd(),))
        ]
        runner = (
            "import base64, json, math, pickle, sys\n"
            "from pathlib import Path\n"
            "try:\n"
            "    import resource\n"
            "except ImportError:\n"
            "    resource = None\n"
            "from jaxforge.sandbox.namespace import get_execution_namespace\n"
            "payload = pickle.loads(Path(sys.argv[1]).read_bytes())\n"
            "ns = get_execution_namespace(intent=payload['intent'], "
            "allowed_dirs=tuple(payload['allowed_dirs']))\n"
            "mem_mb = payload.get('max_memory_mb')\n"
            "if mem_mb:\n"
            "    if resource is None:\n"
            "        sys.stderr.write('JAXFORGE_RLIMIT_UNSUPPORTED\\n')\n"
            "    else:\n"
            "        limit = int(mem_mb) * 1024 * 1024\n"
            "        applied_as = False\n"
            "        applied_any = False\n"
            "        vsz_bytes = 0\n"
            "        try:\n"
            "            for ln in Path('/proc/self/status').read_text().splitlines():\n"
            "                if ln.startswith('VmSize:'):\n"
            "                    vsz_bytes = int(ln.split()[1]) * 1024\n"
            "                    break\n"
            "        except OSError:\n"
            "            vsz_bytes = 0\n"
            "        rlim_as = getattr(resource, 'RLIMIT_AS', None)\n"
            "        if rlim_as is not None and vsz_bytes > 0:\n"
            "            try:\n"
            "                _, hard = resource.getrlimit(rlim_as)\n"
            "                target_as = vsz_bytes + limit\n"
            "                eff = (\n"
            "                    target_as\n"
            "                    if hard == resource.RLIM_INFINITY\n"
            "                    else min(target_as, hard)\n"
            "                )\n"
            "                resource.setrlimit(rlim_as, (eff, hard))\n"
            "                applied_as = True\n"
            "                applied_any = True\n"
            "            except (ValueError, OSError):\n"
            "                pass\n"
            "        for rlim_name in ('RLIMIT_DATA', 'RLIMIT_RSS'):\n"
            "            rlim = getattr(resource, rlim_name, None)\n"
            "            if rlim is None:\n"
            "                continue\n"
            "            try:\n"
            "                _, hard = resource.getrlimit(rlim)\n"
            "                eff = limit if hard == resource.RLIM_INFINITY else min(limit, hard)\n"
            "                resource.setrlimit(rlim, (eff, hard))\n"
            "                applied_any = True\n"
            "            except (ValueError, OSError):\n"
            "                continue\n"
            "        if not applied_any:\n"
            "            sys.stderr.write('JAXFORGE_RLIMIT_UNSUPPORTED\\n')\n"
            "        elif not applied_as:\n"
            "            sys.stderr.write('JAXFORGE_RLIMIT_SOFT\\n')\n"
            "exec(payload['code'], ns)\n"
            "res = ns[payload['fn_name']](**payload['call_args'])\n"
            "import flax.nnx as _nnx, jax as _jax, numpy as _np\n"
            + _WIRE_ENCODE_SNIPPET
            + f"Path(sys.argv[2]).write_bytes({_WIRE_MAGIC!r} + "
            "json.dumps(_jf_encode(res, _nnx, _jax, _np), allow_nan=False).encode('utf-8'))\n"
        )
        with tempfile.TemporaryDirectory(prefix="jaxforge_subproc_") as tmp:
            in_path = Path(tmp) / "in.pkl"
            out_path = Path(tmp) / "out.pkl"
            try:
                in_path.write_bytes(
                    pickle.dumps(
                        {
                            "code": code,
                            "intent": intent,
                            "fn_name": fn_name,
                            "call_args": call_args,
                            "allowed_dirs": resolved_dirs,
                            "max_memory_mb": max_memory_mb,
                        }
                    )
                )
            except Exception as e:
                raise JaxForgeExecutionError(
                    f"Runtime arguments cannot be serialized for subprocess backend: {e}",
                    code=code,
                ) from e

            try:
                proc = subprocess.run(  # noqa: S603
                    [sys.executable, "-c", runner, str(in_path), str(out_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    env=_build_subprocess_env(tmp),
                )
            except subprocess.TimeoutExpired as e:
                raise JaxForgeExecutionError(
                    f"Subprocess execution timed out after {timeout_seconds}s",
                    code=code,
                    attempts=1,
                ) from e

            if "JAXFORGE_RLIMIT_UNSUPPORTED" in proc.stderr:
                warnings.warn(
                    "OS memory rlimit could not be enforced on this platform.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif "JAXFORGE_RLIMIT_SOFT" in proc.stderr:
                warnings.warn(
                    "Strict mmap/virtual memory rlimit (RLIMIT_AS) is unavailable on this "
                    "platform; only soft RLIMIT_DATA/RLIMIT_RSS limits were applied.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if proc.returncode != 0:
                raise JaxForgeExecutionError(
                    f"Subprocess execution failed (exit {proc.returncode}):\n{proc.stderr}",
                    code=code,
                    attempts=1,
                )
            if not out_path.exists():
                raise JaxForgeExecutionError(
                    "Subprocess exited cleanly without writing output payload.",
                    code=code,
                    attempts=1,
                )
            return _decode_wire_bytes(
                out_path.read_bytes(), code=code, intent=intent, timeout_seconds=timeout_seconds
            )


class DockerSandboxBackend(ExecutionBackend):
    """Isolated container backend running validated code in a hardened Python container."""

    def __init__(self, image: str = "jaxforge-sandbox:latest"):
        self._image = image

    def build_command(
        self,
        work_dir: Path,
        timeout_seconds: float,
        max_memory_mb: int | None,
        allowed_dirs: tuple[Path | str, ...] | None = None,
        intent: str = "train",
    ) -> list[str]:
        mem_flag = f"{max_memory_mb or 2048}m"
        uid_gid = (
            f"{os.getuid()}:{os.getgid()}"
            if hasattr(os, "getuid") and hasattr(os, "getgid") and os.getuid() != 0
            else "65532:65532"
        )
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=256m",  # noqa: S108
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            f"--user={uid_gid}",
            f"--memory={mem_flag}",
            f"--stop-timeout={max(1, math.ceil(timeout_seconds))}",
            "-e",
            "HOME=/tmp",
            "-e",
            "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "-v",
            f"{work_dir}:/workspace:rw",
        ]
        read_only = intent in _READ_ONLY_DOCKER_INTENTS
        for extra_dir in allowed_dirs or ():
            resolved = Path(extra_dir).resolve()
            resolved_str = str(resolved)
            if "," in resolved_str:
                raise JaxForgeConfigError(
                    f"Docker mount path cannot contain commas: {resolved_str!r}"
                )
            if resolved.exists():
                mount_spec = f"type=bind,source={resolved_str},target={resolved_str}"
                if read_only:
                    mount_spec += ",readonly"
                cmd.extend(["--mount", mount_spec])
        cmd.extend(
            [
                "-w",
                "/workspace",
                self._image,
                "python",
                "/workspace/run_sandbox.py",
            ]
        )
        return cmd

    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        CodeValidator.validate(code, intent)
        payload_b64 = _encode_remote_payload(code, intent, fn_name, call_args)
        with tempfile.TemporaryDirectory(prefix="jaxforge_docker_") as tmp:
            work_dir = Path(tmp)
            out_file = "/workspace/out.pkl"
            script = _build_self_contained_runner(payload_b64, out_file=out_file)
            (work_dir / "run_sandbox.py").write_text(script, encoding="utf-8")
            cmd = self.build_command(
                work_dir,
                timeout_seconds,
                max_memory_mb,
                allowed_dirs=allowed_dirs,
                intent=intent,
            )
            try:
                proc = subprocess.run(  # noqa: S603
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds + 10,
                )
            except FileNotFoundError as e:
                raise JaxForgeConfigError(
                    "Docker backend selected, but 'docker' executable was not found on PATH."
                ) from e
            except subprocess.TimeoutExpired as e:
                raise JaxForgeExecutionError(
                    f"Docker execution timed out after {timeout_seconds}s",
                    code=code,
                    attempts=1,
                ) from e
            if proc.returncode != 0:
                raise JaxForgeExecutionError(
                    f"Docker execution failed:\n{proc.stderr}",
                    code=code,
                    attempts=1,
                )
            host_out = work_dir / "out.pkl"
            if not host_out.exists():
                raise JaxForgeExecutionError(
                    "Docker container exited without producing output payload.",
                    code=code,
                    attempts=1,
                )
            return _decode_wire_bytes(
                host_out.read_bytes(), code=code, intent=intent, timeout_seconds=timeout_seconds
            )


class E2BSandboxBackend(ExecutionBackend):
    """Firecracker microVM backend delegating execution to e2b_code_interpreter."""

    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        try:
            from e2b_code_interpreter import Sandbox
        except ImportError as e:
            raise JaxForgeConfigError(
                "E2B backend selected, but e2b-code-interpreter is not installed. "
                "Install with: pip install 'jaxforge[e2b]'."
            ) from e
        CodeValidator.validate(code, intent)
        if allowed_dirs:
            warnings.warn(
                "E2BSandboxBackend runs remotely and does not mount local allowed_dirs.",
                RuntimeWarning,
                stacklevel=2,
            )
        if max_memory_mb is not None:
            warnings.warn(
                "E2BSandboxBackend does not support per-call max_memory_mb overrides.",
                RuntimeWarning,
                stacklevel=2,
            )
        payload_b64 = _encode_remote_payload(code, intent, fn_name, call_args)
        marker = f"__JAXFORGE_RESULT_{secrets.token_hex(16)}__:"
        runner_script = _build_self_contained_runner(
            payload_b64, out_file=None, result_marker=marker
        )
        sb_kwargs: dict[str, Any] = {"timeout": max(1, math.ceil(timeout_seconds))}
        try:
            sig = inspect.signature(Sandbox)
            if "allow_internet_access" in sig.parameters:
                sb_kwargs["allow_internet_access"] = False
        except (TypeError, ValueError):
            pass
        with Sandbox(**sb_kwargs) as sandbox:
            execution = sandbox.run_code(runner_script)
            if getattr(execution, "error", None):
                raise JaxForgeExecutionError(
                    f"E2B sandbox error: {execution.error.name}: {execution.error.value}",
                    code=code,
                    attempts=1,
                )
            logs = getattr(execution, "logs", None)
            stdout_chunks = getattr(logs, "stdout", None) if logs is not None else None
            stdout_text = (
                "\n".join(stdout_chunks)
                if isinstance(stdout_chunks, list)
                else str(getattr(execution, "text", "") or "")
            )
            return _decode_stdout_result(
                stdout_text,
                code=code,
                intent=intent,
                marker=marker,
                timeout_seconds=timeout_seconds,
            )


class ModalSandboxBackend(ExecutionBackend):
    """Serverless remote GPU/TPU sandbox backend delegating execution to Modal."""

    _cached_image: Any = None
    _image_lock: threading.Lock = threading.Lock()

    @classmethod
    def _get_image(cls, modal_mod: Any) -> Any:
        with cls._image_lock:
            if cls._cached_image is None:
                cls._cached_image = modal_mod.Image.debian_slim().pip_install(
                    "jax", "flax", "optax", "numpy"
                )
            return cls._cached_image

    def execute(
        self,
        code: str,
        intent: str,
        fn_name: str,
        call_args: dict[str, Any],
        allowed_dirs: tuple[Path | str, ...] | None,
        timeout_seconds: float,
        max_memory_mb: int | None = None,
    ) -> Any:
        try:
            import modal
        except ImportError as e:
            raise JaxForgeConfigError(
                "Modal backend selected, but modal is not installed. "
                "Install with: pip install 'jaxforge[modal]'."
            ) from e
        CodeValidator.validate(code, intent)
        if allowed_dirs:
            warnings.warn(
                "ModalSandboxBackend runs remotely and does not mount local allowed_dirs.",
                RuntimeWarning,
                stacklevel=2,
            )
        payload_b64 = _encode_remote_payload(code, intent, fn_name, call_args)
        marker = f"__JAXFORGE_RESULT_{secrets.token_hex(16)}__:"
        runner_script = _build_self_contained_runner(
            payload_b64, out_file=None, result_marker=marker
        )
        app = modal.App.lookup("jaxforge-sandbox", create_if_missing=True)
        image = self._get_image(modal)
        create_kwargs: dict[str, Any] = {
            "app": app,
            "image": image,
            "timeout": max(1, math.ceil(timeout_seconds)),
            "block_network": True,
        }
        if max_memory_mb is not None:
            create_kwargs["memory"] = max_memory_mb
        sb = modal.Sandbox.create("python", "-c", runner_script, **create_kwargs)
        try:
            sb.wait()
            if sb.returncode != 0:
                raise JaxForgeExecutionError(
                    f"Modal sandbox error:\n{sb.stderr.read()}",
                    code=code,
                    attempts=1,
                )
            return _decode_stdout_result(
                sb.stdout.read(),
                code=code,
                intent=intent,
                marker=marker,
                timeout_seconds=timeout_seconds,
            )
        finally:
            terminate_fn = getattr(sb, "terminate", None)
            if callable(terminate_fn):
                try:
                    terminate_fn()
                except Exception:  # noqa: S110
                    pass


def create_backend(
    name: str = "thread",
    docker_image: str = "jaxforge-sandbox:latest",
) -> ExecutionBackend:
    """Instantiate an ExecutionBackend by configured name."""
    if name == "docker":
        return DockerSandboxBackend(image=docker_image)
    mapping: dict[str, Callable[[], ExecutionBackend]] = {
        "thread": ThreadSandboxBackend,
        "subprocess": SubprocessSandboxBackend,
        "e2b": E2BSandboxBackend,
        "modal": ModalSandboxBackend,
    }
    factory = mapping.get(name)
    if factory is None:
        all_names = sorted([*mapping.keys(), "docker"])
        raise JaxForgeConfigError(
            f"Unknown execution_backend '{name}'. Expected one of: {all_names}."
        )
    return factory()
