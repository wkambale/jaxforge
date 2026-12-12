"""Export generated JAX models and training scripts as standalone Python packages."""

from __future__ import annotations

import ast
import json
import keyword
from pathlib import Path

from jaxforge.codegen.validator import CodeValidator

_PREINJECTED_IMPORT_MAP: dict[str, str] = {
    "jax": "import jax",
    "jnp": "import jax.numpy as jnp",
    "flax": "import flax",
    "nnx": "import flax.nnx as nnx",
    "optax": "import optax",
    "np": "import numpy as np",
    "eqx": "import equinox as eqx",
    "equinox": "import equinox",
    "grain": "import grain",
}


def _sanitize_single_line(text: str) -> str:
    """Collapse control characters and newlines so strings serialize safely."""
    cleaned = " ".join(str(text).replace("\x00", "").splitlines()).strip()
    return cleaned or "Standalone JAX model exported by Jax Forge."


def _ensure_explicit_imports(code: str) -> str:
    """Prepend explicit imports for sandbox-preinjected globals referenced without imports."""
    tree = ast.parse(code)
    bound: set[str] = set()
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                used.add(node.id)
    missing_lines = [
        stmt
        for sym, stmt in _PREINJECTED_IMPORT_MAP.items()
        if sym in used and sym not in bound
    ]
    if not missing_lines:
        return code.rstrip() + "\n"
    return "\n".join(missing_lines) + "\n\n" + code.rstrip() + "\n"


def export_project(
    output_dir: str | Path,
    model_code: str,
    train_code: str | None = None,
    eval_code: str | None = None,
    package_name: str = "generated_model",
    description: str = "Standalone JAX model exported by Jax Forge.",
    framework: str = "flax",
    overwrite: bool = False,
) -> Path:
    """Write validated JAX source files into a clean installable project directory."""
    if (
        not isinstance(package_name, str)
        or not package_name.isidentifier()
        or keyword.iskeyword(package_name)
    ):
        raise ValueError(
            f"package_name must be a valid non-keyword Python identifier, got {package_name!r}"
        )
    if not isinstance(model_code, str) or not model_code.strip():
        raise ValueError("model_code must be a non-empty Python source string.")

    CodeValidator.validate(model_code, "build")
    if train_code:
        CodeValidator.validate(train_code, "train")
    if eval_code:
        CodeValidator.validate(eval_code, "evaluate")

    clean_desc = _sanitize_single_line(description)
    safe_desc_literal = json.dumps(clean_desc)
    model_src = _ensure_explicit_imports(model_code)
    train_src = _ensure_explicit_imports(train_code) if train_code else None
    eval_src = _ensure_explicit_imports(eval_code) if eval_code else None

    combined_src = "\n".join(s for s in (model_src, train_src, eval_src) if s)
    uses_equinox = framework == "equinox" or "equinox" in combined_src
    uses_grain = "import grain" in combined_src or "from grain" in combined_src

    root = Path(output_dir).resolve()
    if not overwrite and (root / "pyproject.toml").exists():
        raise FileExistsError(
            f"Export target '{root}' already contains a pyproject.toml. "
            "Pass overwrite=True to replace existing files."
        )
    pkg_dir = root / "src" / package_name
    tests_dir = root / "tests"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    (pkg_dir / "__init__.py").write_text(
        f"{safe_desc_literal}\n\nfrom {package_name}.model import build_model\n\n"
        '__all__ = ["build_model"]\n',
        encoding="utf-8",
    )
    (pkg_dir / "model.py").write_text(model_src, encoding="utf-8")

    if train_src:
        (pkg_dir / "train.py").write_text(train_src, encoding="utf-8")
    if eval_src:
        (pkg_dir / "eval.py").write_text(eval_src, encoding="utf-8")

    deps = ["jax>=0.4.25", "optax>=0.2.0", "numpy>=1.24.0"]
    if not uses_equinox or "flax" in combined_src:
        deps.insert(1, "flax>=0.9.0")
    if uses_equinox:
        deps.append("equinox>=0.11.0")
    if uses_grain:
        deps.append("grain>=0.2.0")
    deps_toml = json.dumps(deps)

    pyproject = (
        "[build-system]\n"
        'requires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n\n'
        "[project]\n"
        f'name = "{package_name}"\n'
        'version = "0.1.0"\n'
        f"description = {safe_desc_literal}\n"
        'readme = "README.md"\n'
        'requires-python = ">=3.10"\n'
        f"dependencies = {deps_toml}\n\n"
        "[tool.hatch.build.targets.wheel]\n"
        f'packages = ["src/{package_name}"]\n'
    )
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")

    readme = (
        f"# {package_name}\n\n"
        f"{clean_desc}\n\n"
        "## Quickstart\n\n"
        "```bash\n"
        "pip install -e .\n"
        "pytest\n"
        "```\n"
    )
    (root / "README.md").write_text(readme, encoding="utf-8")

    smoke_test = (
        "import inspect\n"
        "import jax\n"
        f"from {package_name}.model import build_model\n\n\n"
        "def test_build_model_smoke():\n"
        "    params = list(inspect.signature(build_model).parameters)\n"
        "    if not params:\n"
        "        model = build_model()\n"
        "    elif params[0] == 'key':\n"
        "        model = build_model(jax.random.PRNGKey(0))\n"
        "    else:\n"
        "        import flax.nnx as nnx\n\n"
        "        model = build_model(nnx.Rngs(0))\n"
        "    assert model is not None\n"
    )
    (tests_dir / "test_smoke.py").write_text(smoke_test, encoding="utf-8")
    return root
