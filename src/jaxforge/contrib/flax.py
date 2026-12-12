"""Flax NNX inspection and abstract shape-evaluation helpers."""

import types
from typing import Any

import flax.nnx as nnx
import jax


def count_parameters(model: Any) -> int:
    """Return the total number of scalar parameters in an NNX module or PyTree."""
    params: Any
    if isinstance(model, nnx.Module):
        params = nnx.state(model, nnx.Param)
    elif isinstance(model, (dict, list, tuple)) or hasattr(model, "size"):
        params = jax.tree_util.tree_leaves(model)
    elif callable(model) and not isinstance(
        model, (types.FunctionType, types.MethodType, types.BuiltinFunctionType)
    ):
        params = jax.tree_util.tree_leaves(model)
    else:
        raise TypeError(
            f"Expected a flax.nnx.Module or PyTree, got {type(model).__name__}."
        )
    total = 0
    for leaf in jax.tree_util.tree_leaves(params):
        if hasattr(leaf, "size"):
            total += int(leaf.size)
    return total


def _collect_submodules(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, nnx.Module):
        for name, value in vars(obj).items():
            if name.startswith("_"):
                continue
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(value, nnx.Module):
                found.append(full)
            elif isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    if isinstance(item, nnx.Module):
                        found.append(f"{full}[{idx}]")
            elif isinstance(value, dict):
                for key, item in value.items():
                    if isinstance(item, nnx.Module):
                        found.append(f"{full}[{key!r}]")
    return found


def summarize_module(model: nnx.Module) -> dict[str, Any]:
    """Return a lightweight structural summary for a ``flax.nnx.Module``."""
    if not isinstance(model, nnx.Module):
        raise TypeError(f"Expected a flax.nnx.Module, got {type(model).__name__}.")
    total_params = count_parameters(model)
    submodules = _collect_submodules(model)
    return {
        "module_type": type(model).__name__,
        "parameter_count": total_params,
        "submodules": sorted(submodules),
    }


def eval_shape_summary(fn: Any, *example_specs: Any) -> dict[str, Any]:
    """Evaluate output shape and dtype via jax.eval_shape without device memory allocation."""
    abstract_out = jax.eval_shape(fn, *example_specs)
    leaves = jax.tree_util.tree_leaves(abstract_out)
    shapes = [
        {"shape": list(leaf.shape), "dtype": str(leaf.dtype)}
        for leaf in leaves
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype")
    ]
    return {"outputs": shapes, "leaf_count": len(leaves)}
