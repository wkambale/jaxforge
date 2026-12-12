"""Build and train an MNIST-shaped CNN with Jax Forge."""

import os

import numpy as np

import jaxforge as jf


def _configure_provider() -> bool:
    model_name = os.environ.get("JAXFORGE_MODEL", "gemini-3.1-pro")
    updates: dict[str, object] = {"model_name": model_name}
    if api_key := os.environ.get("JAXFORGE_API_KEY"):
        updates["api_key"] = api_key
    jf.config.set(updates)

    has_key = any(
        os.environ.get(var)
        for var in (
            "JAXFORGE_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
        )
    )
    if not has_key and not model_name.startswith("ollama:"):
        print(
            "Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or "
            "JAXFORGE_MODEL=ollama:<model> to run this example."
        )
        return False
    return True


def main() -> None:
    if not _configure_provider():
        return

    # 1. Build
    jf.build("Build a CNN for MNIST mapping 28x28 grayscale to 10 classes.")

    # Generate synthetic MNIST-shaped data
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 28, 28, 1), dtype=np.float32)
    y = rng.integers(0, 10, size=(100,))

    # 2. Train
    print("Training model...")
    _model, metrics = jf.train("Train for 3 epochs using SGD", dataset=(X, y))

    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
