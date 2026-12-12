"""Build a basic 3-layer MLP with Jax Forge using any configured LLM provider."""

import os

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

    print("Previewing and building model...")
    plan = jf.preview("Build a simple 3-layer MLP with 128 hidden units for 10 classes.")
    print("Plan code:\n", plan.code)
    jf.execute_plan(plan)
    print("Done!")

    print("Explanation:", jf.explain())
    print("\nCode:\n", jf.show_code())


if __name__ == "__main__":
    main()
