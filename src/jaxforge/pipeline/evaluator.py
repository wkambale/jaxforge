"""Pipeline stage helper for model evaluation."""

from typing import Any

from jaxforge.agent import ApprovalCallback, JaxForge


class ModelEvaluator:
    """High-level wrapper around JaxForge evaluation."""

    def __init__(self, agent: JaxForge | None = None):
        self._agent = agent or JaxForge()

    def run(
        self,
        prompt: str,
        dataset: Any = None,
        dry_run: bool = False,
        approve: ApprovalCallback | None = None,
    ) -> Any:
        """Evaluate the active model and return metrics (or GeneratedPlan when dry_run=True)."""
        return self._agent.evaluate(prompt, dataset=dataset, dry_run=dry_run, approve=approve)
