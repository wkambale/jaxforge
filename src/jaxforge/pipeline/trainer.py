"""Pipeline stage helper for training runs and metric tracking."""

from typing import Any

from jaxforge.agent import ApprovalCallback, JaxForge


class ModelTrainer:
    """High-level wrapper around JaxForge training with metric history tracking."""

    def __init__(self, agent: JaxForge | None = None):
        self._agent = agent or JaxForge()
        self.history: list[dict[str, Any]] = []

    def run(
        self,
        prompt: str,
        dataset: Any = None,
        dry_run: bool = False,
        approve: ApprovalCallback | None = None,
    ) -> Any:
        """Execute a training run and record returned metrics."""
        result = self._agent.train(prompt, dataset=dataset, dry_run=dry_run, approve=approve)
        if dry_run:
            return result
        model, metrics = result
        self.history.append(dict(metrics))
        return model, metrics
