"""Pipeline stage helper for saving and restoring checkpoints."""

from typing import Any

from jaxforge.agent import ApprovalCallback, JaxForge


class ModelExporter:
    """High-level wrapper around JaxForge checkpoint persistence."""

    def __init__(self, agent: JaxForge | None = None):
        self._agent = agent or JaxForge()

    def export(
        self,
        name: str,
        dry_run: bool = False,
        approve: ApprovalCallback | None = None,
    ) -> Any:
        """Save the active model checkpoint under ``name`` inside checkpoint_dir."""
        result = self._agent.save(name, dry_run=dry_run, approve=approve)
        return result if dry_run else str(result)

    def restore(
        self,
        name: str,
        dry_run: bool = False,
        approve: ApprovalCallback | None = None,
    ) -> Any:
        """Load a model checkpoint from ``name`` inside checkpoint_dir."""
        return self._agent.load(name, dry_run=dry_run, approve=approve)
