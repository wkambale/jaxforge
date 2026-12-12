import pathlib
import re

import jaxforge

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FORBIDDEN_DASH_RE = re.compile(r"[\u2014\u2013]")
_FORBIDDEN_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_HEADING_AMP_RE = re.compile(r"(?<!\S)&(?!\S)")
_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def _iter_repo_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "CODE_OF_CONDUCT.md",
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "mkdocs.yml",
    ]
    for folder in ("src", "tests", "docs", "examples", ".github"):
        base = REPO_ROOT / folder
        if base.exists():
            files.extend(
                p for p in sorted(base.rglob("*")) if p.is_file() and p.suffix != ".pyc"
            )
    return [f for f in files if f.exists()]


class TestEditorialAndVersionHygiene:
    def test_package_version_matches_pyproject(self):
        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = _VERSION_RE.search(pyproject_text)
        assert match is not None
        assert jaxforge.__version__ == match.group(1)

    def test_no_em_or_en_dashes_or_emojis(self):
        for path in _iter_repo_files():
            text = path.read_text(encoding="utf-8", errors="replace")
            assert not _FORBIDDEN_DASH_RE.search(text), f"Forbidden dash in {path}"
            assert not _FORBIDDEN_EMOJI_RE.search(text), f"Forbidden emoji in {path}"

    def test_markdown_headings_have_no_ampersands_or_trailing_periods(self):
        for path in _iter_repo_files():
            if path.suffix != ".md":
                continue
            in_code_fence = False
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("```"):
                    in_code_fence = not in_code_fence
                    continue
                if in_code_fence or not line.startswith("#"):
                    continue
                assert not _HEADING_AMP_RE.search(line), f"Ampersand in heading of {path}: {line}"
                assert not line.rstrip().endswith("."), f"Trailing period in {path}: {line}"

    def test_workflows_pin_commit_shas_and_declare_permissions(self):
        uses_re = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
        pinned_sha_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
        workflows_dir = REPO_ROOT / ".github" / "workflows"
        workflow_files = sorted(workflows_dir.glob("*.yml"))
        assert len(workflow_files) >= 3
        for wf in workflow_files:
            text = wf.read_text(encoding="utf-8")
            assert "\npermissions:\n" in text, f"Missing top-level permissions in {wf}"
            for line in text.splitlines():
                match = uses_re.match(line)
                if match:
                    ref = match.group(1)
                    assert pinned_sha_re.match(ref), f"Unpinned action '{ref}' in {wf}"

    def test_oss_readiness_files_gitignore_and_prompt_copy(self):
        required_files = [
            "SECURITY.md",
            "CODE_OF_CONDUCT.md",
            "Dockerfile",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/ISSUE_TEMPLATE/bug_report.md",
            ".github/ISSUE_TEMPLATE/feature_request.md",
        ]
        for rel_path in required_files:
            assert (REPO_ROOT / rel_path).is_file(), f"Missing required OSS file: {rel_path}"

        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "jaxforge_checkpoints/" in gitignore
        assert "jaxforge_runs/" in gitignore

        from jaxforge.prompts.system_prompt import VISUALIZE_DATA_SYSTEM_PROMPT

        assert "Natives" not in VISUALIZE_DATA_SYSTEM_PROMPT

        for example_name in (
            "01_build_basic_mlp.py",
            "02_build_and_train_mnist.py",
            "03_conversation_refinement.py",
            "04_save_and_load.py",
        ):
            text = (REPO_ROOT / "examples" / example_name).read_text(encoding="utf-8")
            assert "gemini_api_key" not in text
            assert '"dummy"' not in text

    def test_documented_quickstart_and_contract_smoke(self, tmp_path, monkeypatch):
        from jaxforge import JaxForge, JaxForgeConfig
        from jaxforge.llm.base import AbstractLLM
        from jaxforge.mcp_server import tool_validate_jax_code

        cfg = JaxForgeConfig(model_name="gemini:gemini-3.1-flash")
        assert cfg.resolve_provider() == "google"
        assert cfg.resolve_model_id() == "gemini-3.1-flash"

        valid_res = tool_validate_jax_code("def build_model():\n    return 1\n", intent="build")
        assert valid_res == {
            "valid": True,
            "intent": "build",
            "message": "Validation passed.",
        }
        invalid_res = tool_validate_jax_code("import os\ndef build_model():\n    return 1\n")
        assert invalid_res["valid"] is False
        assert invalid_res["intent"] == "build"
        assert "error" in invalid_res

        class _QuickstartMockLLM(AbstractLLM):
            def is_available(self) -> bool:
                return True

            def generate(self, system_prompt, contents, response_schema=None):
                return {
                    "intent": "build",
                    "code": (
                        "import flax.nnx as nnx\n\n"
                        "def build_model(rngs: nnx.Rngs):\n"
                        "    return nnx.Linear(4, 2, rngs=rngs)\n"
                    ),
                    "description": "Quickstart linear classifier",
                    "warnings": [],
                }

        agent = JaxForge(JaxForgeConfig(api_key="test-key"))
        monkeypatch.setattr(agent, "_get_llm", lambda: _QuickstartMockLLM())
        plan = agent.preview("Build a 4-layer MLP for 28x28 digit classification")
        model = agent.execute_plan(plan)
        assert type(model).__name__ == "Linear"

        out_dir = agent.export_project(tmp_path / "exported_classifier", package_name="demo_pkg")
        assert (out_dir / "README.md").is_file()
        assert (out_dir / "pyproject.toml").is_file()
        assert (out_dir / "src" / "demo_pkg" / "model.py").is_file()
