import asyncio
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import jaxforge as jf
from jaxforge.codegen.diff import apply_unified_diff, build_unified_diff
from jaxforge.codegen.parser import CodeParser
from jaxforge.exceptions import JaxForgeApprovalError
from jaxforge.plan import DatasetProfile, GeneratedPlan
from jaxforge.prompts.context_builder import ContextBuilder


class TestPreviewExploreExport:
    @patch("jaxforge.llm.gemini.genai")
    def test_preview_dry_run_approval_gate_and_html(self, mock_genai):
        resp = MagicMock()
        resp.text = json.dumps(
            {
                "intent": "build",
                "code": (
                    "import flax.nnx as nnx\n"
                    "def build_model(rngs):\n"
                    "    return nnx.Linear(4, 2, rngs=rngs)\n"
                ),
                "description": "Single linear layer",
                "warnings": ["check dims"],
            }
        )
        mock_genai.GenerativeModel.return_value.generate_content.return_value = resp

        agent = jf.JaxForge(jf.JaxForgeConfig(gemini_api_key="test-key", auto_approve=False))
        plan = agent.preview("Build a linear layer")
        assert isinstance(plan, GeneratedPlan)
        assert plan.validation_passed is True
        assert agent._current_model is None
        html_out = plan._repr_html_()
        assert "Jax Forge preview" in html_out
        assert "Single linear layer" in html_out
        assert "check dims" in html_out

        # auto_approve=False blocks unapproved execution
        with pytest.raises(JaxForgeApprovalError, match="auto_approve is False"):
            agent.execute_plan(plan)

        # Rejection callback raises JaxForgeApprovalError without touching _current_model
        with pytest.raises(JaxForgeApprovalError, match="rejected"):
            agent.build("Build a linear layer", approve=lambda _p: False)
        assert agent._current_model is None

        # Explicit approval runs cleanly
        import flax.nnx as nnx

        model = agent.execute_plan(
            plan, runtime_args={"rngs": nnx.Rngs(0)}, approve=lambda _p: True
        )
        assert model is not None
        assert agent._current_model is model

        # dry_run returns GeneratedPlan cleanly
        dry = agent.build("Build a linear layer", dry_run=True)
        assert isinstance(dry, GeneratedPlan)

        # Data intents routed via agent.run() must enforce approve callbacks
        data_resp = MagicMock()
        data_resp.text = json.dumps(
            {
                "intent": "load_data",
                "code": "def load_data():\n    return [1, 2, 3]\n",
                "description": "synthetic list",
            }
        )
        mock_genai.GenerativeModel.return_value.generate_content.return_value = data_resp
        with pytest.raises(JaxForgeApprovalError, match="rejected"):
            agent.run("load dataset from memory", approve=lambda _p: False)
        with pytest.raises(JaxForgeApprovalError, match="auto_approve is False"):
            agent.run("load dataset from memory")
        assert agent.run("load dataset from memory", approve=lambda _p: True) == [1, 2, 3]

    def test_dataset_profile_and_context_injection(self):
        X = np.array([[1.0, np.nan], [3.0, 4.0]])
        y = np.array([0, 1])
        prof = DatasetProfile.from_dataset((X, y))
        text = prof.to_prompt_text()
        assert "supervised_pair" in text
        assert "nan_or_inf_count" in text

        msgs = ContextBuilder.build(
            intent="train",
            user_prompt="Train MLP",
            memory=jf.JaxForge()._memory,
            current_model_state=None,
            dataset_profile=prof,
        )
        assert any("Dataset profile" in str(m["parts"][0]) for m in msgs)

    def test_unified_diff_roundtrip_and_parser(self):
        before = "def build_model(rngs):\n    return 1\n"
        after = "def build_model(rngs):\n    return 2\n"
        diff = build_unified_diff(before, after)
        assert "-    return 1" in diff
        assert "+    return 2" in diff
        assert apply_unified_diff(before, diff) == after

        parsed = CodeParser.extract(
            {"intent": "build", "diff": diff}, "build", previous_code=before
        )
        assert parsed == after.strip()

        # Malformed diff falls back cleanly to complete code when both are returned
        fallback = CodeParser.extract(
            {"intent": "build", "diff": "@@ -1,5 +1,1 @@\n-nope\n", "code": after},
            "build",
            previous_code=before,
        )
        assert fallback == after.strip()

        # Hunk count mismatch and multi-file diffs are rejected
        from jaxforge.exceptions import JaxForgeLLMError

        with pytest.raises(JaxForgeLLMError, match="count mismatch"):
            apply_unified_diff(before, "@@ -1,9 +1,1 @@\n-def build_model(rngs):\n")
        with pytest.raises(JaxForgeLLMError, match="Multi-file"):
            apply_unified_diff(
                before,
                diff + "--- a/other.py\n+++ b/other.py\n@@ -1,1 +1,1 @@\n-x\n+y\n",
            )

        # Diff schema does not force full code to be required
        diff_schema = ContextBuilder.get_schema("build", allow_diff=True)
        assert "code" not in diff_schema["required"]

        # Streaming iterators are NOT consumed by DatasetProfile.from_dataset
        stream = iter([1, 2, 3])
        stream_prof = DatasetProfile.from_dataset(stream)
        assert stream_prof.summary["value"]["streaming"] is True
        assert next(stream) == 1

    @patch("jaxforge.llm.gemini.genai")
    def test_explore_selects_highest_scoring_candidate_and_export(self, mock_genai, tmp_path):
        c1 = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "def train_model(model, dataset, epochs=1, learning_rate=1e-3):\n"
                        "    return 'm1', {'accuracy': 0.72, 'loss': 0.5}\n"
                    ),
                    "description": "trial 1",
                }
            )
        )
        c2 = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "def train_model(model, dataset, epochs=1, learning_rate=1e-3):\n"
                        "    return 'm2', {'accuracy': 0.94, 'loss': 0.1}\n"
                    ),
                    "description": "trial 2",
                }
            )
        )
        c3 = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "def train_model(model, dataset, epochs=1, learning_rate=1e-3):\n"
                        "    return 'm3', {'accuracy': 0.85, 'loss': 0.2}\n"
                    ),
                    "description": "trial 3",
                }
            )
        )
        mock_genai.GenerativeModel.return_value.generate_content.side_effect = [c1, c2, c3]

        agent = jf.JaxForge(jf.JaxForgeConfig(gemini_api_key="test-key", max_retries=1))
        agent._current_model = "base"
        X = np.ones((4, 2), dtype=np.float32)
        y = np.zeros((4,), dtype=np.int32)
        exp = agent.explore("Train model", dataset=(X, y), metric="accuracy", candidates=3)
        assert exp.best_candidate.index == 2
        assert exp.best_candidate.score == 0.94
        assert agent._current_model == "m2"
        assert "m2" in agent.show_code()
        assert agent.explain() == "trial 2"
        assert agent.usage_summary()["calls"] == 3
        assert "total_latency_ms" in jf.JaxForge().usage_summary()

        # Build + export standalone project (must export winning candidate m2, not losing m3!)
        agent._last_build_code = (
            "import flax.nnx as nnx\n"
            "def build_model(rngs):\n"
            "    return nnx.Linear(2, 2, rngs=rngs)\n"
        )
        pkg_root = agent.export_project(tmp_path / "pkg_out", package_name="demo_pkg")
        assert (pkg_root / "pyproject.toml").exists()
        assert (pkg_root / "src" / "demo_pkg" / "model.py").exists()
        train_exported = (pkg_root / "src" / "demo_pkg" / "train.py").read_text(encoding="utf-8")
        assert "m2" in train_exported and "m3" not in train_exported
        assert (pkg_root / "tests" / "test_smoke.py").exists()

    @patch("jaxforge.llm.gemini.genai")
    def test_async_wrappers_work(self, mock_genai):
        build_resp = MagicMock(
            text=json.dumps(
                {
                    "intent": "build",
                    "code": "import flax.nnx as nnx\ndef build_model(rngs): return 42\n",
                    "description": "async ok",
                }
            )
        )
        train_resp = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "def train_model(model, dataset=None, epochs=1, learning_rate=1e-3):\n"
                        "    return model, {'accuracy': 0.9}\n"
                    ),
                    "description": "async train",
                }
            )
        )
        eval_resp = MagicMock(
            text=json.dumps(
                {
                    "intent": "evaluate",
                    "code": "def evaluate_model(model, dataset=None): return {'accuracy': 0.95}\n",
                    "description": "async eval",
                }
            )
        )
        mock_genai.GenerativeModel.return_value.generate_content.side_effect = [
            build_resp,
            build_resp,
            build_resp,
            train_resp,
            eval_resp,
            build_resp,
            build_resp,
        ]
        agent = jf.JaxForge(jf.JaxForgeConfig(gemini_api_key="test-key"))

        assert callable(jf.apreview) and callable(jf.aexecute_plan) and callable(jf.abuild)

        async def _run():
            plan = await agent.apreview("Build 42", diff_mode=False)
            assert plan.intent == "build"
            assert await agent.aexecute_plan(plan) == 42
            val = await agent.abuild("Build 42")
            assert val == 42
            mod = await agent.amodify("Modify 42", use_diff=False)
            assert mod == 42
            trained, tmetrics = await agent.atrain("Train 42")
            assert trained == 42 and tmetrics["accuracy"] == 0.9
            emetrics = await agent.aevaluate("Eval 42")
            assert emetrics["accuracy"] == 0.95
            # Concurrent async operations serialize cleanly via session lock
            c1, c2 = await asyncio.gather(agent.abuild("Build A"), agent.abuild("Build B"))
            assert c1 == 42 and c2 == 42

        asyncio.run(_run())

    def test_execute_plan_auto_args_for_flax_equinox_zero_arg_train_and_eval(self):
        from jaxforge.mcp_server import tool_run_sandboxed_jax

        agent = jf.JaxForge(jf.JaxForgeConfig(api_key="test-key", auto_approve=True))

        # 1. Flax NNX build plan without explicit runtime_args (matches README/Quickstart)
        flax_plan = GeneratedPlan(
            intent="build",
            code=(
                "import flax.nnx as nnx\n"
                "def build_model(rngs):\n"
                "    return nnx.Linear(4, 2, rngs=rngs)\n"
            ),
            description="Flax MLP",
            provider="google",
            model_name="gemini-3.1-pro",
        )
        model = agent.execute_plan(flax_plan)
        assert model is not None
        assert agent._current_model is model

        # 2. Train and evaluate plans auto-inject self._current_model
        train_plan = GeneratedPlan(
            intent="train",
            code=(
                "def train_model(model, dataset=None, epochs=5, learning_rate=1e-3):\n"
                "    return (model, {'loss': 0.1, 'has_model': model is not None})\n"
            ),
            description="Train",
            provider="google",
            model_name="gemini-3.1-pro",
        )
        trained, metrics = agent.execute_plan(train_plan)
        assert type(trained).__name__ == "Linear" and metrics["has_model"] is True
        assert agent._current_model is trained

        eval_plan = GeneratedPlan(
            intent="evaluate",
            code=(
                "def evaluate_model(model, dataset=None):\n"
                "    return {'accuracy': 1.0, 'has_model': model is not None}\n"
            ),
            description="Eval",
            provider="google",
            model_name="gemini-3.1-pro",
        )
        eval_out = agent.execute_plan(eval_plan)
        assert eval_out["has_model"] is True

        # 3. Equinox-style build_model(key) and zero-arg build_model() work in execute_plan & MCP
        eqx_code = (
            "import jax\n"
            "def build_model(key):\n"
            "    return tuple(int(x) for x in jax.random.uniform(key, (2,)).shape)\n"
        )
        eqx_plan = GeneratedPlan(
            intent="build",
            code=eqx_code,
            description="Equinox-style key model",
            provider="google",
            model_name="gemini-3.1-pro",
            framework="equinox",
        )
        assert agent.execute_plan(eqx_plan) == (2,)
        mcp_eqx = tool_run_sandboxed_jax(eqx_code, intent="build")
        assert mcp_eqx["ok"] is True and mcp_eqx["result_repr"] == "(2,)"

        zero_plan = GeneratedPlan(
            intent="build",
            code="def build_model():\n    return 'zero-arg-ok'\n",
            description="Zero-arg model",
            provider="google",
            model_name="gemini-3.1-pro",
        )
        assert agent.execute_plan(zero_plan) == "zero-arg-ok"

    @patch("jaxforge.llm.gemini.genai")
    def test_modify_after_train_diff_insert_explore_nan_scalars_and_profile(self, mock_genai):
        import warnings

        # 1. apply_unified_diff pure-insertion hunk places lines AFTER old_start (no off-by-one)
        orig = "line1\nline2\nline3\n"
        patch_ins = "--- a/model.py\n+++ b/model.py\n@@ -2,0 +3,1 @@\n+inserted\n"
        assert apply_unified_diff(orig, patch_ins) == "line1\nline2\ninserted\nline3\n"

        # 2. DatasetProfile handles complex arrays without ComplexWarning, bounds large
        # non-contiguous arrays, and sanitizes keys
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cprof = DatasetProfile.from_dataset({"bad\nkey" + "x" * 80: np.array([1 + 2j, 3 + 4j])})
            assert not any("ComplexWarning" in w.category.__name__ for w in caught)
            sole_key = next(iter(cprof.summary))
            assert "\n" not in sole_key and len(sole_key) <= 64
            assert cprof.summary[sole_key]["complex"] is True
        big_nc = np.zeros((400, 400), dtype=np.float32).T
        big_prof = DatasetProfile.from_dataset(big_nc)
        assert big_prof.summary["value"]["sampled"] is True
        assert big_prof.summary["value"]["shape"] == [400, 400]

        # 3. modify() after train() diffs against build_model, NOT train_model
        build_code = "def build_model(rngs):\n    return 1\n"
        train_code = (
            "def train_model(model, dataset=None, epochs=1, learning_rate=1e-3):\n"
            "    return model, {'accuracy': 0.8}\n"
        )
        mod_diff = build_unified_diff(build_code, "def build_model(rngs):\n    return 2\n")
        mock_genai.GenerativeModel.return_value.generate_content.side_effect = [
            MagicMock(
                text=json.dumps(
                    {"intent": "build", "code": build_code, "description": "initial build"}
                )
            ),
            MagicMock(
                text=json.dumps(
                    {"intent": "train", "code": train_code, "description": "train run"}
                )
            ),
            MagicMock(
                text=json.dumps(
                    {"intent": "build", "diff": mod_diff, "description": "modified build"}
                )
            ),
        ]
        agent = jf.JaxForge(jf.JaxForgeConfig(gemini_api_key="test-key", max_retries=1))
        assert agent.build("Build model") == 1
        agent.train("Train model", dataset=None)
        assert agent.modify("Change return to 2") == 2

        # 4. explore() rejects NaN winning over finite scores, accepts np.float32,
        # propagates JaxForgeApprovalError, and isolates losing trials from tracker
        t1 = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "def train_model(model, dataset, epochs=1, learning_rate=1e-3):\n"
                        "    return 'nan_model', {'accuracy': float('nan')}\n"
                    ),
                    "description": "nan trial",
                }
            )
        )
        t2 = MagicMock(
            text=json.dumps(
                {
                    "intent": "train",
                    "code": (
                        "import numpy as np\n"
                        "def train_model(model, dataset, epochs=1, learning_rate=1e-3):\n"
                        "    return 'np_model', {'accuracy': np.float32(0.91)}\n"
                    ),
                    "description": "np scalar trial",
                }
            )
        )
        mock_genai.GenerativeModel.return_value.generate_content.side_effect = [t1, t2]
        exp_agent = jf.JaxForge(jf.JaxForgeConfig(gemini_api_key="test-key", max_retries=1))
        exp_agent._current_model = "base"
        exp = exp_agent.explore("Train", dataset=(np.ones((2, 2)), np.zeros((2,))), candidates=2)
        assert exp.best_candidate.model == "np_model"
        assert exp.best_model == "np_model"
        assert exp.best_candidate.score == pytest.approx(0.91, rel=1e-5)
        assert len(exp_agent._tracker.records) == 1  # type: ignore[attr-defined]

        # DatasetProfile none/list/scalar branches
        assert DatasetProfile.from_dataset(None).to_prompt_text() == ""
        list_prof = DatasetProfile.from_dataset([1, 2, 3])
        assert list_prof.summary["value"]["shape"] == [3]
        scalar_prof = DatasetProfile.from_dataset(42)
        assert scalar_prof.summary["value"]["type"] == "int"

        with pytest.raises(ValueError, match="integer"):
            exp_agent.explore("Train", dataset=None, candidates=True)

        # Approval rejection in explore propagates JaxForgeApprovalError immediately
        mock_genai.GenerativeModel.return_value.generate_content.side_effect = [t2]
        with pytest.raises(JaxForgeApprovalError):
            exp_agent.explore(
                "Train", dataset=None, candidates=2, approve=lambda _p: False
            )
