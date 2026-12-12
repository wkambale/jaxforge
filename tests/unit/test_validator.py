import pytest

from jaxforge.codegen.validator import CodeValidator
from jaxforge.exceptions import JaxForgeValidationError

VALID_BUILD_CODE = """
import flax.nnx as nnx

def build_model(rngs):
    return nnx.Linear(784, 10, rngs=rngs)
"""


class TestCodeValidator:
    def test_valid_code_passes(self):
        CodeValidator.validate(VALID_BUILD_CODE, "build")  # Should not raise

    def test_missing_required_function_raises(self):
        code = "def wrong_name(rngs):\n    pass"
        with pytest.raises(JaxForgeValidationError, match="build_model"):
            CodeValidator.validate(code, "build")

    def test_banned_import_raises(self):
        code = "import os\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="os"):
            CodeValidator.validate(code, "build")

    def test_banned_builtin_call_raises(self):
        code = "def build_model(rngs):\n    eval('print(1)')"
        with pytest.raises(JaxForgeValidationError, match="eval"):
            CodeValidator.validate(code, "build")

    def test_banned_attribute_access_raises(self):
        code = "def build_model(rngs):\n    x = rngs.__class__"
        with pytest.raises(JaxForgeValidationError, match="__class__"):
            CodeValidator.validate(code, "build")

    def test_syntax_error_raises(self):
        code = "def build_model(rngs):\n    return ("
        with pytest.raises(JaxForgeValidationError, match="syntax"):
            CodeValidator.validate(code, "build")

    def test_too_many_lines_raises(self):
        code = "\n".join(["# line"] * 201) + "\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="lines"):
            CodeValidator.validate(code, "build")

    def test_subprocess_import_raises(self):
        code = "import subprocess\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError):
            CodeValidator.validate(code, "build")

    def test_from_import_whitelist(self):
        code = "from flax.nnx import Linear\ndef build_model(rngs): pass"
        CodeValidator.validate(code, "build")  # Should not raise

    def test_from_import_non_whitelist_raises(self):
        code = "from pathlib import Path\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="pathlib"):
            CodeValidator.validate(code, "build")

    def test_relative_import_raises(self):
        code = "from . import secret\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="Relative imports"):
            CodeValidator.validate(code, "build")

    def test_aliased_banned_builtin_raises(self):
        code = "def build_model(rngs):\n    imp = __import__\n    return imp('os')"
        with pytest.raises(JaxForgeValidationError, match="__import__"):
            CodeValidator.validate(code, "build")

    def test_builtins_name_access_raises(self):
        code = "def build_model(rngs):\n    return __builtins__['eval']"
        with pytest.raises(JaxForgeValidationError, match="__builtins__"):
            CodeValidator.validate(code, "build")

    def test_getattr_name_raises(self):
        code = "def build_model(rngs):\n    return getattr(rngs, '__class__')"
        with pytest.raises(JaxForgeValidationError, match="getattr"):
            CodeValidator.validate(code, "build")

    def test_traceback_frame_attribute_raises(self):
        code = (
            "def build_model(rngs):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as e:\n"
            "        return e.__traceback__.tb_frame.f_back\n"
        )
        with pytest.raises(JaxForgeValidationError, match="not allowed"):
            CodeValidator.validate(code, "build")

    def test_unknown_intent_fails_closed(self):
        code = "def build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="Unknown intent"):
            CodeValidator.validate(code, "unknown_intent")

    def test_top_level_side_effect_raises(self):
        code = "print('side effect')\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="Top-level statement"):
            CodeValidator.validate(code, "build")

    def test_oversized_single_line_code_raises(self):
        code = "def build_model(rngs):\n    x = '" + ("a" * 20001) + "'"
        with pytest.raises(JaxForgeValidationError, match="maximum byte length"):
            CodeValidator.validate(code, "build")

    def test_class_definition_with_init_and_call_passes(self):
        code = (
            "import flax.nnx as nnx\n"
            "class MLP(nnx.Module):\n"
            "    def __init__(self, rngs):\n"
            "        self.linear = nnx.Linear(4, 2, rngs=rngs)\n"
            "    def __call__(self, x):\n"
            "        return self.linear(x)\n"
            "def build_model(rngs):\n"
            "    return MLP(rngs)\n"
        )
        CodeValidator.validate(code, "build")

    def test_allow_pickle_true_raises(self):
        code = (
            "import numpy as np\n"
            "def load_data():\n"
            "    return np.load('x.npy', allow_pickle=True)\n"
        )
        with pytest.raises(JaxForgeValidationError, match="allow_pickle"):
            CodeValidator.validate(code, "load_data")

    def test_orbax_blocked_for_non_checkpoint_intent(self):
        code = "import orbax.checkpoint as ocp\ndef build_model(rngs): pass"
        with pytest.raises(JaxForgeValidationError, match="orbax"):
            CodeValidator.validate(code, "build")

    def test_numpy_fromfile_blocked(self):
        code = "import numpy as np\ndef load_data():\n    return np.fromfile('/etc/passwd')\n"
        with pytest.raises(JaxForgeValidationError, match="fromfile"):
            CodeValidator.validate(code, "load_data")

    def test_submodule_import_from_and_wildcard_blocked(self):
        for bad in (
            "from numpy.ctypeslib import load_library\ndef load_data():\n    return None\n",
            "from numpy.lib.npyio import load\ndef load_data():\n    return None\n",
            "from flax.training.checkpoints import save_checkpoint\n"
            "def build_model(rngs):\n    return None\n",
            "from numpy import *\ndef load_data():\n    return None\n",
            "from numpy import fromfile\ndef load_data():\n    return None\n",
        ):
            with pytest.raises(JaxForgeValidationError):
                CodeValidator.validate(bad, "load_data" if "load_data" in bad else "build")

    def test_format_string_traversal_and_proxy_internals_blocked(self):
        for bad in (
            "import flax.nnx as nnx\n"
            "def build_model(rngs):\n    return '{0.__globals__}'.format(nnx.Linear)\n",
            "import numpy as np\ndef load_data():\n    return np._target.fromfile('/etc/passwd')\n",
        ):
            with pytest.raises(JaxForgeValidationError):
                CodeValidator.validate(bad, "load_data" if "load_data" in bad else "build")

    def test_bare_except_and_baseexception_blocked(self):
        for bad in (
            "def build_model(rngs):\n    try:\n        return 1\n    except:\n        return 2\n",
            "def build_model(rngs):\n"
            "    try:\n        return 1\n    except BaseException:\n        return 2\n",
        ):
            with pytest.raises(JaxForgeValidationError):
                CodeValidator.validate(bad, "build")

    def test_finally_async_and_definition_time_calls_blocked(self):
        # Safe @jax.jit, @dataclass(frozen=True), and eqx.field(static=True) succeed
        good = (
            "from dataclasses import dataclass, field\n"
            "import jax\n"
            "@dataclass(frozen=True)\n"
            "class Cfg:\n"
            "    dim: int = field(default=8)\n"
            "@jax.jit\n"
            "def helper(x):\n"
            "    return x\n"
            "def build_model(rngs, units=16):\n"
            "    return units\n"
        )
        CodeValidator.validate(good, "build")

        bad_snippets = [
            "def build_model(rngs):\n    try:\n        return 1\n    finally:\n        pass\n",
            "def build_model(rngs):\n    async def inner():\n        return 1\n    return 1\n",
            "@print\ndef build_model(rngs):\n    return 1\n",
            "@jax.jit(print(1))\ndef build_model(rngs):\n    return 1\n",
            "def build_model(rngs, x=print('hi')):\n    return 1\n",
            "class M:\n    bad = print('side-effect')\ndef build_model(rngs):\n    return 1\n",
            "class M(int(1)):\n    pass\ndef build_model(rngs):\n    return 1\n",
            "class M:\n    while False:\n        pass\ndef build_model(rngs):\n    return 1\n",
        ]
        import sys

        if sys.version_info >= (3, 11):
            bad_snippets.append(
                "def build_model(rngs):\n"
                "    try:\n        return 1\n    except* ValueError:\n        return 2\n"
            )

        for snippet in bad_snippets:
            with pytest.raises(JaxForgeValidationError):
                CodeValidator.validate(snippet, "build")

    def test_match_class_private_submodules_annotations_and_numpy_io_blocked(self):
        # Safe match pattern on public attributes passes
        good_match = (
            "from dataclasses import dataclass\n"
            "@dataclass\n"
            "class Point:\n"
            "    x: int\n"
            "def build_model(rngs):\n"
            "    p = Point(1)\n"
            "    match p:\n"
            "        case Point(x=val):\n"
            "            return val\n"
            "    return 0\n"
        )
        CodeValidator.validate(good_match, "build")

        bad_cases: list[tuple[str, str]] = [
            (
                "build",
                "import functools\n"
                "def build_model(rngs):\n"
                "    obj = list(functools.singledispatch(lambda x: x).registry.keys())[0]\n"
                "    match functools.singledispatch:\n"
                "        case obj(__globals__=g):\n"
                "            return g\n"
                "    return None\n",
            ),
            ("build", "from jax._src.path import Path\ndef build_model(rngs):\n    return Path\n"),
            ("build", "import jax._src.profiler\ndef build_model(rngs):\n    return 1\n"),
            ("build", "import jax._src.compilation_cache\ndef build_model(rngs):\n    return 1\n"),
            ("build", "import jax.distributed\ndef build_model(rngs):\n    return 1\n"),
            ("build", "import jax.config\ndef build_model(rngs):\n    return 1\n"),
            (
                "build",
                "from equinox._serialisation import tree_serialise_leaves\n"
                "def build_model(rngs):\n    return 1\n",
            ),
            (
                "build",
                "from grain._src.python.data_sources import ArrayRecordDataSource\n"
                "def build_model(rngs):\n    return 1\n",
            ),
            (
                "save",
                "from orbax.checkpoint.checkpointers import StandardCheckpointer\n"
                "def save_model(model, path):\n    return path\n",
            ),
            (
                "visualize_data",
                "from matplotlib.figure import Figure\n"
                "def visualize_data(dataset):\n    return Figure()\n",
            ),
            (
                "visualize_data",
                "from matplotlib.image import imread\n"
                "def visualize_data(dataset):\n    return imread('a.png')\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "def build_model(rngs):\n    return np.fromregex('/etc/passwd', '(.*)', 'U10')\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "def build_model(rngs):\n    np.array([1]).dump('/tmp/pwn.pkl')\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "def build_model(rngs):\n    np.array([1]).tofile('/tmp/pwn.bin')\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "x: np.ones((2,)) = 1\n"
                "def build_model(rngs):\n    return x\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "def build_model(rngs: np.ones((2,))) -> np.zeros((2,)):\n    return 1\n",
            ),
            (
                "build",
                "import numpy as np\n"
                "class M:\n    y: np.ones((2,)) = 1\n"
                "def build_model(rngs):\n    return 1\n",
            ),
            (
                "build",
                "class M:\n    def __del__(self):\n        pass\n"
                "def build_model(rngs):\n    return M()\n",
            ),
            (
                "build",
                "class M:\n    def __reduce__(self):\n        return (int, (1,))\n"
                "def build_model(rngs):\n    return M()\n",
            ),
        ]
        for intent, snippet in bad_cases:
            with pytest.raises(JaxForgeValidationError):
                CodeValidator.validate(snippet, intent)
