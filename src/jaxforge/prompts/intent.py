"""Word-boundary intent classifier and framework detection for prompts."""

import re

from jaxforge.exceptions import JaxForgeIntentError

_INTENT_RULES: tuple[tuple[str, int, re.Pattern[str]], ...] = (
    (
        "load_data",
        0,
        re.compile(
            r"\b(?:load|read|generate|fetch|synthesize|create)\s+"
            r"(?:the\s+|a\s+|an\s+|synthetic\s+)?(?:data|dataset)\b"
        ),
    ),
    (
        "visualize_data",
        1,
        re.compile(
            r"\b(?:visuali[zs]e|plot|plotting|chart|draw"
            r"|graph(?!\s+(?:neural|network|conv|convolutional|attention|transformer|model|embedding|layer)\b))\b"
        ),
    ),
    (
        "preprocess_data",
        2,
        re.compile(r"\b(?:preprocess|normali[zs]e|standardi[zs]e|clean|reshape|augment|split)\b"),
    ),
    (
        "analyze_data",
        3,
        re.compile(r"\b(?:analy[zs]e|explore|stats?|statistics|summari[zs]e|summary|inspect)\b"),
    ),
    (
        "evaluate",
        4,
        re.compile(r"\b(?:eval|evaluate|test|assess|validate|benchmark)\b"),
    ),
    (
        "train",
        5,
        re.compile(r"\b(?:train|fit|finetune|fine-tune)\b"),
    ),
    (
        "save",
        6,
        re.compile(r"\b(?:save|export)\b"),
    ),
    (
        "load",
        7,
        re.compile(r"\b(?:load|restore)\b"),
    ),
    (
        "build",
        8,
        re.compile(
            r"\b(?:build|create|make|construct|design|define|modify|change|add|remove|update)\b"
        ),
    ),
)


class IntentClassifier:
    """Word-boundary rule-based intent classifier for jaxforge prompts."""

    @staticmethod
    def classify(prompt: str) -> str:
        """Classify a user prompt into a supported jaxforge intent."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise JaxForgeIntentError("Cannot classify an empty prompt.")
        normalized = prompt.lower()
        best: tuple[int, int, str] | None = None
        for intent, priority, pattern in _INTENT_RULES:
            match = pattern.search(normalized)
            if match is not None:
                cand = (match.start(), priority, intent)
                if best is None or cand < best:
                    best = cand
        if best is not None:
            return best[2]
        raise JaxForgeIntentError(
            "Unable to determine operation intent from prompt. "
            "Try an explicit action such as 'build', 'train', 'evaluate', 'save', 'load', "
            "'load data', 'preprocess', 'analyze', or 'plot'."
        )

    @staticmethod
    def detect_framework(prompt: str, default: str = "flax") -> str:
        """Infer preferred JAX modeling framework ('flax' or 'equinox') from prompt."""
        lower = prompt.lower()
        if re.search(r"\b(equinox|eqx|diffrax)\b", lower):
            return "equinox"
        if re.search(r"\b(flax|nnx)\b", lower):
            return "flax"
        return "flax" if default == "auto" else default
