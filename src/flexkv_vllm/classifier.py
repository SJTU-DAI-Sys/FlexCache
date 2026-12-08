"""Frozen retrained eight-feature classifier; HTTP-frontend inference on CPU.

Feature extraction follows the training extractor and fixed V4 chat rendering.
Importing this module does not deserialize a model or import torch.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from typing import Any

from .config import runtime_asset

FEATURE_NAMES = (
    "has_tools", "n_assistant_messages", "log_system_chars", "log_message_count",
    "log_content_chars", "n_tool_messages", "tokenized.input_ids", "tokenized.input_text",
)
CHECKPOINT_SHA256 = "4bc89fcfb8be329ac450fd0261c15d2cdd161e3ded1e303112909f4e1020e72e"
DEFAULT_CHECKPOINT = runtime_asset("weights/request_classifier.pt")
_ASSETS = Path(__file__).resolve().parent / "classifier_assets"
_ASSET_SHA256 = {
    "structural.py": "b1225cbee099687efe926e4c86c01af1f69322e30762fe98ec1e584d3051b017",
    "derived_input.py": "f5e248be204b230f14efef7444d4d45f499f90c347bef14958bae9742bf74f82",
    "vendor/deepseek_v4_encoding.py": "582f735bf75ad5fbe2b4a8801d8280a65ff0e41175874249bd62433e78c487ff",
    "vendor/tokenizer.json": "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    "vendor/tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
}


class ClassifierInputError(ValueError):
    """Required online-visible features cannot be obtained from a request."""


class ClassifierIntegrityError(ValueError):
    """The selected frozen model or feature extractor failed verification."""


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _feature_extractor():
    # Verify once at startup and reuse the tokenizer. The deployment manifest
    # independently binds every source and asset in the complete snapshot.
    for name, expected in _ASSET_SHA256.items():
        path = _ASSETS / name
        if not path.is_file() or _sha(path) != expected:
            raise ClassifierIntegrityError(f"Frozen classifier feature asset changed: {name}")
    from .classifier_assets import structural
    from .classifier_assets.derived_input import DerivedInputExtractor
    return structural, DerivedInputExtractor()


def features_from_body(body: Mapping[str, Any] | None) -> list[float]:
    """Eight raw inputs in checkpoint order; never read labels or IDs.

Structural values retain training float32/log1p semantics. The last two inputs
    are unlogged V4 rendered-prompt token and character counts.
    """
    if not isinstance(body, Mapping) or not isinstance(body.get("messages"), list):
        raise ClassifierInputError("Eight-feature MLP requires raw chat messages; token-only input needs explicit-label mode.")
    template = body.get("chat_template_kwargs") or {}
    if (not isinstance(template, Mapping) or template.get("thinking", False) is not False
            or body.get("reasoning_effort") not in (None, "none")):
        raise ClassifierInputError("Frozen eight-feature extraction requires V4 non-thinking chat rendering.")
    structural, renderer = _feature_extractor()
    try:
        vector = structural.extract_features(body, 0).tolist()
        values = dict(zip(structural.FEATURE_NAMES, vector))
        prompt, _ = renderer.render(body, "chat")
        values["tokenized.input_ids"] = len(renderer.tokenizer.encode(prompt, add_special_tokens=False).ids)
        values["tokenized.input_text"] = len(prompt)
        result = [float(values[name]) for name in FEATURE_NAMES]
    except (ValueError, TypeError, KeyError, AssertionError, NotImplementedError) as exc:
        raise ClassifierInputError(f"Cannot extract frozen eight-feature inputs: {exc}") from exc
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ClassifierInputError("Eight finite nonnegative classifier inputs are required.")
    return result


def features_from_preprocessed(body: Mapping[str, Any] | None, prompt_text: str,
                               prompt_token_ids: Sequence[int]) -> list[float]:
    """Reuse native, untruncated V4 rendering; never render or tokenize here.

    The six structural inputs retain the frozen extractor's float32/log1p
    semantics. Native token IDs are trusted typed framework output: obtaining
    their length must not copy or rescan the potentially long token sequence.
    Offline equivalence verification binds this path to the experiment inputs.
    """
    if not isinstance(body, Mapping) or not isinstance(body.get("messages"), list):
        raise ClassifierInputError("Eight-feature MLP requires raw chat messages; token-only input needs explicit-label mode.")
    template = body.get("chat_template_kwargs") or {}
    if (not isinstance(template, Mapping) or template.get("thinking", False) is not False
            or body.get("reasoning_effort") not in (None, "none")):
        raise ClassifierInputError("Frozen eight-feature extraction requires V4 non-thinking chat rendering.")
    if (template.get("enable_thinking", False) is not False
            or template.get("drop_thinking", True) is not True
            or template.get("reasoning_effort") not in (None, "none")
            or set(template) - {"thinking", "enable_thinking", "drop_thinking", "reasoning_effort"}):
        raise ClassifierInputError("Native feature reuse supports only the verified V4 non-thinking template options.")
    if (body.get("add_generation_prompt", True) is not True
            or body.get("continue_final_message", False) is not False
            or body.get("add_special_tokens", False) is not False
            or body.get("chat_template") is not None):
        raise ClassifierInputError("Native feature reuse requires the verified default chat prompt controls.")
    if body.get("truncate_prompt_tokens") is not None:
        raise ClassifierInputError("Native feature reuse requires an untruncated prompt.")
    if not isinstance(prompt_text, str) or not isinstance(prompt_token_ids, (list, tuple)):
        raise ClassifierInputError("Native feature reuse requires rendered text and native token IDs.")
    structural, _ = _feature_extractor()
    try:
        vector = structural.extract_features(body, 0).tolist()
        values = dict(zip(structural.FEATURE_NAMES, vector))
        values["tokenized.input_ids"] = len(prompt_token_ids)
        values["tokenized.input_text"] = len(prompt_text)
        result = [float(values[name]) for name in FEATURE_NAMES]
    except (ValueError, TypeError, KeyError, AssertionError, NotImplementedError) as exc:
        raise ClassifierInputError(f"Cannot extract frozen eight-feature inputs: {exc}") from exc
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ClassifierInputError("Eight finite nonnegative classifier inputs are required.")
    return result


def verify_checkpoint(path: str | Path | None = None) -> Path:
    checkpoint = Path(path if path is not None else DEFAULT_CHECKPOINT).expanduser().resolve()
    if not checkpoint.is_file() or _sha(checkpoint) != CHECKPOINT_SHA256:
        raise ClassifierIntegrityError("Refusing a checkpoint other than the verified retrained eight-feature MLP.")
    return checkpoint


class FrozenRequestClassifier:
    """Validation-selected 8 -> 32 -> 16 -> 1 model, threshold 0.5."""

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        path = verify_checkpoint(checkpoint)
        import numpy as np
        import torch
        from torch import nn
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (tuple(state["feature_names"]) != FEATURE_NAMES or state["n_in"] != 8
                or tuple(state["hidden"]) != (32, 16) or state["threshold"] != .5):
            raise ClassifierIntegrityError("Frozen eight-feature classifier specification is inconsistent.")
        self.checkpoint = path
        self.checkpoint_sha256 = CHECKPOINT_SHA256
        self.feature_names = FEATURE_NAMES
        self.threshold = .5
        # Apply the training float64 transform exactly once, then float32
        # inference. These checkpoint weights have no folded scaler.
        self.median = np.asarray(state["impute_median"], dtype=np.float64)
        self.mean = np.asarray(state["x_mean"], dtype=np.float64)
        self.std = np.asarray(state["x_std"], dtype=np.float64)
        if (any(v.shape != (8,) or not np.isfinite(v).all() for v in (self.median, self.mean, self.std))
                or not (self.std > 0).all()):
            raise ClassifierIntegrityError("Frozen eight-feature preprocessing is inconsistent.")
        dropout = float(state["dropout"])
        self.model = nn.Sequential(nn.Linear(8,32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32,16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16,1)).cpu()
        self.model.load_state_dict({k.removeprefix("net."): v for k,v in state["state_dict"].items()}, strict=True)
        self.model.eval()
        _feature_extractor()

    def probability_from_features(self, features: Sequence[float]) -> float:
        if (not isinstance(features, Sequence) or len(features) != 8
                or any(isinstance(v, bool) or not isinstance(v, (int,float))
                       or not math.isfinite(float(v)) or v < 0 for v in features)):
            raise ClassifierInputError("Exactly eight finite nonnegative numeric classifier inputs are required.")
        import numpy as np
        import torch
        raw = np.asarray(features, dtype=np.float64)
        filled = np.where(np.isnan(raw), self.median, raw)
        normalized = ((filled-self.mean)/self.std).astype(np.float32)
        with torch.inference_mode():
            return float(torch.sigmoid(self.model(torch.from_numpy(normalized).unsqueeze(0))).item())

    def predict_proba(self, body: Mapping[str, Any] | None) -> float:
        return self.probability_from_features(features_from_body(body))

    def classify(self, body: Mapping[str, Any] | None) -> str:
        return "agent" if self.predict_proba(body) >= self.threshold else "request"


@lru_cache(maxsize=4)
def _load_verified(path: str) -> FrozenRequestClassifier:
    return FrozenRequestClassifier(path)


def get_classifier(checkpoint: str | Path | None = None) -> FrozenRequestClassifier:
    return _load_verified(str(verify_checkpoint(checkpoint)))


def classify_request(body: Mapping[str, Any] | None, checkpoint: str | Path | None = None) -> str:
    features = features_from_body(body)
    classifier = get_classifier(checkpoint)
    return "agent" if classifier.probability_from_features(features) >= classifier.threshold else "request"
