"""Small classified request metadata carried through vLLM's existing channel.

ChatCompletionRequest.vllm_xargs becomes SamplingParams.extra_args in vLLM.
The transport is flat because HTTP xargs accepts only scalar/list values.
Neither the scheduler nor the engine core needs the raw HTTP body or torch.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import time
from pathlib import Path
from typing import Any

from .classifier import CHECKPOINT_SHA256, FEATURE_NAMES, ClassifierInputError, features_from_body, features_from_preprocessed, get_classifier

SCHEMA = "flexkv.request_metadata.v1"
BINARY_REGIONS = ("agent", "request")
SOURCE_REGIONS = ("agent", "chat", "code", "qa")
PREFIX = "flexkv_"
FIELDS = frozenset(("flexkv_schema", "flexkv_region", "flexkv_label_source", "flexkv_features",
                    "flexkv_probability", "flexkv_classifier_sha256",
                    "flexkv_classification_elapsed_ms", "flexkv_structural_features_ms",
                    "flexkv_mlp_inference_ms"))


class RequestMetadataError(ValueError):
    """Request metadata is absent, contradictory or incompatible with the mode."""


def normalize_region(label: str, regions: Sequence[str] = BINARY_REGIONS) -> str:
    if not isinstance(label, str):
        raise RequestMetadataError("The explicit region label must be a string.")
    allowed = tuple(regions)
    if allowed not in (BINARY_REGIONS, SOURCE_REGIONS):
        if len(set(allowed)) != len(allowed) or set(allowed) not in (set(BINARY_REGIONS), set(SOURCE_REGIONS)):
            raise RequestMetadataError("Configured regions must be the two binary labels or four source labels.")
    normalized = label.strip().lower()
    normalized = "request" if normalized == "ordinary" else normalized
    if normalized not in allowed:
        raise RequestMetadataError(f"Region {normalized!r} is not allowed; expected one of {allowed}.")
    return normalized


def _finite_features(values: Any) -> tuple[float, ...] | None:
    if values is None:
        return None
    if (not isinstance(values, (list, tuple)) or len(values) != len(FEATURE_NAMES)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in values)):
        raise RequestMetadataError("Audit features must contain exactly eight finite numeric values.")
    if values[0] not in (0, 1) or any(v < 0 for v in values):
        raise RequestMetadataError("Eight audit inputs must be nonnegative and has_tools must be boolean-valued.")
    if any(float(values[i]) != int(values[i]) for i in (1, 5, 6, 7)):
        raise RequestMetadataError("Message, token and character counts must be integer-valued.")
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class RequestMetadata:
    region: str
    label_source: str
    features: tuple[float, ...] | None = None
    probability: float | None = None
    checkpoint_sha256: str | None = None
    schema: str = SCHEMA
    classification_elapsed_ms: float | None = None
    structural_features_ms: float | None = None
    mlp_inference_ms: float | None = None


def _validate(metadata: RequestMetadata, regions: Sequence[str]) -> RequestMetadata:
    if metadata.schema != SCHEMA:
        raise RequestMetadataError("Unsupported FlexKV request metadata schema.")
    region = normalize_region(metadata.region, regions)
    features = _finite_features(metadata.features)
    if metadata.label_source not in ("classifier", "explicit"):
        raise RequestMetadataError("label_source must be classifier or explicit.")
    probability = metadata.probability
    elapsed = metadata.classification_elapsed_ms
    if (elapsed is not None and (isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(float(elapsed)) or elapsed < 0)):
        raise RequestMetadataError("Classification elapsed milliseconds must be finite and nonnegative.")
    for name in ("structural_features_ms", "mlp_inference_ms"):
        value = getattr(metadata, name)
        if value is not None and (isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or value < 0):
            raise RequestMetadataError(f"{name} must be finite and nonnegative.")
    if metadata.label_source == "classifier":
        if set(regions) != set(BINARY_REGIONS):
            raise RequestMetadataError("The binary MLP cannot produce four source labels.")
        if (features is None or isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(float(probability)) or not 0 <= probability <= 1
                or metadata.checkpoint_sha256 != CHECKPOINT_SHA256):
            raise RequestMetadataError("Classifier metadata requires eight inputs, a valid probability and the frozen checkpoint SHA256.")
        expected = "agent" if probability >= .5 else "request"
        if region != expected:
            raise RequestMetadataError("Classifier region contradicts its probability and threshold.")
    elif (probability is not None or metadata.checkpoint_sha256 is not None or elapsed is not None
          or metadata.structural_features_ms is not None or metadata.mlp_inference_ms is not None):
        raise RequestMetadataError("Explicit labels must not claim classifier probabilities or checkpoint provenance.")
    return RequestMetadata(region, metadata.label_source, features, probability,
                           metadata.checkpoint_sha256,
                           classification_elapsed_ms=float(elapsed) if elapsed is not None else None,
                           structural_features_ms=metadata.structural_features_ms,
                           mlp_inference_ms=metadata.mlp_inference_ms)


def prepare_metadata(body: Mapping[str, Any] | None = None, *, label: str | None = None,
                     regions: Sequence[str] = BINARY_REGIONS,
                     checkpoint: str | Path | None = None,
                     classifier: Any = None) -> RequestMetadata:
    """Classify visible structure once, or explicitly use an experiment label.

    Four-source experiments require explicit dataset labels. Token-only engine
    requests require an explicit label because tools/message metadata is gone.
    """
    if label is not None:
        features = tuple(features_from_body(body)) if body is not None else None
        return _validate(RequestMetadata(normalize_region(label, regions), "explicit", features), regions)
    if set(regions) != set(BINARY_REGIONS):
        raise RequestMetadataError("Four-source mode requires an explicit agent/chat/code/qa label.")
    if body is None:
        raise RequestMetadataError("Token-only request has no raw body: supply an explicit region label or classify at the HTTP frontend.")
    try:
        features = tuple(features_from_body(body))
    except ClassifierInputError as exc:
        raise RequestMetadataError(str(exc)) from exc
    # HTTP startup supplies its already verified frozen model. Other callers
    # keep the existing checkpoint verification path. Neither path sees truth
    # labels or uses a different feature extractor/model/threshold.
    classifier = get_classifier(checkpoint) if classifier is None else classifier
    probability = classifier.probability_from_features(features)
    label = "agent" if probability >= classifier.threshold else "request"
    return _validate(RequestMetadata(label, "classifier", features, probability, CHECKPOINT_SHA256), regions)


def prepare_metadata_from_preprocessed(body: Mapping[str, Any], prompt_text: str,
                                       prompt_token_ids: Sequence[int], *,
                                       regions: Sequence[str] = BINARY_REGIONS,
                                       classifier: Any) -> RequestMetadata:
    """Classify after native preprocessing and before engine admission.

    The total covers only added feature extraction, MLP and metadata validation;
    native rendering/tokenization have already completed and are not included.
    """
    started = time.perf_counter()
    try:
        features = tuple(features_from_preprocessed(body, prompt_text, prompt_token_ids))
    except ClassifierInputError as exc:
        raise RequestMetadataError(str(exc)) from exc
    features_done = time.perf_counter()
    probability = classifier.probability_from_features(features)
    inference_done = time.perf_counter()
    label = "agent" if probability >= classifier.threshold else "request"
    metadata = _validate(RequestMetadata(
        label, "classifier", features, probability, CHECKPOINT_SHA256,
        structural_features_ms=(features_done-started)*1000,
        mlp_inference_ms=(inference_done-features_done)*1000), regions)
    return replace(metadata, classification_elapsed_ms=(time.perf_counter()-started)*1000)


def metadata_to_extra_args(metadata: RequestMetadata, existing: Mapping[str, Any] | None = None,
                           *, regions: Sequence[str] = BINARY_REGIONS) -> dict[str, Any]:
    metadata = _validate(metadata, regions)
    if existing is not None and not isinstance(existing, Mapping):
        raise RequestMetadataError("Existing extra_args/vllm_xargs must be a mapping.")
    result = dict(existing or {})
    if any(not isinstance(k, str) for k in result):
        raise RequestMetadataError("extra_args/vllm_xargs keys must be strings.")
    collisions = [k for k in result if k.startswith(PREFIX)]
    if collisions:
        raise RequestMetadataError("Refusing to overwrite existing FlexKV metadata: " + ", ".join(sorted(collisions)))
    result.update(flexkv_schema=SCHEMA, flexkv_region=metadata.region, flexkv_label_source=metadata.label_source)
    if metadata.features is not None:
        result["flexkv_features"] = list(metadata.features)
    if metadata.probability is not None:
        result["flexkv_probability"] = metadata.probability
        result["flexkv_classifier_sha256"] = metadata.checkpoint_sha256
    if metadata.classification_elapsed_ms is not None:
        result["flexkv_classification_elapsed_ms"] = metadata.classification_elapsed_ms
    if metadata.structural_features_ms is not None:
        result["flexkv_structural_features_ms"] = metadata.structural_features_ms
    if metadata.mlp_inference_ms is not None:
        result["flexkv_mlp_inference_ms"] = metadata.mlp_inference_ms
    return result


def metadata_from_extra_args(extra_args: Mapping[str, Any] | None,
                             *, regions: Sequence[str] = BINARY_REGIONS) -> RequestMetadata:
    if not isinstance(extra_args, Mapping) or "flexkv_region" not in extra_args:
        raise RequestMetadataError("Missing FlexKV region metadata in SamplingParams.extra_args; classify the raw body first or supply an explicit label.")
    if any(not isinstance(k, str) for k in extra_args):
        raise RequestMetadataError("extra_args/vllm_xargs keys must be strings.")
    # This isolated experiment transports the author's source task independently
    # of our capacity label. Its enum is validated by the native UniCache bridge.
    policy_fields = {"flexkv_unicache_type", "flexkv_client_request_id"}
    if "flexkv_client_request_id" in extra_args and (not isinstance(extra_args["flexkv_client_request_id"], str) or not extra_args["flexkv_client_request_id"]):
        raise RequestMetadataError("flexkv_client_request_id must be a nonempty string")
    unknown = {k for k in extra_args if k.startswith(PREFIX)} - FIELDS - policy_fields
    if unknown:
        raise RequestMetadataError("Unknown FlexKV metadata fields: " + ", ".join(sorted(unknown)))
    return _validate(RequestMetadata(extra_args["flexkv_region"], extra_args.get("flexkv_label_source"),
        extra_args.get("flexkv_features"), extra_args.get("flexkv_probability"),
        extra_args.get("flexkv_classifier_sha256"), extra_args.get("flexkv_schema"),
        classification_elapsed_ms=extra_args.get("flexkv_classification_elapsed_ms"),
        structural_features_ms=extra_args.get("flexkv_structural_features_ms"),
        mlp_inference_ms=extra_args.get("flexkv_mlp_inference_ms")), regions)


def payload_with_metadata(payload: Mapping[str, Any], *, label: str | None = None,
                          regions: Sequence[str] = BINARY_REGIONS,
                          checkpoint: str | Path | None = None) -> dict[str, Any]:
    """Copy a chat payload and attach flat xargs without changing messages."""
    metadata = prepare_metadata(payload if "messages" in payload else None,
                                label=label, regions=regions, checkpoint=checkpoint)
    result = dict(payload)
    result["vllm_xargs"] = metadata_to_extra_args(metadata, payload.get("vllm_xargs"), regions=regions)
    return result


def region_from_request(request: Any, *, regions: Sequence[str] = BINARY_REGIONS) -> str:
    """Scheduler-side consumption; never run the classifier or touch tokens."""
    params = getattr(request, "sampling_params", None)
    extra_args = getattr(params, "extra_args", None)
    return metadata_from_extra_args(extra_args, regions=regions).region
