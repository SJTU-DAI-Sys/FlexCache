# SPDX-License-Identifier: Apache-2.0
"""Execute the published LPC policy/predictor AST with isolated dependencies.

No cache score, refresh interval, trained parameter, or feature is reimplemented
here.  The only shims are the real serving clock and the local location of the
unchanged embedding weights.  No vLLM package or GPU is imported on module load.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections import defaultdict
import copy
from functools import lru_cache, wraps
import hashlib
import math
import os
from pathlib import Path
import statistics
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sortedcontainers import SortedDict

BASE = Path(os.environ.get("LPC_BASE_DIR", str(Path(__file__).resolve().parents[2])))
SOURCE_ROOT = Path(os.environ.get("LPC_AUTHOR_SOURCE", str(BASE / "vendor" / "LPC")))
UPSTREAM_COMMIT = "3e750fa07e76344f9d6614a1cd01e2107f746e93"
EMBEDDING_REVISION = "c007d7ef6fd86656326059b28395a7a03a7c5846"
DEFAULT_EMBEDDING = Path(os.environ.get("LPC_EMBEDDING_PATH", str(BASE / "models" / "multilingual-e5-small")))
DEFAULT_CHECKPOINT = (SOURCE_ROOT / "vllm/benchmarks/checkpoints_lmsys-chat-1m_20"
                      / "lmsys-chat-1m_epoch11_metric_0_5797.pt")
DEFAULT_CHECKPOINT_SHA256 = "51cb4f8d7a22659a2219c055e3660753412741c6352911f1c5440657949287e7"
# The paper's decay rate is .01/second; author code divides by this mean.
DEFAULT_EXP_SCALE_SECONDS = 100.0
PREDICTOR_SOURCE = "vllm/vllm/core/learn_conversation.py"
UPSTREAM_PREDICTOR_SHA256 = "2deb8d18bcf98ec37cbaaf6b7bcddd895ed8578d2904721e8dc78750a72bf02f"
SOURCE_SHA256 = {
    "vllm/vllm/core/evictor.py":
        "9ea993d5fe03df6a463afc1e7ccbfb4daf8130a79b494c5bd884a9659d23d198",
    PREDICTOR_SOURCE: "9a3a40f76334d6d95b86c582d305e7dc1a002e9b0e35e0f7bd32bdff0329b473",
    "vllm/vllm/core/block/prefix_caching_block.py":
        "5487269d1e86a38a92fd9447738572014cf41724c1028d5c12ec4b9eaea00c47",
}

# External LPC_AUTHOR_SOURCE checkouts can still use the exact original file.
if hashlib.sha256((SOURCE_ROOT / PREDICTOR_SOURCE).read_bytes()).hexdigest() == UPSTREAM_PREDICTOR_SHA256:
    SOURCE_SHA256[PREDICTOR_SOURCE] = UPSTREAM_PREDICTOR_SHA256

# Transformers temporarily changes the process-wide default dtype while
# constructing an FP16 encoder.  The two author's model instances must not
# overlap that startup operation with another encoder or FP32 head constructor.
_PREDICTOR_INITIALIZATION_LOCK = threading.RLock()


def _predictor_precision(predictor):
    import torch
    summary = {}
    for name, module, expected in (("encoder", predictor.bert, torch.float16),
                                    ("head", predictor.classifier, torch.float32)):
        counts = defaultdict(int)
        for kind, values in (("parameters", module.parameters()), ("buffers", module.buffers())):
            for tensor in values:
                if tensor.is_floating_point():
                    if tensor.dtype != expected:
                        raise RuntimeError(f"LPC {name} {kind} unexpectedly use {tensor.dtype}; expected {expected}")
                    counts[f"{kind}:{tensor.dtype}"] += tensor.numel()
        summary[name] = dict(counts)
    return summary


def _serialized_predictor_initialization(loader):
    """Serialize startup only; do not cast weights or lock any prediction."""
    @wraps(loader)
    def wrapped(*args, **kwargs):
        import torch
        with _PREDICTOR_INITIALIZATION_LOCK:
            original = torch.get_default_dtype()
            if original != torch.float32:
                raise RuntimeError(f"LPC model construction requires the author's FP32 default, got {original}")
            started = time.monotonic()
            try:
                predictor = loader(*args, **kwargs)
                if torch.get_default_dtype() != original:
                    raise RuntimeError("LPC model construction did not restore the original default dtype")
                precision = _predictor_precision(predictor)
                predictor.upstream_provenance["initialization"] = {
                    "serialized_full_model_load": True, "default_dtype_before": str(original),
                    "default_dtype_after": str(torch.get_default_dtype()),
                    "started_monotonic": started, "completed_monotonic": time.monotonic(),
                    "consumer_thread": threading.current_thread().name,
                    "precision": precision, "weights_cast_by_compatibility_fix": False,
                }
                return predictor
            finally:
                # Failure is still raised; cleanup cannot leave a bad default
                # for another consumer during startup error handling.
                torch.set_default_dtype(original)
    return wrapped


def _source(relative):
    path = SOURCE_ROOT / relative
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[relative]:
        raise RuntimeError(f"Pinned LPC source changed: {path}")
    return ast.parse(data.decode(), filename=str(path))


def _compile(nodes, namespace, filename):
    future = ast.ImportFrom(module="__future__", level=0,
                            names=[ast.alias(name="annotations")])
    tree = ast.Module(body=[future, *nodes], type_ignores=[])
    ast.fix_missing_locations(tree)
    exec(compile(tree, filename, "exec", dont_inherit=True), namespace)


def _named_nodes(relative, names):
    nodes = [node for node in _source(relative).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise RuntimeError(f"Pinned LPC AST definitions missing: {relative}")
    return nodes


def _policy_context(clock):
    return {
        "__name__": __name__ + "._author_policy",
        "ABC": ABC, "abstractmethod": abstractmethod,
        "Dict": Dict, "List": List, "Tuple": Tuple,
        "np": np, "SortedDict": SortedDict, "defaultdict": defaultdict,
        "statistics": statistics, "time": SimpleNamespace(time=clock),
    }


def build_policy(*, clock=time.time, config=""):
    """Return the author's LRUMLEvictor with its original 5-second refresh.

    Use ``make_hint`` for prediction metadata.  A block is added on becoming
    legally evictable, removed while referenced, and re-added after completion.
    This factory does not periodically call refresh, change a score, or start a
    prediction thread.  The serving adapter supplies that lifecycle separately.
    """
    if not callable(clock):
        raise TypeError("LPC clock must return real seconds")
    context = _policy_context(clock)
    names = {"probability_of_future_arrival", "Evictor", "CacheStat",
             "BlockMetaData", "LRUMLEvictor"}
    _compile(_named_nodes("vllm/vllm/core/evictor.py", names), context,
             str(SOURCE_ROOT / "vllm/vllm/core/evictor.py"))
    policy = context["LRUMLEvictor"](config)
    policy.upstream_provenance = {
        "commit": UPSTREAM_COMMIT, "source_sha256": dict(SOURCE_SHA256),
        "algorithm": "LRUMLEvictor", "score_body": "unchanged author AST",
        "clock_unit": "seconds", "published_refresh_seconds": policy.INSPECT_INTERVAL,
    }
    return policy


@lru_cache(maxsize=1)
def _author_probability_function():
    context = {"__name__": __name__, "np": np}
    nodes = _named_nodes("vllm/vllm/core/evictor.py", {"probability_of_future_arrival"})
    _compile(nodes, context, "<lpc-author-probability>")
    return context["probability_of_future_arrival"]


def probability_of_future_arrival(prob_has_next, exp_scale, elapsed_time, debug=False):
    """Call the original published probability function, without clipping."""
    return _author_probability_function()(prob_has_next, exp_scale, elapsed_time, debug=debug)


@lru_cache(maxsize=1)
def _metadata_tracker_class():
    context = {"__name__": __name__, "copy": copy,
               "_DEFAULT_LAST_ACCESSED_TIME": -1,
               "probability_of_future_arrival": probability_of_future_arrival}
    nodes = _named_nodes("vllm/vllm/core/block/prefix_caching_block.py", {"BlockTracker"})
    _compile(nodes, context, "<lpc-author-block-tracker>")
    return context["BlockTracker"]


def build_metadata_tracker():
    """Return the author's shared-prefix metadata tracker, including max pooling.

    Calling ``overwrite_block_metadata(last_accessed, cache_hint)`` preserves
    the author's same-conversation turn and cross-conversation probability logic.
    The tracker itself does not use future arrival timestamps in ordinary mode.
    """
    return _metadata_tracker_class()()


def make_hint(session_id, turns, prob_has_next, *, exp_scale=DEFAULT_EXP_SCALE_SECONDS):
    """Build ordinary learned metadata; no future duration or terminal label.

    ``true_tta`` is an unused logging field in the author's refresh path.  It is
    deliberately a None sentinel; it never contains a future request interval.
    """
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("LPC needs a nonempty current conversation identity")
    if type(turns) is not int or turns < 0:
        raise ValueError("LPC current turn index must be a nonnegative integer")
    if not math.isfinite(prob_has_next) or not 0 <= prob_has_next <= 1:
        raise ValueError("LPC prediction must be a finite probability")
    if not math.isfinite(exp_scale) or exp_scale <= 0:
        raise ValueError("LPC exponential mean must be positive finite seconds")
    return {"id": session_id, "turns": turns, "prob_has_next": float(prob_has_next),
            "exp_scale": float(exp_scale), "true_tta": None}


def validate_hint(hint):
    """Reject accidental oracle metadata at the serving adapter boundary."""
    if any(key in hint for key in ("next_timestamp", "use_oracle", "use_lru", "use_fifo")):
        raise ValueError("LPC learned baseline forbids oracle or alternate-policy hints")
    expected = make_hint(hint["id"], hint["turns"], hint["prob_has_next"],
                         exp_scale=hint["exp_scale"])
    if hint.get("true_tta") is not None:
        raise ValueError("LPC learned baseline must not receive true future intervals")
    return expected


def _preprocessor_context():
    context = {"__name__": __name__, "List": List, "Dict": Dict, "Any": Any}
    _compile(_named_nodes("vllm/vllm/core/learn_conversation.py", {"combine_user_requests"}),
             context, "<lpc-author-user-feature-parser>")
    return context


_combine_user_requests = _preprocessor_context()["combine_user_requests"]


def combine_user_requests(messages):
    """Use all author's features: last five user messages and current turn count.

    Text allocation is the published code's 512-whitespace-word preprocessing;
    the unchanged embedding tokenizer then applies its 512-token limit.
    """
    return _combine_user_requests(messages)


def _model_namespace(sentence_transformer_factory=None):
    import torch
    import torch.nn as nn
    if sentence_transformer_factory is None:
        from sentence_transformers import SentenceTransformer
        sentence_transformer_factory = SentenceTransformer
    context = {
        "__name__": __name__ + "._author_model", "torch": torch, "nn": nn,
        "os": os, "time": time, "np": np,
        "Optional": Optional, "Union": Union,
        "SentenceTransformer": sentence_transformer_factory,
    }
    _compile(_named_nodes("vllm/vllm/core/learn_conversation.py", {"MLPClassifier", "MLModel"}),
             context, str(SOURCE_ROOT / "vllm/vllm/core/learn_conversation.py"))
    return context


@_serialized_predictor_initialization
def load_predictor(checkpoint=DEFAULT_CHECKPOINT, *, embedding_path=DEFAULT_EMBEDDING,
                   device="cpu"):
    """Load the released MLP and original float16 E5 encoder without training.

    The serving integration should explicitly request its reserved GPU device,
    as in the paper; CPU is the default here so import/semantic checks cannot
    accidentally occupy a GPU.  Local weights are required to prevent a silent
    model revision change during replay.
    """
    checkpoint = Path(checkpoint).resolve()
    embedding_path = Path(embedding_path).resolve()
    if not checkpoint.is_file() or not (embedding_path / "config.json").is_file():
        raise FileNotFoundError("LPC requires its released checkpoint and local pinned E5 weights")
    if checkpoint == DEFAULT_CHECKPOINT.resolve():
        actual = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if actual != DEFAULT_CHECKPOINT_SHA256:
            raise RuntimeError("LPC released default checkpoint changed")
    from sentence_transformers import SentenceTransformer

    def local_encoder(_model_name, *args, **kwargs):
        return SentenceTransformer(str(embedding_path), *args, **kwargs)

    context = _model_namespace(local_encoder)
    predictor = context["MLModel"](device=device)
    predictor.load_model(str(checkpoint))
    predictor.upstream_provenance = {
        "commit": UPSTREAM_COMMIT, "model_source_sha256": SOURCE_SHA256[PREDICTOR_SOURCE],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "embedding_model": "intfloat/multilingual-e5-small", "embedding_revision": EMBEDDING_REVISION,
        "model_body": "author MLModel with local E5 encoder", "device": str(device),
        "training": "released lmsys-chat-1m_20 model; cross-source transfer, no local retraining",
    }
    return predictor
