"""Explicit, versioned experiment configuration; no global engine modification."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import os
from numbers import Real
from pathlib import Path


def runtime_asset(relative: str) -> Path:
    """Locate a bundled asset in a wheel, source checkout or frozen run."""
    package = Path(__file__).resolve().parent
    for root in (package, package.parent, package.parent.parent):
        candidate = root / relative
        if candidate.is_file():
            return candidate
    return package / relative


DEFAULT_CHECKPOINT = str(runtime_asset("weights/request_classifier.pt"))


@dataclass(frozen=True)
class FlexKVConfig:
    """Configure category capacity management independently of victim scoring."""

    observe_lru: bool = False
    mode: str = "dynamic"
    eviction_policy: str = "lru"
    regions: tuple[str, ...] = ("agent", "request")
    fixed_ratios: dict[str, float] | None = None
    floor_total: float = 0.4
    max_transfer: float = 0.1
    capacity_feedback: str = "author_efficiency"
    capacity_initial_agent_ratio: float | None = None
    capacity_adjustment_enabled: bool = True
    idle_lending: bool = False
    evidence_window_tokens: float | None = None
    history_enabled: bool = True
    classifier_mode: str = "labels"
    classifier_checkpoint: str = DEFAULT_CHECKPOINT
    audit_path: str | None = None
    audit_events: bool = True
    strict: bool = True
    # Explicit label minima replace the legacy floor_total / label count.
    minimum_ratios: dict[str, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "regions", tuple(self.regions))
        if self.mode not in ("lru", "fixed", "dynamic", "unicache", "efficiency_partition"):
            raise ValueError("unsupported capacity mode")
        if self.eviction_policy not in ("lru", "unicache"):
            raise ValueError("eviction_policy must be lru or unicache")
        if self.mode == "unicache" and self.eviction_policy != "unicache":
            raise ValueError("mode=unicache requires the official UniCache eviction policy")
        if self.mode == "lru" and self.eviction_policy != "lru":
            raise ValueError("mode=lru uses the unchanged native LRU scheduler")
        if self.mode == "efficiency_partition":
            if self.eviction_policy != "lru" or self.history_enabled:
                raise ValueError("efficiency_partition requires LRU and disabled history")
            if set(self.regions) != {"agent", "request"} or self.fixed_ratios is not None:
                raise ValueError("efficiency_partition requires agent/request and adaptive ratios")
        if self.capacity_feedback not in ("author_efficiency", "total_benefit",
                                          "confirmed_efficiency"):
            raise ValueError("unsupported capacity feedback")
        if (self.capacity_feedback != "author_efficiency" or self.idle_lending) and self.mode != "efficiency_partition":
            raise ValueError("capacity feedback and idle lending require efficiency_partition")
        if self.minimum_ratios is not None:
            if (self.mode != "efficiency_partition"
                    or self.capacity_feedback != "confirmed_efficiency"):
                raise ValueError("minimum_ratios requires confirmed efficiency partition")
            if not isinstance(self.minimum_ratios, dict) or set(self.minimum_ratios) != set(self.regions):
                raise ValueError("minimum_ratios must cover exactly the configured labels")
            if any(isinstance(value, bool) or not isinstance(value, Real)
                   or not 0 <= value <= 1 or not math.isfinite(value)
                   for value in self.minimum_ratios.values()):
                raise ValueError("minimum ratios must be finite numbers between zero and one")
            minima = {region: float(self.minimum_ratios[region]) for region in self.regions}
            if sum(minima.values()) > 1:
                raise ValueError("minimum ratios must sum to at most one")
            initial = (0.5 if self.capacity_initial_agent_ratio is None
                       else self.capacity_initial_agent_ratio)
            if (isinstance(initial, bool) or not isinstance(initial, Real)
                    or not 0 <= initial <= 1 or not math.isfinite(initial)
                    or initial < minima["agent"] - 1e-12
                    or 1 - initial < minima["request"] - 1e-12):
                raise ValueError("initial Agent ratio must satisfy minimum_ratios")
            object.__setattr__(self, "minimum_ratios", minima)
        if self.capacity_initial_agent_ratio is not None and self.minimum_ratios is None:
            ratio = self.capacity_initial_agent_ratio
            if (self.mode != "efficiency_partition" or isinstance(ratio, bool)
                    or not math.isfinite(ratio)
                    or not self.floor_total / 2 <= ratio <= 1 - self.floor_total / 2):
                raise ValueError("initial Agent ratio must satisfy the efficiency-partition floor")
        if not self.capacity_adjustment_enabled and (
                self.mode != "efficiency_partition"
                or self.capacity_feedback != "confirmed_efficiency"):
            raise ValueError("fixed feedback switch requires confirmed efficiency partition")
        if len(self.regions) < 2 or len(set(self.regions)) != len(self.regions):
            raise ValueError("regions must contain at least two distinct labels")
        if any(not isinstance(r, str) or not r.strip() for r in self.regions):
            raise ValueError("regions must be nonempty strings")
        if "ordinary" in self.regions:
            raise ValueError("use canonical 'request'; 'ordinary' is an input alias")
        if not math.isfinite(self.floor_total) or not 0 <= self.floor_total <= 1:
            raise ValueError("floor_total must be finite and between 0 and 1")
        if not math.isfinite(self.max_transfer) or not 0 < self.max_transfer <= 1:
            raise ValueError("max_transfer must be finite and in (0, 1]")
        if self.classifier_mode not in ("labels", "mlp"):
            raise ValueError("classifier_mode must be labels or mlp")
        if self.classifier_mode == "mlp" and set(self.regions) != {"agent", "request"}:
            raise ValueError("the original MLP supports only agent/request")
        if self.evidence_window_tokens is not None and (
            not math.isfinite(self.evidence_window_tokens)
            or self.evidence_window_tokens <= 0
        ):
            raise ValueError("evidence_window_tokens must be finite and positive")
        for name in ("history_enabled", "strict", "audit_events", "observe_lru", "idle_lending",
                     "capacity_adjustment_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.fixed_ratios is not None:
            ratios = dict(self.fixed_ratios)
            lower = self.floor_total / len(self.regions)
            if set(ratios) != set(self.regions):
                raise ValueError("fixed_ratios must cover exactly the configured labels")
            if any(not math.isfinite(v) or v < lower - 1e-12 for v in ratios.values()):
                raise ValueError("fixed ratios must be finite and respect the target floor")
            if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-12, rel_tol=0):
                raise ValueError("fixed ratios must sum to one")
            object.__setattr__(self, "fixed_ratios", ratios)

    @classmethod
    def from_file(cls, path: str | Path) -> "FlexKVConfig":
        path = Path(path).resolve(strict=True)
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("FlexKV config must be a JSON object")
        schema = data.pop("schema", "flexkv.vllm.config.v1")
        if schema != "flexkv.vllm.config.v1":
            raise ValueError("unsupported FlexKV config schema")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown FlexKV options: {sorted(unknown)}")
        for name in ("classifier_checkpoint", "audit_path"):
            if data.get(name) and not Path(data[name]).is_absolute():
                data[name] = str((path.parent / data[name]).resolve())
        return cls(**data)

    @classmethod
    def from_env(cls) -> "FlexKVConfig":
        path = os.environ.get("FLEXKV_CONFIG")
        return cls.from_file(path) if path else cls()

    def to_dict(self) -> dict:
        return {"schema": "flexkv.vllm.config.v1", **asdict(self)}

