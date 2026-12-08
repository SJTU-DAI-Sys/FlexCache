"""Native scheduler subclass installing only the pinned TLRU eviction bridge."""
from __future__ import annotations

from vllm.v1.core.sched.scheduler import Scheduler

from .bridge import NativeTLRUBridge


class TLRUScheduler(Scheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        if vllm_config.scheduler_config.async_scheduling is not False:
            raise ValueError("TLRU first V4 bridge requires --no-async-scheduling")
        for attribute in ("speculative_config", "kv_transfer_config", "ec_transfer_config"):
            if getattr(vllm_config, attribute, None) is not None:
                raise ValueError(f"TLRU first bridge excludes {attribute}")
        parallel = vllm_config.parallel_config
        for attribute in ("pipeline_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size"):
            if getattr(parallel, attribute, 1) != 1:
                raise ValueError(f"TLRU first bridge requires {attribute}=1")
        if getattr(vllm_config.model_config, "is_encoder_decoder", False):
            raise ValueError("TLRU first bridge supports decoder-only models")
        super().__init__(vllm_config, *args, **kwargs)
        self.tlru_bridge = NativeTLRUBridge(self.kv_cache_manager)

    def shutdown(self):
        try:
            self.tlru_bridge.close()
        finally:
            super().shutdown()
