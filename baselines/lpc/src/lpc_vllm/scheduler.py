"""Native V1 scheduler, with one shared LPC cache policy in EngineCore."""
from __future__ import annotations

from vllm.v1.core.sched.scheduler import Scheduler
from .native import LPCNativeBridge


class LPCScheduler(Scheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        if vllm_config.scheduler_config.async_scheduling is not False:
            raise ValueError("LPC reproduction requires async_scheduling=False")
        if vllm_config.speculative_config is not None:
            raise ValueError("LPC reproduction does not support speculative decoding")
        for name in ("pipeline_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size"):
            if getattr(vllm_config.parallel_config, name, 1) != 1:
                raise ValueError(f"LPC reproduction requires {name}=1")
        super().__init__(vllm_config, *args, **kwargs)
        self.lpc_bridge = LPCNativeBridge(self.kv_cache_manager)

    def add_request(self, request):
        self.lpc_bridge.register(request)
        return super().add_request(request)

    def schedule(self, throttle_prefills=False):
        result = super().schedule(throttle_prefills)
        self.lpc_bridge.activate_scheduled(result.num_scheduled_tokens)
        return result

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        for request in finished:
            self.lpc_bridge.states.pop(request.request_id, None)
        return finished

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            self.lpc_bridge.close()
