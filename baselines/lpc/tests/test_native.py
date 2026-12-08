"""Real V1 allocator safety/semantic tests, never GPU performance results."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from types import SimpleNamespace as NS
import io
import json
import asyncio
import unittest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from lpc_vllm.native import LPCNativeBridge
from lpc_vllm.middleware import LPCMetadataMiddleware, prepare_metadata


class Client:
    def __init__(self):
        self.probabilities = {}
        self.activations = []
        self.resolutions = []
        self.reset_calls = 0

    def activate(self, metadata):
        self.activations.append(metadata["job_id"])
        return {"status": "activated"}

    def resolve(self, metadata):
        self.resolutions.append(metadata["job_id"])
        probability = self.probabilities.get(metadata["job_id"], .5)
        return {"status": "pending"} if probability is None else {"status": "complete", "prob_has_next": probability}

    def rpc(self, value):
        if value["op"] == "reset":
            self.reset_calls += 1
        return {"status": "ready", "counters": {"submitted_requests": len(self.activations),
                                                   "completed_predictions": len(self.activations)}}


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.pool = BlockPool(5, True, 16)
        self.manager = NS(req_to_blocks={}, block_size=16)
        self.other_manager = NS(req_to_blocks={}, block_size=32)
        def native_free(request):
            for manager in (self.manager, self.other_manager):
                self.pool.free_blocks(reversed(manager.req_to_blocks.pop(request.request_id, [])))
        self.cache = NS(enable_caching=True, block_pool=self.pool, kv_cache_config=NS(hisparse_host_num_blocks=None),
            coordinator=NS(single_type_managers=[self.manager, self.other_manager]),
            allocate_slots=lambda *_a, **_k: True, free=native_free,
            get_computed_blocks=lambda _r: ([], 0))
        self.client = Client()
        self.bridge = LPCNativeBridge(self.cache, client=self.client, clock=lambda: self.now)

    def request(self, rid, session=None, turn=0, probability=.5):
        metadata = {"job_id": rid, "session_id": session or rid, "current_turn": turn}
        request = NS(request_id=rid, sampling_params=NS(extra_args={"lpc_vllm_metadata": metadata}))
        self.client.probabilities[rid] = probability
        self.bridge.register(request)
        self.bridge.activate_scheduled([rid])
        return request

    def hash(self, block, value, group=0):
        key = make_block_hash_with_group_id(BlockHash(bytes([value])*32), group)
        self.pool._insert_block_hash(key, block, num_tokens=16)
        return key

    def release(self, request, blocks):
        self.manager.req_to_blocks[request.request_id] = blocks
        self.cache.free(request)

    def test_official_probability_changes_real_physical_victim(self):
        first, second, third, fourth = self.pool.get_new_blocks(4)
        self.hash(first, 1); self.hash(second, 2)
        hi = self.request("high", probability=.9)
        lo = self.request("low", probability=.1)
        self.release(hi, [first]); self.release(lo, [second])
        # Higher continuation probability is retained even though its page was
        # freed first. This tests actual native pool reuse, not shadow scores.
        victim = self.pool.get_new_blocks(1)[0]
        self.assertIs(victim, second)
        self.assertEqual(victim.ref_cnt, 1)
        self.assertIsNone(victim.block_hash)
        self.assertIsNotNone(first.block_hash)
        self.assertEqual(self.bridge.counters["physical_cache_evictions"], 1)
        self.assertNotIn(third.block_id, self.bridge.policy.free_table)
        self.assertNotIn(fourth.block_id, self.bridge.policy.free_table)
        self.bridge.snapshot()

    def test_active_reference_is_never_an_eviction_candidate(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        request = self.request("active")
        self.release(request, [block])
        self.assertIn(block.block_id, self.bridge.policy)
        self.pool.touch([block])
        self.assertEqual(block.ref_cnt, 1)
        self.assertNotIn(block.block_id, self.bridge.policy)
        other = self.pool.get_new_blocks(3)
        self.assertNotIn(block, other)
        self.bridge.snapshot()

    def test_group_hash_aliases_are_one_physical_candidate(self):
        block = self.pool.get_new_blocks(1)[0]
        key0 = self.hash(block, 1, 0)
        key1 = self.hash(block, 1, 1)
        request = self.request("alias")
        self.release(request, [block])
        self.assertEqual(self.bridge.snapshot()["candidate_physical_pages"], 1)
        self.assertEqual(1+len(self.pool.cached_block_hashes_by_block[block.block_id]), 2)
        self.pool.get_new_blocks(3)
        self.assertIs(self.pool.get_new_blocks(1)[0], block)
        self.assertIsNone(self.pool.cached_block_hash_to_block.get_one_block(key0))
        self.assertIsNone(self.pool.cached_block_hash_to_block.get_one_block(key1))
        self.assertEqual(self.bridge.counters["physical_cache_evictions"], 1)

    def test_pending_release_zero_is_frozen_and_not_retroactively_changed(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        request = self.request("pending", probability=None)
        self.release(request, [block])
        self.client.probabilities["pending"] = .99
        self.assertEqual(self.bridge.trackers[block.block_id].cache_hint["prob_has_next"], 0.0)
        self.assertEqual(self.client.resolutions, ["pending"])
        self.assertEqual(self.bridge.counters["temporary_zero_predictions"], 1)

    def test_shared_prefix_uses_author_max_time_adjusted_probability(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        request = self.request("first", probability=.9)
        self.release(request, [block])
        self.pool.touch([block])
        self.now += 10
        second = self.request("second", probability=.1)
        self.release(second, [block])
        self.assertGreater(self.bridge.trackers[block.block_id].cache_hint["prob_has_next"], .8)
        self.assertEqual(self.bridge.trackers[block.block_id].cache_hint["id"], "second")

    def test_same_turn_keeps_author_prediction_and_higher_turn_replaces(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        self.release(self.request("a", session="shared", probability=.2), [block])
        self.pool.touch([block]); self.now += 1
        self.release(self.request("b", session="shared", probability=.9), [block])
        self.assertEqual(self.bridge.trackers[block.block_id].cache_hint["prob_has_next"], .2)
        self.pool.touch([block]); self.now += 1
        self.release(self.request("c", session="shared", turn=1, probability=.9), [block])
        self.assertEqual(self.bridge.trackers[block.block_id].cache_hint["prob_has_next"], .9)

    def test_swa_early_zero_does_not_suppress_final_same_turn_prediction(self):
        early, retained = self.pool.get_new_blocks(2)
        self.hash(early, 1); self.hash(retained, 2)
        request = self.request("swa", probability=.8)
        self.bridge.context = self.bridge.states["swa"]
        self.pool.free_blocks([early])
        self.bridge.context = None
        self.assertEqual(self.bridge.metadata(early)[1]["prob_has_next"], 0.0)
        self.assertNotIn(early.block_id, self.bridge.trackers)
        self.release(request, [retained])
        self.assertEqual(self.bridge.metadata(retained)[1]["prob_has_next"], .8)
        self.assertEqual(self.client.resolutions, ["swa"])

    def test_unhashed_native_pages_are_used_before_cached_pages(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        self.release(self.request("cached", probability=.0), [block])
        self.pool.get_new_blocks(3)
        self.assertEqual(self.bridge.counters["physical_cache_evictions"], 0)

    def test_cold_reset_clears_native_policy_and_predictor_jobs(self):
        block = self.pool.get_new_blocks(1)[0]
        self.hash(block, 1)
        self.release(self.request("warmup"), [block])
        self.bridge.audit_stream = io.StringIO()
        self.assertTrue(self.pool.reset_prefix_cache())
        self.assertEqual(self.bridge.snapshot()["candidate_physical_pages"], 0)
        self.assertEqual(self.client.reset_calls, 1)
        self.assertEqual(self.bridge.states, {})
        self.assertEqual(self.bridge.counters, {})
        events = [json.loads(line) for line in self.bridge.audit_stream.getvalue().splitlines()]
        before = next(e for e in events if e["event"] == "before_cold_reset")
        after = next(e for e in events if e["event"] == "cold_reset")
        self.assertEqual(before["reset_epoch"], 0)
        self.assertEqual(before["snapshot"]["counters"]["prediction_activations"], 1)
        self.assertEqual(before["predictor_stats"]["counters"]["completed_predictions"], 1)
        self.assertEqual(after["reset_epoch"], 1)
        self.assertEqual(after["snapshot"]["counters"], {})

    def test_failed_active_reset_preserves_predictor_state(self):
        self.pool.get_new_blocks(1)
        self.assertFalse(self.pool.reset_prefix_cache())
        self.assertEqual(self.client.reset_calls, 0)

    def test_native_cow_moves_hash_metadata_without_inventing_access(self):
        source = self.pool.get_new_blocks(1)[0]
        key = self.hash(source, 1)
        self.release(self.request("original", probability=.8), [source])
        self.pool.touch([source])
        destination = self.pool.get_new_blocks(1)[0]
        self.now += 1
        self.pool.move_block_hashes(source, destination)
        self.pool.free_blocks([destination])
        self.assertIsNone(source.block_hash)
        self.assertIs(self.pool.cached_block_hash_to_block.get_one_block(key), destination)
        self.assertEqual(self.bridge.metadata(destination)[0], 100)
        self.assertEqual(self.bridge.metadata(destination)[1]["prob_has_next"], .8)
        self.assertNotIn(source.block_id, self.bridge.trackers)
        self.assertEqual(self.bridge.snapshot()["candidate_physical_pages"], 1)

    def test_http_middleware_native_schema_sampling_and_enginecore_round_trip(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        payload = MetadataTests().payload()
        payload.update(model="test", max_tokens=16, stream=True)
        staged, seen = [], {}
        class StagingClient:
            def submit(_self, value):
                staged.append(value)
                return {"status": "staged"}
        async def app(_scope, receive, _send):
            event = await receive()
            encoded = json.loads(event["body"])
            # The original dict-in-xargs bug fails here with four union errors.
            parsed = ChatCompletionRequest.model_validate(encoded)
            self.assertIsInstance(parsed.vllm_xargs["lpc_vllm_metadata"], str)
            params = parsed.to_sampling_params(16, {})
            state = self.bridge.register(NS(request_id="http_round_trip", sampling_params=params))
            seen["metadata"] = state.metadata
        middleware = LPCMetadataMiddleware(app, client=StagingClient())
        supplied = False
        async def receive():
            nonlocal supplied
            if supplied:
                return {"type": "http.disconnect"}
            supplied = True
            return {"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False}
        async def send(_event):
            self.fail("A valid LPC request must not return middleware validation failure")
        asyncio.run(middleware({"type": "http", "method": "POST",
            "path": "/v1/chat/completions", "headers": []}, receive, send))
        self.assertEqual(seen["metadata"]["session_id"], payload["vllm_xargs"]["client_session_id"])
        self.assertEqual(seen["metadata"]["current_turn"], 1)
        self.assertEqual(len(staged), 1)
        self.assertEqual(self.client.activations, [])
        self.assertEqual(self.client.resolutions, [])

    def test_invalid_internal_metadata_json_fails_before_scheduling(self):
        with self.assertRaisesRegex(ValueError, "metadata JSON is invalid"):
            self.bridge.register(NS(request_id="broken", sampling_params=NS(
                extra_args={"lpc_vllm_metadata": "{"})))

    def stale_fixture(self, *, duplicate_refresh):
        pages = self.pool.get_new_blocks(4)
        for index, page in enumerate(pages, 1):
            self.hash(page, index)
        self.release(self.request("old", session="conversation", turn=0), [pages[0]])
        self.now = 101
        self.release(self.request("newer", session="conversation", turn=1), [pages[1]])
        self.now = 106
        self.release(self.request("other", session="other"), [pages[2]])
        if duplicate_refresh:
            self.now = 112
            self.release(self.request("refresh", session="refresh"), [pages[3]])
        return pages

    def test_duplicate_outdated_entries_cannot_reuse_an_old_physical_hash(self):
        pages = self.stale_fixture(duplicate_refresh=True)
        self.assertEqual(len(self.bridge.policy.to_delete_blocks), 2)
        victim = self.pool.get_new_blocks(1)[0]
        self.assertIs(victim, pages[0])  # valid outdated priority is preserved
        self.hash(victim, 9)
        self.now = 113
        self.release(self.request("reused", probability=.99), [victim])
        # This exact sequence used to return victim's previous hash and crash.
        next_victim = self.pool.get_new_blocks(1)[0]
        self.assertIs(next_victim, pages[1])
        self.assertGreater(self.bridge.counters["author_stale_outdated_references_removed"], 0)
        self.bridge.snapshot()

    def test_outdated_eviction_removes_the_dangling_sorted_index_entry(self):
        pages = self.stale_fixture(duplicate_refresh=False)
        victim = self.pool.get_new_blocks(1)[0]
        self.assertIs(victim, pages[0])
        self.assertEqual(len(self.bridge.policy.sorted_dict), len(self.bridge.policy.free_table))
        self.hash(victim, 9)
        self.now = 107
        self.release(self.request("reused", probability=.99), [victim])
        self.assertIs(self.pool.get_new_blocks(1)[0], pages[1])
        self.assertGreater(self.bridge.counters["author_outdated_sorted_entries_removed"], 0)
        self.bridge.snapshot()

    def test_touch_and_new_access_invalidate_the_old_outdated_timestamp(self):
        pages = self.stale_fixture(duplicate_refresh=False)
        self.pool.touch([pages[0]])
        self.now = 107
        self.release(self.request("hit_again", probability=.99), [pages[0]])
        self.assertIs(self.pool.get_new_blocks(1)[0], pages[1])
        self.assertGreater(self.bridge.counters["author_stale_outdated_references_removed"], 0)
        self.bridge.snapshot()


class MetadataTests(unittest.TestCase):
    def payload(self):
        return {"messages": [{"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
            "vllm_xargs": {"flexkv_client_request_id": "fc_"+"a"*32,
                           "client_session_id": "fc_s_"+"b"*32, "client_turn": 1}}

    def test_only_current_user_turn_features(self):
        metadata, request = prepare_metadata(self.payload())
        self.assertEqual(metadata["current_turn"], 1)
        self.assertEqual(request["conversation_input"], "query: a\nThe next user query is: c")
        self.assertNotIn("traffic_class", request)

    def test_tools_do_not_fabricate_new_user_turns(self):
        payload = self.payload()
        payload["messages"] += [{"role": "assistant", "tool_calls": []},
                                 {"role": "tool", "content": "tool output"}]
        self.assertEqual(prepare_metadata(payload)[0]["current_turn"], 1)

    def test_reject_prediction_future_class_and_wrong_turn(self):
        for key in ("region", "prob_has_next", "next_timestamp", "source_region", "lpc_vllm_metadata"):
            payload = self.payload()
            payload["vllm_xargs"][key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare_metadata(payload)
        payload = self.payload(); payload["vllm_xargs"]["client_turn"] = 2
        with self.assertRaises(ValueError):
            prepare_metadata(payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
