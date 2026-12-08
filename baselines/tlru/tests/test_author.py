"""Pure CPU differential and original-author regression checks."""
from __future__ import annotations

import ast
from pathlib import Path
import random
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "source"))
from tlru_vllm.upstream import (AuthorTLRU, BlockPool, FreeKVCacheBlockQueue,
                               KVCacheBlock, build_author_pool, queue_blocks,
                               source_ast, tokens_to_blocks)


class UpstreamTests(unittest.TestCase):
    def test_author_ceil_conversion_and_fixed_published_parameters(self):
        self.assertEqual(tokens_to_blocks(256), (16, 1))
        self.assertEqual(tokens_to_blocks(128, 4097, 200), (33, 2))
        self.assertEqual(tokens_to_blocks(256, 0, 0), (0, 0))
        for invalid in ((0, 4096, 200), (256, -1, 200), (256, 4096, -1)):
            with self.assertRaises(ValueError):
                tokens_to_blocks(*invalid)

    def test_original_policy_method_asts_are_unchanged(self):
        for name in ("free_blocks_tlru", "get_new_blocks", "touch", "free_blocks"):
            method = getattr(BlockPool, name)
            self.assertEqual(method.__code__.co_filename, "<author-tlru-block-pool>")
        source_ast("vllm/v1/core/block_pool.py")  # pinned SHA checked on each access

    def test_original_author_regressions_without_full_vllm_import(self):
        import pytest
        def factory(num_blocks, **kwargs):
            return build_author_pool(num_gpu_blocks=num_blocks, **kwargs)
        context = {"pytest": pytest, "KVCacheBlock": KVCacheBlock,
                   "FreeKVCacheBlockQueue": FreeKVCacheBlockQueue,
                   "_make_pool": factory}
        tree = source_ast("tests/v1/core/test_tlru_eviction.py")
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name != "TestCacheConfigTlruFields"]
        exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
                     "<unchanged-author-tlru-regression-bodies>", "exec"), context)
        count = 0
        for node in classes:
            instance = context[node.name]()
            for name in dir(instance):
                if name.startswith("test_"):
                    with self.subTest(author_test=f"{node.name}.{name}"):
                        getattr(instance, name)()
                    count += 1
        self.assertEqual(count, 17)

    def test_500_operations_match_raw_author_pool(self):
        rng = random.Random(913)
        raw = build_author_pool(num_gpu_blocks=65, tlru_xi_blocks=16, tlru_qhat_blocks=1)
        policy = AuthorTLRU()
        for block_id in range(1, 65):
            policy.ensure(block_id)
        pending = []
        for step in range(500):
            if pending and (raw.get_num_free_blocks() < 4 or rng.random() < .55):
                blocks = pending.pop(rng.randrange(len(pending)))
                raw.free_blocks_tlru(reversed(blocks), len(blocks))
                policy.complete([block.block_id for block in blocks], len(blocks))
            elif raw.get_num_free_blocks():
                count = rng.randint(1, min(24, raw.get_num_free_blocks()))
                expected = raw.get_new_blocks(count)
                actual = []
                for _ in range(count):
                    eligible = [block.block_id for block in policy.blocks.values() if block.ref_cnt == 0]
                    actual.append(policy.select(eligible))
                self.assertEqual(actual, [block.block_id for block in expected])
                pending.append(expected)
            for queue in ("tel_safe_queue", "free_block_queue"):
                self.assertEqual([b.block_id for b in queue_blocks(getattr(raw, queue))],
                                 [b.block_id for b in queue_blocks(getattr(policy.pool, queue))],
                                 (step, queue))

    def test_unavailable_positions_do_not_shift_safe_boundary(self):
        policy = AuthorTLRU(page_size=256, xi_tokens=3 * 256, qhat_tokens=0)
        policy.complete([1, None, 3, None, 5, None], 6)
        self.assertEqual([b.block_id for b in queue_blocks(policy.pool.tel_safe_queue)], [5])
        self.assertEqual([b.block_id for b in queue_blocks(policy.pool.free_block_queue)], [3, 1])

    def test_locked_shared_blocks_wait_for_last_reference(self):
        policy = AuthorTLRU(xi_tokens=256, qhat_tokens=0)
        policy.complete([1, 2, 3], 3, locked_ids={2})
        self.assertEqual(policy.blocks[2].ref_cnt, 1)
        self.assertNotIn(2, [b.block_id for b in queue_blocks(policy.pool.free_block_queue)])
        policy.complete([1, 2, 3], 3)
        self.assertEqual(policy.blocks[2].ref_cnt, 0)
        self.assertEqual(policy.select({1, 2, 3}), 3)

    def test_legal_candidate_filter_preserves_author_queue_order(self):
        policy = AuthorTLRU(xi_tokens=2 * 256, qhat_tokens=0)
        policy.complete([1, 2, 3, 4, 5], 5)
        self.assertEqual(policy.select({1, 2, 4}), 4)
        self.assertEqual(policy.select({1, 2}), 2)
        with self.assertRaises(RuntimeError):
            policy.select({999})


if __name__ == "__main__":
    unittest.main(verbosity=2)
