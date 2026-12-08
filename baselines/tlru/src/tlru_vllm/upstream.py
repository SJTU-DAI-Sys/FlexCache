# SPDX-License-Identifier: Apache-2.0
"""Author T-LRU classes compiled unchanged from the pinned public source.

No vLLM installation, model simulator, future arrivals, or predicted outputs are
used.  Shadow metadata supplies the author's queue operations; SGLang remains
responsible for the actual GPU pages and reference counts.
"""
from __future__ import annotations

import __future__
import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

UPSTREAM_COMMIT = "5e50139cf46560f8dcbf6d11701a1a05905c765a"
ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path(os.environ.get("TLRU_AUTHOR_SOURCE", str(ROOT / "vendor" / "vllm")))
SOURCE_SHA256 = {
    "vllm/v1/core/block_pool.py": "4b7fa87355275130e94feb164d0051da8340fd79f6827c91033eb3a8321b86c1",
    "vllm/v1/core/kv_cache_utils.py": "b2069f62e5d49e4cee1856ec2c4632953c66cea7276e3a87a3350aed6266c839",
    "vllm/v1/core/kv_cache_manager.py": "95470999ca10c78f9f3e19d4a07788056d9e815c3b37e98c7350993f10b006e0",
    "vllm/config/cache.py": "bbde0e1d548b6f91bf651fe25c9b5732fa9b45a99c0673e1ffc5b1112a69d5fe",
    "docs/design/tlru_caching.md": "f83157d1ba46495e95867754e0055ad4a17fe7db3d9ee795c5786b39b63d6d18",
    "tests/v1/core/test_tlru_eviction.py": "52d041eccd1c0801cd30321b59270b06c60241beac172e42e177ca91d05f6dc8",
}
DEFAULT_XI_TOKENS = 4096  # Published command example; not a DeepSeek ms calibration.
DEFAULT_QHAT_TOKENS = 200


def source_ast(relative):
    data = (SOURCE_ROOT / relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[relative]:
        raise RuntimeError(f"Pinned T-LRU source hash differs: {relative}")
    return ast.parse(data, filename=str(SOURCE_ROOT / relative))


def _compile(nodes, context, filename):
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, filename, "exec", flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), context)


_author = ModuleType("tlru_vllm._author_core")
sys.modules[_author.__name__] = _author
_context = _author.__dict__
_context.update(dataclass=dataclass, Iterable=Iterable, Sequence=Sequence,
                Any=Any, logger=logging.getLogger(__name__))
_compile([node for node in source_ast("vllm/v1/core/kv_cache_utils.py").body
          if isinstance(node, ast.ClassDef)
          and node.name in {"KVCacheBlock", "FreeKVCacheBlockQueue"}],
         _context, "<author-tlru-block-and-queue>")
_compile([node for node in source_ast("vllm/v1/core/block_pool.py").body
          if isinstance(node, ast.ClassDef)
          and node.name in {"BlockHashToBlockMap", "BlockPool"}],
         _context, "<author-tlru-block-pool>")
KVCacheBlock = _context["KVCacheBlock"]
FreeKVCacheBlockQueue = _context["FreeKVCacheBlockQueue"]
BlockPool = _context["BlockPool"]


def tokens_to_blocks(page_size, xi_tokens=DEFAULT_XI_TOKENS,
                     qhat_tokens=DEFAULT_QHAT_TOKENS):
    """Execute the exact ceil conversion statements from author's manager."""
    for name, value in (("page_size", page_size), ("xi_tokens", xi_tokens),
                        ("qhat_tokens", qhat_tokens)):
        if type(value) is not int or value < (1 if name == "page_size" else 0):
            raise ValueError(f"{name} must be a valid nonnegative integer")
    manager = next(node for node in source_ast("vllm/v1/core/kv_cache_manager.py").body
                   if isinstance(node, ast.ClassDef) and node.name == "KVCacheManager")
    init = next(node for node in manager.body if isinstance(node, ast.FunctionDef)
                and node.name == "__init__")
    conversion = next(node for node in init.body if isinstance(node, ast.If)
                      and "tlru_xi_tokens is not None" in ast.unparse(node.test))
    context = {"math": math, "tlru_xi_tokens": xi_tokens,
               "tlru_qhat_tokens": qhat_tokens,
               "kv_cache_config": SimpleNamespace(kv_cache_groups=[
                   SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=page_size))])}
    _compile([conversion], context, "<author-tlru-token-to-block-conversion>")
    return context["tlru_xi_blocks"], context["tlru_qhat_blocks"]


def build_author_pool(*, num_gpu_blocks=1, enable_caching=False,
                      hash_block_size=256, tlru_xi_blocks=16,
                      tlru_qhat_blocks=1, enable_kv_cache_events=False,
                      metrics_collector=None):
    if enable_caching or enable_kv_cache_events or metrics_collector is not None:
        raise ValueError("The shadow host does not emulate hashes, GPU memory, or metrics")
    return BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=False,
                     hash_block_size=hash_block_size,
                     tlru_xi_blocks=tlru_xi_blocks,
                     tlru_qhat_blocks=tlru_qhat_blocks)


def queue_blocks(queue):
    """Observe the author's intrusive queue without changing its order."""
    node = queue.fake_free_list_head.next_free_block
    while node is not queue.fake_free_list_tail:
        if node is None:
            raise RuntimeError("Author queue has a broken link")
        yield node
        node = node.next_free_block


class AuthorTLRU:
    """Represent SGLang pages in the original author's two queues.

    Completion positions include placeholders for unavailable/partial pages,
    preserving H and every block's original position.  A temporary queue view
    filters only the legal radix candidates; the selection itself executes the
    untouched author's get_new_blocks body.
    """

    def __init__(self, page_size=256, xi_tokens=DEFAULT_XI_TOKENS,
                 qhat_tokens=DEFAULT_QHAT_TOKENS):
        self.page_size = page_size
        self.xi_tokens = xi_tokens
        self.qhat_tokens = qhat_tokens
        self.xi_blocks, self.qhat_blocks = tokens_to_blocks(page_size, xi_tokens, qhat_tokens)
        self.pool = build_author_pool(hash_block_size=page_size,
                                      tlru_xi_blocks=self.xi_blocks,
                                      tlru_qhat_blocks=self.qhat_blocks)
        self.blocks = {}
        self.selection_calls = 0
        self.safe_selections = 0
        self.normal_selections = 0
        self.completed_requests = 0
        self.completion_safe_pages = 0
        self.completion_normal_pages = 0

    def ensure(self, block_id):
        if block_id not in self.blocks:
            block = self.blocks[block_id] = KVCacheBlock(block_id=block_id, ref_cnt=1)
            # Pages exposed by the SWA representation before sequence free
            # have no safe classification yet.  Use the author's normal queue.
            self.pool.free_blocks([block])
        return self.blocks[block_id]

    def activate(self, block_id):
        block = self.ensure(block_id)
        if block.ref_cnt == 0:
            self.pool.touch([block])

    def make_reclaimable(self, block_id):
        block = self.ensure(block_id)
        if block.ref_cnt != 0:
            block.ref_cnt = 1
            block.is_tel_safe = False
            self.pool.free_blocks([block])

    def complete(self, positions, total_blocks, locked_ids=()):
        if len(positions) != total_blocks:
            raise ValueError("T-LRU positions must preserve the complete current request block table")
        locked = set(locked_ids)
        ordered = []
        for position, block_id in enumerate(positions):
            if block_id is None:
                block = KVCacheBlock(block_id=-(position + 1), ref_cnt=1, is_null=True)
            else:
                block = self.ensure(block_id)
                if block.ref_cnt == 0:
                    self.pool.touch([block])
                block.ref_cnt = 2 if block_id in locked else 1
            ordered.append(block)
        self.pool.free_blocks_tlru(reversed(ordered), total_blocks)
        self.completed_requests += 1
        for block in ordered:
            if block.is_null or block.ref_cnt != 0:
                continue
            if block.is_tel_safe:
                self.completion_safe_pages += 1
            else:
                self.completion_normal_pages += 1

    def remove(self, block_id):
        block = self.blocks.pop(block_id, None)
        if block is not None and block.ref_cnt == 0:
            self.pool.touch([block])

    def select(self, eligible_ids):
        eligible = set(eligible_ids)
        if not eligible:
            return None
        view = build_author_pool(hash_block_size=self.page_size,
                                 tlru_xi_blocks=self.xi_blocks,
                                 tlru_qhat_blocks=self.qhat_blocks)
        for queue_name in ("tel_safe_queue", "free_block_queue"):
            copies = []
            for block in queue_blocks(getattr(self.pool, queue_name)):
                if block.block_id in eligible:
                    copies.append(KVCacheBlock(block_id=block.block_id, ref_cnt=0,
                                               is_tel_safe=block.is_tel_safe))
            getattr(view, queue_name).append_n(copies)
        available = {block.block_id for queue_name in ("tel_safe_queue", "free_block_queue")
                     for block in queue_blocks(getattr(view, queue_name))}
        if available != eligible:
            raise RuntimeError(f"Legal T-LRU candidates missing from author queues: {sorted(eligible - available)}")
        safe = {block.block_id for block in queue_blocks(view.tel_safe_queue)}
        selected = view.get_new_blocks(1)[0].block_id
        self.pool.touch([self.blocks[selected]])
        self.selection_calls += 1
        if selected in safe:
            self.safe_selections += 1
        else:
            self.normal_selections += 1
        return selected

    def snapshot(self):
        return {"xi_tokens": self.xi_tokens, "qhat_tokens": self.qhat_tokens,
                "xi_blocks": self.xi_blocks, "qhat_blocks": self.qhat_blocks,
                "selection_calls": self.selection_calls,
                "safe_selections": self.safe_selections,
                "normal_selections": self.normal_selections,
                "completed_requests": self.completed_requests,
                "completion_safe_pages": self.completion_safe_pages,
                "completion_normal_pages": self.completion_normal_pages,
                "safe_queue_pages": self.pool.tel_safe_queue.num_free_blocks,
                "normal_queue_pages": self.pool.free_block_queue.num_free_blocks,
                "tracked_pages": len(self.blocks)}
