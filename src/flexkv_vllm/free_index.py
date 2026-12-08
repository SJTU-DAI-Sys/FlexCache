"""Incremental projections of the native free queue's cached pages.

This is an index, not a replacement allocator: native links and refcounts are
authoritative. Hashless pages deliberately have no entries. Their shared-page
selection continues to use the native order, including hidden hashless pages.
"""
from collections import OrderedDict


class CachedFreeIndex:
    def __init__(self, queue, owners, regions):
        self.queue = queue
        self.owners = owners
        self.by_region = {r: OrderedDict() for r in regions}
        self.members = {}
        self.originals = {name: getattr(queue, name)
                          for name in ('remove', 'append', 'append_n', 'prepend_n')}
        for name in self.originals:
            setattr(queue, name, getattr(self, name))

    def clear(self):
        self.members.clear()
        for entries in self.by_region.values():
            entries.clear()

    def discard(self, block):
        owner = self.members.pop(block.block_id, None)
        if owner is not None:
            del self.by_region[owner][block.block_id]

    def _add(self, block, front=False):
        if block.block_hash is None or block.is_null:
            return
        owner = self.owners.get(block.block_id)
        if owner not in self.by_region:
            raise RuntimeError('Indexed cached free page lacks native ownership')
        if block.block_id in self.members:
            raise RuntimeError('Duplicate insertion into cached free index')
        self.members[block.block_id] = owner
        entries = self.by_region[owner]
        entries[block.block_id] = block
        if front:
            entries.move_to_end(block.block_id, last=False)

    def remove(self, block):
        result = self.originals['remove'](block)
        self.discard(block)
        return result

    def append(self, block):
        result = self.originals['append'](block)
        self._add(block)
        return result

    def append_n(self, blocks):
        result = self.originals['append_n'](blocks)
        for block in blocks:
            self._add(block)
        return result

    def prepend_n(self, blocks):
        result = self.originals['prepend_n'](blocks)
        # Reverse insertion preserves exactly the native prefix order.
        for block in reversed(blocks):
            if block.block_hash is not None:
                self._add(block, front=True)
        return result

    def first(self, region):
        return next(iter(self.by_region[region].values()), None)

    def verify(self):
        expected = {r: [] for r in self.by_region}
        node = self.queue.fake_free_list_head.next_free_block
        while node is not self.queue.fake_free_list_tail:
            if node is None or node.is_null or node.ref_cnt:
                raise RuntimeError('Invalid native free queue during index verification')
            if node.block_hash is not None:
                expected[self.owners[node.block_id]].append(node.block_id)
            node = node.next_free_block
        if any(expected[r] != list(entries) for r, entries in self.by_region.items()):
            raise RuntimeError('Cached free index differs from native LRU order')
        if self.members != {bid: r for r, ids in expected.items() for bid in ids}:
            raise RuntimeError('Cached free index membership differs from native queue')
