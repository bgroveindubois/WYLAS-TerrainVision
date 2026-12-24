"""Bounded storage for the measured LAS blocks shared by both viewers."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from time import monotonic

import psutil


_GIB = 1 << 30


@dataclass(frozen=True)
class CloudRamInfo:
    budget_bytes: int
    bytes_used: int
    hits: int
    misses: int


class CloudRamCache:
    """Keep recently used transformed XYZ and exact source records in RAM."""

    def __init__(self, budget_bytes=0):
        self._lock = Lock()
        self._blocks = OrderedDict()
        self._used = self._hits = self._misses = self._generation = 0
        self._budget = max(0, int(budget_bytes))
        self._limit = 0
        self._next_check = 0.

    @property
    def budget_bytes(self):
        return self._budget

    @property
    def generation(self):
        return self._generation

    def info(self):
        with self._lock:
            return CloudRamInfo(self._budget, self._used, self._hits, self._misses)

    def set_budget(self, budget_bytes):
        with self._lock:
            self._budget = max(0, int(budget_bytes))
            self._next_check = 0.
            if not self._budget:
                self._generation += 1
            self._refresh_limit()

    def clear(self):
        with self._lock:
            self._generation += 1
            self._blocks.clear()
            self._used = self._hits = self._misses = 0
            self._next_check = 0.

    def discard_source(self, owner):
        with self._lock:
            for key in [key for key in self._blocks if key[0] is owner]:
                self._used -= self._blocks.pop(key)[1]

    def get(self, owner, window, generation):
        with self._lock:
            if generation != self._generation or not self._budget:
                return None
            self._refresh_limit()
            key = (owner, window)
            found = self._blocks.get(key)
            if found is None:
                self._misses += 1
                return None
            self._blocks.move_to_end(key)
            self._hits += 1
            return found[0]

    def resident_windows(self, owner, generation):
        """Identify reusable windows before reads in this view can evict any of them."""
        with self._lock:
            if generation != self._generation or not self._budget:
                return set()
            self._refresh_limit()
            return {window for source, window in self._blocks if source is owner}

    def permits(self, size, generation):
        with self._lock:
            if generation != self._generation or not self._budget:
                return False
            self._refresh_limit()
            return size <= self._limit

    def put(self, owner, window, xyz, records, generation):
        size = xyz.nbytes + records.nbytes
        with self._lock:
            if generation != self._generation or not self._budget:
                return
            self._refresh_limit()
            if size > self._limit:
                return
            key = (owner, window)
            previous = self._blocks.pop(key, None)
            if previous is not None:
                self._used -= previous[1]
            self._trim(self._limit - size)
            self._blocks[key] = ((xyz, records), size)
            self._used += size

    def _refresh_limit(self):
        now = monotonic()
        if now < self._next_check:
            return
        if self._budget:
            try:
                memory = psutil.virtual_memory()
            except OSError:
                self._limit = 0
            else:
                reserve = max(4 * _GIB, memory.total // 10)
                self._limit = min(self._budget, max(0, self._used + memory.available - reserve))
        else:
            self._limit = 0
        self._next_check = now + .5
        self._trim(self._limit)

    def _trim(self, limit):
        while self._used > limit:
            _, (_, size) = self._blocks.popitem(last=False)
            self._used -= size
