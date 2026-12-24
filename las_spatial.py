"""Build compact record envelopes for targeted LAS and LAZ display reads."""

from __future__ import annotations

import numpy as np


class LasBlockIndex:
    """Index contiguous source ranges without retaining point coordinates or attributes."""

    def __init__(self, point_count, chunk_size, *, compressed):
        self.point_count = int(point_count)
        self.block_size = chunk_size if compressed else min(chunk_size, 4096)
        groups = (self.point_count + self.block_size - 1) // self.block_size
        self.low, self.high = (np.empty((groups, 3), dtype=np.float64) for _ in range(2))
        self._indexed = 0
        self._groups_per_read = max(1, chunk_size // self.block_size)

    @property
    def ready(self):
        return self._indexed == len(self.low)

    @property
    def indexed_records(self):
        return min(self.point_count, self._indexed * self.block_size)

    def build(self, read_points, cancelled):
        """Continue a canceled pass at its first unindexed record group."""
        while not self.ready and not cancelled():
            start = self._indexed * self.block_size
            stop = min(self.point_count, start + self._groups_per_read * self.block_size)
            xyz = read_points(start, stop)
            if len(xyz) != stop - start:
                raise ValueError("The LAS point count does not match the stored records.")
            whole, tail = divmod(len(xyz), self.block_size)
            if whole:
                # Reduce contiguous coordinates within each block. This avoids
                # strided reductions over interleaved XYZ for the full LAS pass.
                coordinates = np.ascontiguousarray(xyz[:whole * self.block_size].T)
                grouped = coordinates.reshape(3, whole, self.block_size)
                target = slice(self._indexed, self._indexed + whole)
                self.low[target] = grouped.min(axis=2).T
                self.high[target] = grouped.max(axis=2).T
                self._indexed += whole
            if tail:
                self.low[self._indexed] = xyz[-tail:].min(axis=0)
                self.high[self._indexed] = xyz[-tail:].max(axis=0)
                self._indexed += 1

    def intersecting(self, minimum, maximum):
        if not self.ready:
            raise ValueError("The LAS display index is incomplete.")
        keep = ((self.low[:, :len(minimum)] <= maximum) & (self.high[:, :len(minimum)] >= minimum)).all(axis=1)
        starts = np.flatnonzero(keep) * self.block_size
        return np.column_stack((starts, np.minimum(starts + self.block_size, self.point_count)))

    def narrow(self, bounds):
        if not len(self.low):
            return False
        extent = self.high[:, :2].max(axis=0) - self.low[:, :2].min(axis=0)
        width = bounds[2:] - bounds[:2]
        relative_size = np.minimum(width / np.maximum(extent, 1e-9), 1.)
        return np.prod(relative_size) <= .025

    def display_ranges(self, windows, read_budget, bounds, *, spread=False):
        """Prioritize an indexed block in each occupied area before filling the read budget."""
        counts = windows[:, 1] - windows[:, 0]
        if counts.sum() <= read_budget:
            return windows, windows[:0]
        groups = max(1, read_budget // counts.max())
        if spread:
            # A few entire LAZ blocks leave most scan strips unrepresented.
            # Read shorter portions across more blocks while bounding seeks.
            groups = min(len(windows), max(groups, min(read_budget, 96)))
        side = int(np.sqrt(groups))
        blocks = windows[:, 0] // self.block_size
        minimum, maximum = bounds[:2], bounds[2:]
        low = np.maximum(self.low[blocks, :2], minimum)
        high = np.minimum(self.high[blocks, :2], maximum)
        center = (low + high) / 2.
        cells = ((center - minimum) / np.maximum(maximum - minimum, 1e-9) * side).astype(np.intp)
        cells = np.minimum(cells, side - 1)
        _, representatives = np.unique(cells[:, 0] * side + cells[:, 1], return_index=True)
        remaining = np.ones(len(windows), dtype=bool)
        remaining[representatives] = False
        choices = np.flatnonzero(remaining)
        rest = groups - len(representatives)
        if rest:
            remaining[choices[np.linspace(0, len(choices) - 1, rest, dtype=np.intp)]] = False
        selected = windows[~remaining]
        if spread:
            width, extra = divmod(read_budget, groups)
            widths = np.minimum(counts[~remaining], width + (np.arange(groups) < extra))
            fraction = np.remainder(np.arange(groups) * .6180339887498949, 1.)
            starts = selected[:, 0] + ((counts[~remaining] - widths) * fraction).astype(np.int64)
            stops = starts + widths
            unvisited = np.concatenate((windows[remaining],
                                        np.column_stack((selected[:, 0], starts)),
                                        np.column_stack((stops, selected[:, 1]))))
            unvisited = unvisited[unvisited[:, 0] < unvisited[:, 1]]
            return np.column_stack((starts, stops)), unvisited[np.argsort(unvisited[:, 0])]
        return selected, windows[remaining]


def display_rows(windows, read_budget):
    """Spread a bounded read across all matching ranges of a memory-mapped LAS."""
    starts, stops = windows.T
    offsets = np.cumsum(stops - starts)
    if not len(offsets) or offsets[-1] <= read_budget:
        return None
    cuts = np.linspace(0, offsets[-1], read_budget + 1, dtype=np.int64)
    # Vary the sample offset in each interval so regular rows do not repeatedly
    # sample the same part of a scan pattern.
    fraction = np.remainder(np.arange(read_budget) * .6180339887498949, 1.)
    ranks = cuts[:-1] + (np.diff(cuts) * fraction).astype(np.int64)
    ranges = np.searchsorted(offsets, ranks, side="right")
    return ranks + (stops - offsets)[ranges]


def unread_mapped_rows(first, stop, sampled):
    """Select records in an indexed range that were absent from the broad sample."""
    start, end = np.searchsorted(sampled, (first, stop))
    if start == end:
        return slice(first, stop)
    unread = np.ones(stop - first, dtype=bool)
    unread[sampled[start:end] - first] = False
    return np.flatnonzero(unread) + first
