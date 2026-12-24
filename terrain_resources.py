"""Machine limits for one whole-site terrain job."""

from dataclasses import dataclass
import os

import psutil


GIB = 1 << 30
CPU_KEY = "terrainCpuWorkers"
RAM_KEY = "terrainRamGiB"
GRAPHICS_KEY = "terrainProtectGraphics"
GRAPHICS_POINTS_KEY = "terrainGraphicsPreviewPoints"
DEFAULT_GRAPHICS_POINTS = 100_000


@dataclass(frozen=True)
class TerrainResources:
    cpu_workers: int
    memory_bytes: int


@dataclass(frozen=True)
class TerrainHardware:
    cpu_count: int
    total_bytes: int
    available_bytes: int

    @classmethod
    def detect(cls):
        memory = psutil.virtual_memory()
        return cls(os.process_cpu_count() or os.cpu_count() or 1, memory.total, memory.available)

    @property
    def ram_gib(self):
        return max(1, self.total_bytes // GIB)

    @property
    def default_ram_gib(self):
        return max(1, min(16, self.ram_gib // 4))

    def budgets(self, prefs):
        cpu = prefs.value(CPU_KEY, min(8, self.cpu_count), type=int)
        ram = prefs.value(RAM_KEY, self.default_ram_gib, type=int)
        return min(self.cpu_count, max(1, cpu)), min(self.ram_gib, max(1, ram))

    def plan(self, cpu_workers, ram_gib):
        reserve = min(4 * GIB, self.total_bytes // 8) + self.total_bytes // 20
        available = max(0, self.available_bytes - reserve)
        return TerrainResources(min(self.cpu_count, max(1, cpu_workers)), min(ram_gib * GIB, available))
