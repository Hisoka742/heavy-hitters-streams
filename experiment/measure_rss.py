"""Прирост оперативной памяти процесса (RSS) при обработке длинного потока.

Запуск: python measure_rss.py <алгоритм> <m> <n>
Каждый алгоритм измеряется в отдельном процессе. Поток порождается порциями по
10^6 элементов, поэтому сам он памяти почти не занимает.
"""
import json
import sys

import numpy as np
import psutil

import heavy_hitters as hh

name, m, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CHUNK, UNIVERSE, ALPHA = 10**6, 10**7, 1.1

make = {"MG": lambda: hh.MisraGries(m - 1), "SS": lambda: hh.SpaceSaving(m),
        "CM": lambda: hh.CountMinHeap(4, 2048, 200), "exact": hh.ExactCounter}[name]
rng = np.random.default_rng(2026)
cdf = np.cumsum(np.arange(1, UNIVERSE + 1, dtype=float) ** -ALPHA)
cdf /= cdf[-1]


def chunk():
    return np.searchsorted(cdf, rng.random(CHUNK)).astype(np.int64)


make().extend(chunk())                      # прогрев: компиляция и генератор
process = psutil.Process()
base = process.memory_info().rss
algo, peak = make(), 0
for _ in range(n // CHUNK):
    algo.extend(chunk())
    peak = max(peak, process.memory_info().rss - base)
print(json.dumps({"rss_mb": max(peak, 0) / 2**20, "struct_mb": algo.nbytes / 2**20}))
