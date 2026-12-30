"""Проверка свойств, доказанных в теоретической части. Запуск: pytest"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
import heavy_hitters as hh  # noqa: E402

ORDERS = ["random", "descending", "ascending", "blocks", "round_robin"]
arr = lambda values: np.array(values, dtype=np.int64)


def as_dict(sketch):
    keys, values = sketch.items()
    return dict(zip(keys.tolist(), values.tolist()))


def delta_star(f, m):
    f = np.sort(np.asarray(f))[::-1]
    return min((f.sum() - f[:t].sum()) / (m - t) for t in range(min(m, len(f) + 1)))


def random_streams(count=300, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        universe, n, m = (int(rng.integers(1, high)) for high in (60, 400, 20))
        p = np.arange(1, universe + 1) ** -rng.choice([0, 0.8, 1.5])
        yield rng.choice(universe, n, p=p / p.sum()).astype(np.int64), m


EDGE_CASES = [
    (arr([7]), 1),
    (arr([5] * 100), 3),                        # один и тот же элемент
    (np.arange(100, dtype=np.int64), 7),        # все элементы различны
    (arr([1, 2, 3] * 10), 50),                  # счётчиков больше, чем элементов
    (arr([1, 2, 1, 3, 1, 1, 2]), 1),            # алгоритм Бойера-Мура
    (arr([2**62, 0, 2**62, 2**61, 0, 1]), 2),   # большие ключи
]
STREAMS = EDGE_CASES + list(random_streams())


def test_worked_example():
    """Пример из раздела 6 теоретической части."""
    stream = "abacabdaeabf"
    mg, ss = hh.MisraGriesRef(2).extend(stream), hh.SpaceSavingRef(3).extend(stream)
    assert (mg.c, mg.delta) == ({"a": 2, "f": 1}, 3)
    assert (ss.c, ss.min_count) == ({"a": 5, "f": 4, "b": 3}, 3)


def test_exact_counter():
    for s, _ in STREAMS:
        assert as_dict(hh.ExactCounter().extend(s)) == Counter(s.tolist())


def test_misra_gries():
    for s, k in STREAMS:
        f, mg = Counter(s.tolist()), hh.MisraGries(k).extend(s)
        ref, M = hh.MisraGriesRef(k).extend(s.tolist()), as_dict(mg)
        assert (M, mg.delta) == (ref.c, ref.delta)
        assert sum(M.values()) + (k + 1) * mg.delta == len(s)
        assert all(f[x] - mg.delta <= M.get(x, 0) <= f[x] for x in f)
        assert mg.delta <= delta_star(list(f.values()), k + 1)


@pytest.mark.parametrize("cls", [hh.SpaceSaving, hh.SpaceSavingHeap])
def test_space_saving(cls):
    for s, m in STREAMS:
        f, ss = Counter(s.tolist()), cls(m).extend(s)
        S, mu = as_dict(ss), ss.min_count
        assert sum(S.values()) == len(s) and mu <= len(s) // m
        assert all(f[x] <= S.get(x, mu) <= f[x] + mu for x in f)


def test_equivalence():
    """Space-Saving с k+1 счётчиками равен Misra-Gries с k счётчиками плюс delta."""
    for s, k in STREAMS:
        mg, ss = hh.MisraGries(k).extend(s), hh.SpaceSaving(k + 1).extend(s)
        M, S = as_dict(mg), as_dict(ss)
        assert ss.min_count == mg.delta
        assert all(S.get(x, mg.delta) == M.get(x, 0) + mg.delta for x in set(s.tolist()))


def test_count_min_never_underestimates():
    for s, h in STREAMS:
        f = Counter(s.tolist())
        assert all(v >= f[x] for x, v in as_dict(hh.CountMinHeap(3, 16, h).extend(s)).items())


@pytest.mark.parametrize("order", ORDERS)
def test_stream_order(order):
    f = hh.zipf_counts(20_000, 2_000, 1.1)
    s = hh.make_stream(f, order, seed=1)
    assert np.array_equal(np.bincount(s, minlength=len(f)), f)
    mg = hh.MisraGries(49).extend(s)
    M, bound = as_dict(mg), delta_star(f, 50)
    assert mg.delta <= bound
    assert all(i in M for i in np.flatnonzero(f > bound).tolist())


@pytest.mark.parametrize("parts", [2, 7, 16])
def test_merge(parts):
    f, k = hh.zipf_counts(20_000, 2_000, 1.1), 49
    summaries = [hh.MisraGries(k).extend(p)
                 for p in np.array_split(hh.make_stream(f, seed=2), parts)]
    keys, values, delta = hh.merge_mg([(*mg.items(), mg.delta) for mg in summaries], k)
    M = dict(zip(keys.tolist(), values.tolist()))
    assert len(M) <= k and delta <= delta_star(f, k + 1)
    assert all(c - delta <= M.get(i, 0) <= c for i, c in enumerate(f.tolist()))


def test_batches_give_same_result():
    s = hh.make_stream(hh.zipf_counts(20_000, 2_000, 1.1), seed=3)
    for cls in (hh.MisraGries, hh.SpaceSaving, hh.SpaceSavingHeap):
        whole, batches = cls(40).extend(s), cls(40)
        for part in np.array_split(s, 9):
            batches.extend(part)
        assert as_dict(whole) == as_dict(batches)
