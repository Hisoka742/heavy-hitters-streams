"""Алгоритмы поиска наиболее частых элементов в потоке (Heavy Hitters).

Две группы реализаций:

1. Эталонные, на чистом Python (``MisraGriesRef``, ``SpaceSavingRef``).
   Повторяют псевдокод дословно и служат образцом при проверке.
2. Рабочие, на Numba. Все алгоритмы, включая точный подсчёт, используют одну и
   ту же хеш-таблицу с линейным пробированием и компилируются одним и тем же
   компилятором, поэтому их время и память можно сравнивать напрямую.

Ключи потока - неотрицательные целые числа int64.
"""
import numpy as np
from numba import njit

EMPTY = np.int64(-1)


# --------------------------------------------------------------------------
# 1. Эталонные реализации
# --------------------------------------------------------------------------
class MisraGriesRef:
    """Сводка Misra-Gries с k счётчиками; delta - число общих уменьшений."""

    def __init__(self, k):
        self.k, self.n, self.delta, self.c = k, 0, 0, {}

    def update(self, x):
        self.n += 1
        c = self.c
        if x in c:
            c[x] += 1
        elif len(c) < self.k:
            c[x] = 1
        else:
            self.delta += 1
            for y in list(c):
                c[y] -= 1
                if c[y] == 0:
                    del c[y]

    def extend(self, stream):
        for x in stream:
            self.update(x)
        return self


class SpaceSavingRef:
    """Сводка Space-Saving с m счётчиками; err - верхняя граница завышения."""

    def __init__(self, m):
        self.m, self.n, self.c, self.err = m, 0, {}, {}

    def update(self, x):
        self.n += 1
        c = self.c
        if x in c:
            c[x] += 1
        elif len(c) < self.m:
            c[x], self.err[x] = 1, 0
        else:
            y = min(c, key=c.get)
            low = c.pop(y)
            del self.err[y]
            c[x], self.err[x] = low + 1, low

    def extend(self, stream):
        for x in stream:
            self.update(x)
        return self

    @property
    def min_count(self):
        return min(self.c.values()) if len(self.c) == self.m else 0


# --------------------------------------------------------------------------
# 2. Общая хеш-таблица: линейное пробирование, удаление сдвигом назад
# --------------------------------------------------------------------------
def table_size(k):
    """Степень двойки, при которой заполнение таблицы не выше 1/2."""
    return 1 << int(np.ceil(np.log2(2 * k)))


@njit(cache=True, inline="always")
def _mix(x):
    """Перемешивание битов (финализатор SplitMix64)."""
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def _find(keys, mask, x):
    """Позиция ключа x либо первой свободной ячейки его цепочки."""
    i = np.int64(_mix(x) & np.uint64(mask))
    while keys[i] != EMPTY and keys[i] != x:
        i = (i + 1) & mask
    return i


@njit(cache=True)
def _delete(keys, vals, mask, i):
    """Удаляет ячейку i и сдвигает хвост цепочки, не оставляя «надгробий»."""
    j = i
    while True:
        j = (j + 1) & mask
        if keys[j] == EMPTY:
            break
        home = np.int64(_mix(keys[j]) & np.uint64(mask))
        if ((j - home) & mask) >= ((j - i) & mask):
            keys[i], vals[i] = keys[j], vals[j]
            i = j
    keys[i] = EMPTY


# --------------------------------------------------------------------------
# 3. Misra-Gries: амортизированно O(1) на элемент
# --------------------------------------------------------------------------
@njit(cache=True)
def _mg_run(stream, k, keys, cnt, state):
    mask = len(keys) - 1
    size, delta = state[0], state[1]
    for x in stream:
        i = _find(keys, mask, x)
        if keys[i] == x:
            cnt[i] += 1
        elif size < k:
            keys[i], cnt[i] = x, 1
            size += 1
        else:
            delta += 1
            for j in range(len(keys)):
                cnt[j] -= 1
            j = 0                           # после сдвига ячейка j проверяется снова
            while j < len(keys):
                if keys[j] != EMPTY and cnt[j] == 0:
                    _delete(keys, cnt, mask, j)
                    size -= 1
                else:
                    j += 1
    state[0], state[1] = size, delta


class MisraGries:
    def __init__(self, k):
        self.k, self.n = k, 0
        self.keys = np.full(table_size(k), EMPTY)
        self.cnt = np.zeros(len(self.keys), np.int64)
        self.state = np.zeros(2, np.int64)

    def extend(self, stream):
        _mg_run(stream, self.k, self.keys, self.cnt, self.state)
        self.n += len(stream)
        return self

    @property
    def delta(self):
        return int(self.state[1])

    def items(self):
        """Ключи и нижние оценки частот."""
        used = self.keys != EMPTY
        return self.keys[used], self.cnt[used]

    @property
    def nbytes(self):
        return self.keys.nbytes + self.cnt.nbytes


# --------------------------------------------------------------------------
# 4. Space-Saving, вариант Stream-Summary: O(1) в худшем случае
# --------------------------------------------------------------------------
# Счётчики 0..m-1 с равным значением образуют группу (двусвязный список); группы
# связаны по возрастанию значения, поэтому минимум всегда лежит в первой группе.
# Тело цикла не разбито на функции намеренно: при каждом вызове Numba меняет
# счётчики ссылок всех переданных массивов, и это обходится дороже самой операции.
@njit(cache=True)
def _ss_run(stream, m, keys, slot, item, err, bucket, prv, nxt, b_val, b_head,
            b_prev, b_next, free, st):
    mask = len(keys) - 1
    size, first, nfree = st[0], st[1], st[2]
    for x in stream:
        i = _find(keys, mask, x)
        after, value = np.int64(-1), np.int64(1)
        if keys[i] != x and size < m:           # есть свободный счётчик
            c = size
            size += 1
            keys[i], slot[i], item[c], err[c] = x, c, x, 0
        else:
            if keys[i] == x:                    # элемент уже отслеживается
                c = np.int64(slot[i])
            else:                               # вытесняем минимальный
                c = np.int64(b_head[first])
                _delete(keys, slot, mask, _find(keys, mask, item[c]))
                i = _find(keys, mask, x)
                keys[i], slot[i], item[c], err[c] = x, c, x, b_val[first]
            b = np.int64(bucket[c])
            value = b_val[b] + 1
            p, q = prv[c], nxt[c]
            bn = np.int64(b_next[b])
            if p < 0 and q < 0:                 # c - единственный в группе
                if bn < 0 or b_val[bn] != value:
                    b_val[b] = value            # порядок групп не меняется
                    continue
                after = np.int64(b_prev[b])     # группа b исчезает
                if after >= 0:
                    b_next[after] = bn
                else:
                    first = bn
                b_prev[bn] = after
                free[nfree] = b
                nfree += 1
            else:                               # исключаем c из списка группы b
                if p >= 0:
                    nxt[p] = q
                else:
                    b_head[b] = q
                if q >= 0:
                    prv[q] = p
                after = b
        # Помещаем c в группу value, следующую сразу за группой after.
        g = np.int64(b_next[after]) if after >= 0 else first
        if g < 0 or b_val[g] != value:
            right = g
            nfree -= 1
            g = np.int64(free[nfree])
            b_val[g], b_head[g], b_prev[g], b_next[g] = value, -1, after, right
            if after >= 0:
                b_next[after] = g
            else:
                first = g
            if right >= 0:
                b_prev[right] = g
        h = b_head[g]
        prv[c], nxt[c], bucket[c], b_head[g] = -1, h, g, c
        if h >= 0:
            prv[h] = c
    st[0], st[1], st[2] = size, first, nfree


class SpaceSaving:
    def __init__(self, m):
        i32 = lambda size: np.full(size, -1, np.int32)
        self.m, self.n = m, 0
        self.keys = np.full(table_size(m), EMPTY)
        self.slot = i32(len(self.keys))
        self.item = np.full(m, EMPTY)
        self.err = np.zeros(m, np.int64)
        self.bucket, self.prv, self.nxt = i32(m), i32(m), i32(m)
        self.b_val = np.zeros(m + 1, np.int64)
        self.b_head, self.b_prev, self.b_next = i32(m + 1), i32(m + 1), i32(m + 1)
        self.free = np.arange(m + 1, dtype=np.int32)
        self.st = np.array([0, -1, m + 1], np.int64)  # размер, первая группа, свободно

    def _arrays(self):
        return (self.keys, self.slot, self.item, self.err, self.bucket, self.prv,
                self.nxt, self.b_val, self.b_head, self.b_prev, self.b_next,
                self.free, self.st)

    def extend(self, stream):
        _ss_run(stream, self.m, *self._arrays())
        self.n += len(stream)
        return self

    @property
    def min_count(self):
        return int(self.b_val[self.st[1]]) if self.st[0] == self.m else 0

    def items(self):
        """Ключи и верхние оценки частот."""
        s = self.st[0]
        return self.item[:s].copy(), self.b_val[self.bucket[:s]]

    def errors(self):
        return self.err[:self.st[0]].copy()

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self._arrays())


# --------------------------------------------------------------------------
# 5. Двоичная куча с обратными ссылками: O(log m) на элемент
# --------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _swap(heap, pos, val, a, b):
    heap[a], heap[b] = heap[b], heap[a]
    val[a], val[b] = val[b], val[a]
    pos[heap[a]], pos[heap[b]] = a, b


@njit(cache=True)
def _down(heap, pos, val, size, i):
    while True:
        s = 2 * i + 1
        if s >= size:
            return
        if s + 1 < size and val[s + 1] < val[s]:
            s += 1
        if val[i] <= val[s]:
            return
        _swap(heap, pos, val, i, s)
        i = s


@njit(cache=True)
def _up(heap, pos, val, i):
    while i > 0:
        p = (i - 1) >> 1
        if val[p] <= val[i]:
            return
        _swap(heap, pos, val, i, p)
        i = p


@njit(cache=True)
def _ssh_run(stream, m, keys, slot, item, err, heap, pos, val, st):
    mask = len(keys) - 1
    for x in stream:
        i = _find(keys, mask, x)
        if keys[i] == x:
            p = np.int64(pos[slot[i]])
            val[p] += 1
            _down(heap, pos, val, st[0], p)
        elif st[0] < m:
            c = st[0]
            st[0] += 1
            keys[i], slot[i], item[c], err[c] = x, c, x, 0
            heap[c], pos[c], val[c] = c, c, 1
            _up(heap, pos, val, c)
        else:
            c = np.int64(heap[0])
            _delete(keys, slot, mask, _find(keys, mask, item[c]))
            i = _find(keys, mask, x)
            keys[i], slot[i], item[c], err[c] = x, c, x, val[0]
            val[0] += 1
            _down(heap, pos, val, st[0], 0)


class SpaceSavingHeap:
    def __init__(self, m):
        self.m, self.n = m, 0
        self.keys = np.full(table_size(m), EMPTY)
        self.slot = np.full(len(self.keys), -1, np.int32)
        self.item, self.err = np.full(m, EMPTY), np.zeros(m, np.int64)
        self.heap, self.pos = np.zeros(m, np.int32), np.zeros(m, np.int32)
        self.val = np.zeros(m, np.int64)
        self.st = np.zeros(1, np.int64)

    def _arrays(self):
        return (self.keys, self.slot, self.item, self.err, self.heap, self.pos,
                self.val, self.st)

    def extend(self, stream):
        _ssh_run(stream, self.m, *self._arrays())
        self.n += len(stream)
        return self

    @property
    def min_count(self):
        return int(self.val[0]) if self.st[0] == self.m else 0

    def items(self):
        s = self.st[0]
        return self.item[:s].copy(), self.val[self.pos[:s]]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self._arrays())


# --------------------------------------------------------------------------
# 6. Count-Min Sketch с кучей из h кандидатов
# --------------------------------------------------------------------------
@njit(cache=True)
def _cm_run(stream, table, seeds, h, keys, slot, item, heap, pos, val, st):
    d, w = table.shape
    wmask = np.uint64(w - 1)
    mask = len(keys) - 1
    for x in stream:
        est = np.int64(0x7FFFFFFFFFFFFFFF)
        for r in range(d):
            j = np.int64(_mix(x ^ seeds[r]) & wmask)
            table[r, j] += 1
            if table[r, j] < est:
                est = table[r, j]
        i = _find(keys, mask, x)
        if keys[i] == x:
            p = np.int64(pos[slot[i]])
            val[p] = est
            _down(heap, pos, val, st[0], p)
        elif st[0] < h:
            c = st[0]
            st[0] += 1
            keys[i], slot[i], item[c] = x, c, x
            heap[c], pos[c], val[c] = c, c, est
            _up(heap, pos, val, c)
        elif est > val[0]:
            c = np.int64(heap[0])
            _delete(keys, slot, mask, _find(keys, mask, item[c]))
            i = _find(keys, mask, x)
            keys[i], slot[i], item[c] = x, c, x
            val[0] = est
            _down(heap, pos, val, st[0], 0)


class CountMinHeap:
    def __init__(self, d, w, h, seed=0):
        assert w & (w - 1) == 0, "ширина w должна быть степенью двойки"
        self.n, self.h = 0, h
        self.table = np.zeros((d, w), np.int64)
        self.seeds = np.random.default_rng(seed).integers(1, 2**62, d)
        self.keys = np.full(table_size(h), EMPTY)
        self.slot = np.full(len(self.keys), -1, np.int32)
        self.item = np.full(h, EMPTY)
        self.heap, self.pos = np.zeros(h, np.int32), np.zeros(h, np.int32)
        self.val = np.zeros(h, np.int64)
        self.st = np.zeros(1, np.int64)

    def extend(self, stream):
        _cm_run(stream, self.table, self.seeds, self.h, self.keys, self.slot,
                self.item, self.heap, self.pos, self.val, self.st)
        self.n += len(stream)
        return self

    def items(self):
        s = self.st[0]
        return self.item[:s].copy(), self.val[self.pos[:s]]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.table, self.seeds, self.keys, self.slot,
                                      self.item, self.heap, self.pos, self.val))


# --------------------------------------------------------------------------
# 7. Точный подсчёт: та же таблица, но с удвоением при заполнении 1/2
# --------------------------------------------------------------------------
@njit(cache=True)
def _exact_run(stream, keys, cnt, size):
    mask = len(keys) - 1
    for x in stream:
        i = _find(keys, mask, x)
        if keys[i] == x:
            cnt[i] += 1
            continue
        keys[i], cnt[i] = x, 1
        size += 1
        if 2 * size > len(keys):
            old_k, old_c = keys, cnt
            keys = np.full(2 * len(old_k), EMPTY)
            cnt = np.zeros(2 * len(old_k), np.int64)
            mask = len(keys) - 1
            for j in range(len(old_k)):
                if old_k[j] != EMPTY:
                    q = _find(keys, mask, old_k[j])
                    keys[q], cnt[q] = old_k[j], old_c[j]
    return keys, cnt, size


class ExactCounter:
    def __init__(self):
        self.n, self.size = 0, 0
        self.keys, self.cnt = np.full(1024, EMPTY), np.zeros(1024, np.int64)

    def extend(self, stream):
        self.keys, self.cnt, self.size = _exact_run(stream, self.keys, self.cnt,
                                                    self.size)
        self.n += len(stream)
        return self

    def items(self):
        used = self.keys != EMPTY
        return self.keys[used], self.cnt[used]

    @property
    def nbytes(self):
        return self.keys.nbytes + self.cnt.nbytes


# --------------------------------------------------------------------------
# 8. Слияние сводок Misra-Gries (Agarwal et al., 2013)
# --------------------------------------------------------------------------
def merge_mg(parts, k):
    """parts - список (ключи, счётчики, delta). Возвращает такую же тройку."""
    keys = np.concatenate([p[0] for p in parts])
    vals = np.concatenate([p[1] for p in parts])
    delta = sum(p[2] for p in parts)
    uniq, inv = np.unique(keys, return_inverse=True)
    total = np.bincount(inv, weights=vals, minlength=len(uniq)).astype(np.int64)
    if len(uniq) > k:
        cut = int(np.partition(total, len(uniq) - k - 1)[len(uniq) - k - 1])
        keep = total > cut
        uniq, total, delta = uniq[keep], total[keep] - cut, delta + cut
    return uniq, total, delta


# --------------------------------------------------------------------------
# 9. Генерация потоков
# --------------------------------------------------------------------------
def zipf_counts(n, universe, alpha):
    """Целые частоты f_1 >= f_2 >= ... с суммой n, пропорциональные i^-alpha."""
    p = np.arange(1, universe + 1, dtype=float) ** -alpha
    raw = n * p / p.sum()
    f = np.floor(raw).astype(np.int64)
    rest = n - f.sum()
    f[np.argsort(-(raw - f), kind="stable")[:rest]] += 1
    return np.sort(f)[::-1]


def make_stream(f, order="random", seed=0):
    """Поток с частотами f. Ключ элемента равен его рангу (0 - самый частый)."""
    rng = np.random.default_rng(seed)
    ids = np.arange(len(f), dtype=np.int64)
    if order == "random":
        s = np.repeat(ids, f)
        rng.shuffle(s)
        return s
    if order == "descending":           # сначала частые
        return np.repeat(ids, f)
    if order == "ascending":            # сначала редкие
        return np.repeat(ids[::-1], f[::-1])
    if order == "blocks":               # каждый элемент одним сплошным блоком
        p = rng.permutation(len(f))
        return np.repeat(ids[p], f[p])
    if order == "round_robin":          # по одному вхождению каждого за проход
        s = np.repeat(ids, f)
        occurrence = np.arange(len(s)) - np.repeat(np.cumsum(f) - f, f)
        return s[np.lexsort((s, occurrence))]
    raise ValueError(order)
