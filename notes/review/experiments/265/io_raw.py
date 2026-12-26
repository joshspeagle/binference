"""Raw sequential read rate of this machine's disk, cold: buffered, O_DIRECT and memory-mapped."""

import mmap
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

p, gb = sys.argv[1], float(sys.argv[2])
n = int(gb * 2**30) // 2**24 * 2**24
if not os.path.exists(p) or os.path.getsize(p) != n:
    rng = np.random.default_rng(0)
    b = rng.bytes(2**26)
    t = time.perf_counter()
    with open(p, "wb") as f:
        for i in range(n // 2**26):
            f.write(b)
        f.truncate(n)
        f.flush()
        os.fsync(f.fileno())
    print(f"write {n / 1e9 / (time.perf_counter() - t):.2f} GB/s")


def cold():
    fd = os.open(p, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def readall(flags, block, threads):
    fd = os.open(p, os.O_RDONLY | flags)
    loc = threading.local()

    def one(o):
        if not hasattr(loc, "b"):
            loc.b = mmap.mmap(-1, block)
        return os.preadv(fd, [loc.b], o)

    with ThreadPoolExecutor(threads) as ex:
        tot = sum(ex.map(one, range(0, n, block)))
    os.close(fd)
    assert tot == n


def mm():
    a = np.memmap(p, dtype=np.uint64, mode="r")
    for i in range(0, a.size, 2**20):
        a[i : i + 2**20].max()


for rep in range(2):
    for name, f in [
        ("buffered 1 thread 8MB", lambda: readall(0, 2**23, 1)),
        ("buffered 4 threads 8MB", lambda: readall(0, 2**23, 4)),
        ("direct 1 thread 8MB", lambda: readall(os.O_DIRECT, 2**23, 1)),
        ("direct 4 threads 8MB", lambda: readall(os.O_DIRECT, 2**23, 4)),
        ("direct 16 threads 8MB", lambda: readall(os.O_DIRECT, 2**23, 16)),
        ("memmap max()", mm),
    ]:
        cold()
        t = time.perf_counter()
        f()
        dt = time.perf_counter() - t
        print(f"cold {name:26s} {n / 1e9 / dt:6.2f} GB/s", flush=True)
t = time.perf_counter()
readall(0, 2**23, 4)
print(f"cached buffered 4 threads {n / 1e9 / (time.perf_counter() - t):.2f} GB/s")
