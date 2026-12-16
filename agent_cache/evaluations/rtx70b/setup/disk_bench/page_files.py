"""O_DIRECT write and read rate of page-sized files on /mnt/ssd, as the SGLang L3 lays them out at TP 4: four writers
(one a rank), each writing N files of 64 tokens x 81,920 B = 5 MiB from a page-aligned buffer, then reading them back
(evaluations/rtx70b/LOG.md, 2026-12-16: the ssd stage's write backlog). Deletes its files at the end. Run with the disk
otherwise idle.
  python3 -I page_files.py [files a writer, default 400] [writers, default 4]
"""
import mmap
import os
import sys
import time
from multiprocessing import Pool

DIR = "/mnt/ssd/baselines/disk_bench"
SIZE = 64 * 81920


def write(args):
    w, n = args
    buf = mmap.mmap(-1, SIZE)
    buf.write(os.urandom(SIZE))
    t = time.perf_counter()
    for i in range(n):
        fd = os.open(f"{DIR}/w{w}_{i}.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
        os.write(fd, buf)
        os.close(fd)
    return time.perf_counter() - t


def read(args):
    w, n = args
    buf = mmap.mmap(-1, SIZE)
    t = time.perf_counter()
    for i in range(n):
        fd = os.open(f"{DIR}/w{w}_{i}.bin", os.O_RDONLY | os.O_DIRECT)
        os.readv(fd, [buf])
        os.close(fd)
    return time.perf_counter() - t


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(DIR, exist_ok=True)
    total = n * k * SIZE
    with Pool(k) as p:
        t = time.perf_counter()
        p.map(write, [(w, n) for w in range(k)])
        dw = time.perf_counter() - t
        t = time.perf_counter()
        p.map(read, [(w, n) for w in range(k)])
        dr = time.perf_counter() - t
    for f in os.listdir(DIR):
        os.unlink(f"{DIR}/{f}")
    os.rmdir(DIR)
    print(f"{k} writers x {n} files of {SIZE} B = {total / 1e9:.2f} GB: write {total / dw / 1e9:.2f} GB/s ({dw:.1f} s), "
          f"read {total / dr / 1e9:.2f} GB/s ({dr:.1f} s)")
