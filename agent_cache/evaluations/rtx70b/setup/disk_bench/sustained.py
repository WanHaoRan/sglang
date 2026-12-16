"""Sustained O_DIRECT write rate of page files on /mnt/ssd: tells a drive whose writes hold from one whose writes collapse
once a write cache fills (evaluations/rtx70b/LOG.md, 2026-12-16: the FIKWOT FX991 of the Vast box took about 50 GB at
5 GB/s, then 0.07 to 0.3 GB/s). Writers as page_files.py's: one a TP rank, 5 MiB files (64 tokens x 81,920 B) from a
page-aligned buffer. Prints the rate every 10 s; then the rate over the first 50 GB, from 50 to 100 GB and from 100 GB
on, and the slowest 10 s past 100 GB; then reads every file back and deletes them. Run with the disk otherwise idle; it
needs TOTAL + 50 GB free.
  python3 -I sustained.py [TOTAL GB, default 300] [writers, default 4] [most seconds of writing, default 1800]
"""
import mmap
import os
import sys
import time
from multiprocessing import Array, Process

DIR = "/mnt/ssd/baselines/disk_bench_sustained"
SIZE = 64 * 81920
GB = 1e9


def write(w, n, deadline, done):
    buf = mmap.mmap(-1, SIZE)
    buf.write(os.urandom(SIZE))
    for i in range(n):
        if time.time() > deadline:
            return
        fd = os.open(f"{DIR}/w{w}_{i}.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
        os.write(fd, buf)
        os.close(fd)
        done[w] = i + 1


def read(w, n):
    buf = mmap.mmap(-1, SIZE)
    for i in range(n):
        fd = os.open(f"{DIR}/w{w}_{i}.bin", os.O_RDONLY | os.O_DIRECT)
        os.readv(fd, [buf])
        os.close(fd)


def rate_between(samples, lo, hi):
    # GB/s from the first 1 s sample at or past lo bytes to the last at or below hi
    start = next(((t, b) for t, b in samples if b >= lo), None)
    ends = [(t, b) for t, b in samples if start is not None and t > start[0] and b <= hi]
    if not ends:
        return None
    return (ends[-1][1] - start[1]) / (ends[-1][0] - start[0]) / GB


def main():
    total = float(sys.argv[1]) if len(sys.argv) > 1 else 300
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    max_s = float(sys.argv[3]) if len(sys.argv) > 3 else 1800
    n = int(total * GB / SIZE / k) + 1
    st = os.statvfs("/mnt/ssd")
    free = st.f_bavail * st.f_frsize
    if free < n * k * SIZE + 50 * GB:
        sys.exit(f"STOP: {free / GB:.0f} GB free on /mnt/ssd, the test needs {n * k * SIZE / GB + 50:.0f}")
    if os.path.exists(DIR):
        sys.exit(f"STOP: {DIR} exists (an interrupted test?); delete it first")
    os.makedirs(DIR)
    done = Array("q", k)
    t_start = time.time()
    ps = [Process(target=write, args=(w, n, t_start + max_s, done)) for w in range(k)]
    for p in ps:
        p.start()
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {k} writers, at most {n * k * SIZE / GB:.0f} GB or {max_s:.0f} s",
          flush=True)
    samples, printed, tens = [(0.0, 0)], (0.0, 0), []
    alive = True
    while alive:
        time.sleep(1)
        alive = any(p.is_alive() for p in ps)
        t, b = time.time() - t_start, sum(done) * SIZE
        samples.append((t, b))
        if t - printed[0] >= 10 or not alive:
            r = (b - printed[1]) / (t - printed[0]) / GB
            tens.append((printed[1], r))
            print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {t:7.1f} s  {r:6.2f} GB/s  total {b / GB:7.1f} GB", flush=True)
            printed = (t, b)
    t_w, b_w = samples[-1]
    parts = []
    for lo, hi, name in ((0, 50 * GB, "first 50 GB"), (50 * GB, 100 * GB, "50 to 100 GB"), (100 * GB, 1e18, "from 100 GB")):
        r = rate_between(samples, lo, hi)
        parts.append(f"{name} {r:.2f} GB/s" if r is not None else f"{name} not reached")
    late = [r for b0, r in tens if b0 >= 100 * GB]
    print(f"WRITE {b_w / GB:.1f} GB in {t_w:.0f} s ({b_w / t_w / GB:.2f} GB/s): " + "; ".join(parts)
          + (f"; slowest 10 s from 100 GB {min(late):.2f} GB/s" if late else ""), flush=True)
    counts = list(done)
    t = time.time()
    readers = [Process(target=read, args=(w, counts[w])) for w in range(k)]
    for p in readers:
        p.start()
    for p in readers:
        p.join()
    d = time.time() - t
    print(f"READ {sum(counts) * SIZE / GB:.1f} GB in {d:.0f} s ({sum(counts) * SIZE / d / GB:.2f} GB/s)", flush=True)
    for f in os.listdir(DIR):
        os.unlink(f"{DIR}/{f}")
    os.rmdir(DIR)


if __name__ == "__main__":
    main()
