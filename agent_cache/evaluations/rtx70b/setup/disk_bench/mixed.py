"""Read and write together, as a disk tier does: O_DIRECT 5 MiB page files (page_files.py's layout) on /mnt/ssd.
1. Fill: 4 writers write FILL GB of page files.
2. Reads alone: R readers each read random filled files for SECONDS s, for each R in READERS.
3. Mixed: 4 writers write new files while 4 readers read random filled files, for SECONDS s.
Prints GB/s for each, and the mixed phase every 10 s; deletes its files at the end. Run with the disk otherwise idle;
it needs FILL + 4 x SECONDS x 7 GB/s + 50 GB free (estimate).
  python3 -I mixed.py [FILL GB, default 200] [SECONDS, default 60] [readers, comma list, default 4,8,16]
"""
import mmap
import os
import random
import shutil
import sys
import time
from multiprocessing import Array, Process

DIR = "/mnt/ssd/baselines/disk_bench_mixed"
SIZE = 64 * 81920
GB = 1e9


def writer(w, n, deadline, done, prefix):
    buf = mmap.mmap(-1, SIZE)
    buf.write(os.urandom(SIZE))
    for i in range(n):
        if time.time() > deadline:
            return
        fd = os.open(f"{DIR}/{prefix}{w}_{i}.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
        os.write(fd, buf)
        os.close(fd)
        done[w] = i + 1


def reader(r, names, deadline, done):
    buf = mmap.mmap(-1, SIZE)
    rng = random.Random(r)  # fixed seeds: each reader's file order is reproducible
    i = 0
    while time.time() < deadline:
        fd = os.open(f"{DIR}/{rng.choice(names)}", os.O_RDONLY | os.O_DIRECT)
        os.readv(fd, [buf])
        os.close(fd)
        i += 1
        done[r] = i


def run(procs, counters, seconds, label, tick=0):
    t0 = time.time()
    for p in procs:
        p.start()
    last, lastb = t0, [sum(c) for c in counters]
    while any(p.is_alive() for p in procs):
        time.sleep(1)
        now = time.time()
        if tick and now - last >= tick:
            b = [sum(c) for c in counters]
            rates = [(b[i] - lastb[i]) * SIZE / (now - last) / GB for i in range(len(b))]
            print(f"  {now - t0:6.1f} s  " + "  ".join(f"{r:6.2f}" for r in rates) + " GB/s", flush=True)
            last, lastb = now, b
    d = time.time() - t0
    return d, [sum(c) * SIZE for c in counters]


def main():
    fill = float(sys.argv[1]) if len(sys.argv) > 1 else 200
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 60
    readers = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "4,8,16").split(",")]
    need = fill * GB + 4 * seconds * 7 * GB + 50 * GB
    st = os.statvfs("/mnt/ssd")
    if st.f_bavail * st.f_frsize < need:
        sys.exit(f"STOP: {st.f_bavail * st.f_frsize / GB:.0f} GB free on /mnt/ssd, the test needs {need / GB:.0f}")
    if os.path.exists(DIR):
        sys.exit(f"STOP: {DIR} exists (an interrupted test?); delete it first")
    os.makedirs(DIR)
    n = int(fill * GB / SIZE / 4) + 1
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} fill: 4 writers x {n} files ({4 * n * SIZE / GB:.0f} GB)", flush=True)
    done = Array("q", 4)
    d, (b,) = run([Process(target=writer, args=(w, n, 1e18, done, "f")) for w in range(4)], [done], 0, "fill")
    print(f"FILL {b / GB:.1f} GB in {d:.0f} s ({b / d / GB:.2f} GB/s)", flush=True)
    names = sorted(os.listdir(DIR))
    for k in readers:
        rd = Array("q", k)
        d, (b,) = run([Process(target=reader, args=(r, names, time.time() + seconds, rd)) for r in range(k)], [rd],
                      seconds, "read")
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} READ {k} readers: {b / GB:.1f} GB in {d:.0f} s "
              f"({b / d / GB:.2f} GB/s)", flush=True)
    wd, rd = Array("q", 4), Array("q", 4)
    end = time.time() + seconds
    procs = [Process(target=writer, args=(w, 10**9, end, wd, "m")) for w in range(4)]
    procs += [Process(target=reader, args=(r, names, end, rd)) for r in range(4)]
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} mixed: 4 writers + 4 readers for {seconds:.0f} s; every 10 s "
          "write, read", flush=True)
    d, (bw, br) = run(procs, [wd, rd], seconds, "mixed", tick=10)
    print(f"MIXED write {bw / GB:.1f} GB ({bw / d / GB:.2f} GB/s) + read {br / GB:.1f} GB ({br / d / GB:.2f} GB/s) = "
          f"{(bw + br) / d / GB:.2f} GB/s in {d:.0f} s", flush=True)
    shutil.rmtree(DIR)


if __name__ == "__main__":
    main()
