"""Who else uses the drive: every INTERVAL s, the drive's read and write rates (/sys/block/<dev>/stat, every tenant of
the host), this container's (the cgroup's io.stat for the same device) and the difference, which is the other tenants'
and the host's. The vast4xb box's drive is shared: its host has 8 GPUs and we hold 4 (LOG.md, 2026-12-17).
  python3 -I iomon.py [device, default nvme0n1] [interval s, default 10] [seconds in all, default 0 = until killed]
Prints one line an interval: UTC time, then MB/s for drive read/write, ours read/write, others read/write.
"""
import sys
import time

DEV = sys.argv[1] if len(sys.argv) > 1 else "nvme0n1"
INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
TOTAL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
MAJMIN = open(f"/sys/block/{DEV}/dev").read().strip()


def drive():
    f = open(f"/sys/block/{DEV}/stat").read().split()
    return int(f[2]) * 512, int(f[6]) * 512  # sectors read, sectors written


def ours():
    for line in open("/sys/fs/cgroup/io.stat"):
        parts = line.split()
        if parts and parts[0] == MAJMIN:
            kv = dict(p.split("=") for p in parts[1:])
            return int(kv["rbytes"]), int(kv["wbytes"])
    return 0, 0


def main():
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {DEV} ({MAJMIN}) every {INTERVAL:.0f} s; MB/s: "
          "drive_r drive_w ours_r ours_w others_r others_w", flush=True)
    t0 = time.time()
    d0, o0 = drive(), ours()
    while True:
        time.sleep(INTERVAL)
        t1 = time.time()
        d1, o1 = drive(), ours()
        dt = t1 - t0
        dr, dw = (d1[0] - d0[0]) / dt / 1e6, (d1[1] - d0[1]) / dt / 1e6
        orr, ow = (o1[0] - o0[0]) / dt / 1e6, (o1[1] - o0[1]) / dt / 1e6
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {dr:8.1f} {dw:8.1f} {orr:8.1f} {ow:8.1f} "
              f"{max(dr - orr, 0):8.1f} {max(dw - ow, 0):8.1f}", flush=True)
        t0, d0, o0 = t1, d1, o1
        if TOTAL and t1 - START >= TOTAL:
            return


START = time.time()
if __name__ == "__main__":
    main()
