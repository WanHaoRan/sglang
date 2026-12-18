#!/usr/bin/env python3
"""Download the image's missing layer blobs in parallel byte ranges, for when Docker Hub is slow per connection.

On the vast4xb box (2026-12-17) fetch_image_rootfs.py's one connection a layer got about 0.3 MB/s each, while 8
fresh range requests together got about 57 MB/s (evaluations/rtx70b/LOG.md). This script fills
OUT/blobs/sha256/<hex> for every layer in OUT/manifest.json that is not there yet, from 32 MiB ranges fetched by
WORKERS threads, and keeps a blob only if its sha256 equals its digest. It only downloads: run fetch_image_rootfs.py
OUT afterwards, which checks the index and manifest digests again, finds each blob present by its digest, and writes
layers.txt and its DONE line. Stop fetch_image_rootfs.py before running this; it removes that script's .part files.

  python3 -I fetch_image_ranges.py OUT     (WORKERS, default 16)
"""
import hashlib, json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "lmsysorg/sglang"
CHUNK = 32 << 20
OUT = sys.argv[1]
BLOBS = os.path.join(OUT, "blobs", "sha256")
_token = {"value": None, "at": 0.0}
_lock = threading.Lock()


def token():
    # Docker Hub's anonymous pull tokens last 300 s; renew after 200.
    with _lock:
        if time.time() - _token["at"] > 200:
            url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
            with urllib.request.urlopen(url, timeout=60) as r:
                _token["value"], _token["at"] = json.load(r)["token"], time.time()
        return _token["value"]


def fetch_range(digest, path, start, end):
    for attempt in range(1, 9):
        try:
            req = urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/blobs/{digest}",
                                         headers={"Authorization": f"Bearer {token()}", "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"HTTP {r.status}, not a range reply")
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"{len(data)} bytes, expected {end - start + 1}")
            fd = os.open(path, os.O_WRONLY)
            try:
                os.pwrite(fd, data, start)
            finally:
                os.close(fd)
            return len(data)
        except Exception as e:
            print(f"{digest[:19]} bytes {start}-{end} attempt {attempt}: {e}", flush=True)
            time.sleep(5 * attempt)
    raise SystemExit(f"STOP: {digest} bytes {start}-{end} failed 8 times")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def main():
    layers = json.load(open(os.path.join(OUT, "manifest.json")))["layers"]
    todo = [l for l in layers if not os.path.exists(os.path.join(BLOBS, l["digest"].split(":", 1)[1]))]
    print(f"{len(todo)} of {len(layers)} layers to fetch, {sum(l['size'] for l in todo) / 1e9:.2f} GB", flush=True)
    jobs = []
    for l in todo:
        dst = os.path.join(BLOBS, l["digest"].split(":", 1)[1])
        if os.path.exists(dst + ".part"):
            os.remove(dst + ".part")
        with open(dst + ".rng", "wb") as f:
            f.truncate(l["size"])
        jobs += [(l["digest"], dst + ".rng", s, min(s + CHUNK, l["size"]) - 1) for s in range(0, l["size"], CHUNK)]
    t, done = time.time(), 0
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "16"))) as ex:
        for i, n in enumerate(ex.map(lambda j: fetch_range(*j), jobs), 1):
            done += n
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ranges, {done / 1e9:.2f} GB, {done / (time.time() - t) / 1e6:.1f} MB/s", flush=True)
    for l in todo:
        dst = os.path.join(BLOBS, l["digest"].split(":", 1)[1])
        got = sha256_of(dst + ".rng")
        if got != l["digest"]:
            os.remove(dst + ".rng")
            raise SystemExit(f"STOP: {l['digest']} assembled to {got}")
        os.replace(dst + ".rng", dst)
    print(f"DONE: {len(todo)} layers, {done / 1e9:.2f} GB in {time.time() - t:.0f} s, each checked against its digest",
          flush=True)


if __name__ == "__main__":
    main()
