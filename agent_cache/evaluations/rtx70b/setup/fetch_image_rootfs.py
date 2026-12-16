#!/usr/bin/env python3
"""Fetch main's SGLang image by digest from Docker Hub and check every blob, for a host that cannot run docker.

The Vast.ai box of 2026-12-16 is itself an unprivileged container: dockerd starts, but registering a layer fails with
"unshare: operation not permitted". So the image of evaluations/env/container.txt is fetched by its repo digest and
unpacked (unpack_image_rootfs.py); evaluations/rtx70b/setup/docker_native/docker runs commands in it. This script
only downloads: the platform manifest, the config (its sha256 is the image id, which must equal container.txt's) and
the layers, each checked against its digest, into OUT/blobs/sha256/<hex>, with OUT/layers.txt in apply order.

  python3 -I fetch_image_rootfs.py OUT
"""
import hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "lmsysorg/sglang"
INDEX_DIGEST = "sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007"   # container.txt repo_digest
IMAGE_ID = "sha256:be0a84d5e00e5235bd65414817c4ec1b78e9b1938ff929ac010df8d7bd4d0e88"      # container.txt image_id
OUT = sys.argv[1]
BLOBS = os.path.join(OUT, "blobs", "sha256")
ACCEPT = ", ".join(["application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json",
                    "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"])


def token():
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)["token"]


def get(path, accept=None):
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/{path}",
                                 headers={"Authorization": f"Bearer {token()}", **({"Accept": accept} if accept else {})})
    return urllib.request.urlopen(req, timeout=120)


def check(path, digest):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest() == digest


def blob(digest, size):
    dst = os.path.join(BLOBS, digest.split(":", 1)[1])
    if os.path.exists(dst) and os.path.getsize(dst) == size and check(dst, digest):
        return f"{digest[:19]} present"
    part, t = dst + ".part", time.time()
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            req = urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/blobs/{digest}",
                                         headers={"Authorization": f"Bearer {token()}", "Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                for chunk in iter(lambda: r.read(1 << 22), b""):
                    f.write(chunk)
            break
        except Exception as e:  # resume from what landed
            print(f"{digest[:19]} attempt {attempt}: {e}", flush=True)
            time.sleep(10 * attempt)
    if not (os.path.getsize(part) == size and check(part, digest)):
        os.remove(part)
        raise SystemExit(f"STOP: blob {digest} failed its size or digest check")
    os.replace(part, dst)
    return f"{digest[:19]} {size / 1e9:.2f} GB in {time.time() - t:.0f} s"


os.makedirs(BLOBS, exist_ok=True)
index = json.load(get(f"manifests/{INDEX_DIGEST}", ACCEPT))
want = [m for m in index["manifests"] if m.get("platform", {}).get("architecture") == "amd64"
        and m.get("platform", {}).get("os") == "linux"]
assert len(want) == 1, f"STOP: {len(want)} linux/amd64 manifests in the index"
raw = get(f"manifests/{want[0]['digest']}", ACCEPT).read()
assert "sha256:" + hashlib.sha256(raw).hexdigest() == want[0]["digest"], "STOP: manifest digest mismatch"
manifest = json.loads(raw)
open(os.path.join(OUT, "index.json"), "w").write(json.dumps(index, indent=1))
open(os.path.join(OUT, "manifest.json"), "wb").write(raw)
cfg = manifest["config"]
print("config", blob(cfg["digest"], cfg["size"]), flush=True)
assert cfg["digest"] == IMAGE_ID, f"STOP: image id {cfg['digest']} is not container.txt's {IMAGE_ID}"
layers = manifest["layers"]
print(f"layers: {len(layers)}, {sum(l['size'] for l in layers) / 1e9:.2f} GB compressed", flush=True)
with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
    for line in ex.map(lambda l: blob(l["digest"], l["size"]), layers):
        print("layer", line, flush=True)
with open(os.path.join(OUT, "layers.txt"), "w") as f:
    for l in layers:
        f.write(f"{l['digest']} {l['mediaType']} {l['size']}\n")
print(f"DONE: image {IMAGE_ID} (index {INDEX_DIGEST}), {len(layers)} layers checked, in {OUT}", flush=True)
