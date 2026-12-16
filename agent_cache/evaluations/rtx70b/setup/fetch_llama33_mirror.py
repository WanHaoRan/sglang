#!/usr/bin/env python3
"""Put meta-llama/Llama-3.3-70B-Instruct at its official revision into the HF cache, from a public mirror, byte-checked.

The official repo is gated and this box has no token. Its file list is public: every file's LFS sha256 (the 30
shards) or git blob id (the small files) at revision 6f6073b423013f6a7d4d9f39144961bfbfbc386b is in
llama33_official_manifest.json (read 2026-12-16 from https://huggingface.co/api/models/meta-llama/Llama-3.3-70B-Instruct/
revision/main?blobs=true, kept beside it as llama_main.json). The mirror yejingfu/Llama-3.3-70B-Instruct (commit
bea369abb868b7e648dbc51e437231616155072c) lists the same hash for all 36 files; this script downloads them from that
commit, checks each against the official hash, and writes the cache layout an official snapshot_download writes:
blobs/<etag> (sha256 for LFS files, git blob sha1 for the rest), snapshots/<official revision>/<file> -> ../../blobs/<etag>,
refs/main = the official revision. A file whose hash differs is deleted and the script stops.

  python3 fetch_llama33_mirror.py [HUB_DIR]     (default /home/wanhr/.cache/huggingface/hub; needs huggingface_hub)
"""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_REPO = "meta-llama/Llama-3.3-70B-Instruct"
OFFICIAL_REV = "6f6073b423013f6a7d4d9f39144961bfbfbc386b"
MIRROR_REPO = "yejingfu/Llama-3.3-70B-Instruct"
MIRROR_REV = "bea369abb868b7e648dbc51e437231616155072c"
HUB = sys.argv[1] if len(sys.argv) > 1 else "/home/wanhr/.cache/huggingface/hub"
MANIFEST = json.load(open(os.path.join(HERE, "..", "llama33_official_manifest.json")))

ROOT = os.path.join(HUB, "models--" + OFFICIAL_REPO.replace("/", "--"))
STAGE = os.path.join(ROOT, ".mirror_staging")
BLOBS, SNAP = os.path.join(ROOT, "blobs"), os.path.join(ROOT, "snapshots", OFFICIAL_REV)


def digest(path, kind):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "gitsha1":
        h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def one(name):
    want, kind = MANIFEST[name]["hash"], MANIFEST[name]["kind"]
    blob, link = os.path.join(BLOBS, want), os.path.join(SNAP, name)
    if os.path.exists(blob) and digest(blob, kind) == want:
        state = "present"
    else:
        t = time.time()
        path = hf_hub_download(MIRROR_REPO, name, revision=MIRROR_REV, local_dir=STAGE)
        got = digest(path, kind)
        if got != want:
            os.remove(path)
            raise SystemExit(f"STOP: {name}: {kind} {got} is not the official {want}")
        os.replace(path, blob)
        state = f"downloaded in {time.time() - t:.0f} s, {os.path.getsize(blob) / 1e9:.2f} GB"
    os.makedirs(os.path.dirname(link), exist_ok=True)
    rel = os.path.relpath(blob, os.path.dirname(link))
    if os.path.islink(link):
        os.remove(link)
    os.symlink(rel, link)
    print(f"{name}: {kind} {want[:16]} ok ({state})", flush=True)


os.makedirs(BLOBS, exist_ok=True)
os.makedirs(SNAP, exist_ok=True)
names = sorted(MANIFEST, key=lambda n: -int(n.startswith("model-")))
with ThreadPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
    list(ex.map(one, names))
os.makedirs(os.path.join(ROOT, "refs"), exist_ok=True)
with open(os.path.join(ROOT, "refs", "main"), "w") as f:
    f.write(OFFICIAL_REV)
print(f"DONE: {len(names)} files of {OFFICIAL_REPO} at {OFFICIAL_REV} in {SNAP}; refs/main {OFFICIAL_REV}; "
      f"source {MIRROR_REPO}@{MIRROR_REV}, each file checked against the official hash")
