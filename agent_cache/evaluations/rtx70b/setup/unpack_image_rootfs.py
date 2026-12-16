#!/usr/bin/env python3
"""Unpack main's SGLang image into a root filesystem the way docker's layer store applies layers.

fetch_image_rootfs.py fetched the layers of evaluations/env/container.txt's image and checked each against its digest,
with OUT/layers.txt in apply order. This applies them to OUT/rootfs with the rules of moby's archive.UnpackLayer
(pkg/archive/diff.go):
  - `.wh.NAME` deletes NAME from the layers below; `.wh..wh..opq` deletes what the layers below put in its directory.
  - An existing path is removed and replaced, except a directory over a directory, which keeps its children and
    takes the new metadata.
  - Owners are numeric; PAX `SCHILY.xattr.*` records are set; directory times are set after the layer.
Paths resolve as they would inside a chroot of the rootfs, as docker's unpack runs: a symlink, absolute or relative,
never leads out of OUT/rootfs.

  sudo /usr/bin/python3 -I unpack_image_rootfs.py OUT
-> prints one line per layer and `DONE: N layers, F files, D dirs, L symlinks, H hardlinks, W whiteouts, X xattrs`.
"""
import errno
import os
import shutil
import stat
import sys
import tarfile
import time

OUT = os.path.abspath(sys.argv[1])
ROOT = os.path.join(OUT, "rootfs")
WH = ".wh."
WH_OPAQUE = ".wh..wh..opq"
counts = dict(files=0, dirs=0, symlinks=0, hardlinks=0, whiteouts=0, xattrs=0, xattr_skipped=0, devices=0)


def resolve(rel, follow_last):
    """rel's physical path under ROOT, following symlinks as inside chroot(ROOT); '..' stops at ROOT."""
    stack = [c for c in rel.split("/") if c not in ("", ".")][::-1]
    cur, hops = [], 0
    while stack:
        c = stack.pop()
        if c == "..":
            if cur:
                cur.pop()
            continue
        p = os.path.join(ROOT, *cur, c)
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            cur.append(c)
            continue
        if stat.S_ISLNK(st.st_mode) and (stack or follow_last):
            hops += 1
            if hops > 40:
                raise RuntimeError(f"too many symlinks resolving {rel}")
            target = os.readlink(p)
            if target.startswith("/"):
                cur = []
            stack.extend([c2 for c2 in target.split("/") if c2 not in ("", ".")][::-1])
            continue
        cur.append(c)
    return os.path.join(ROOT, *cur)


def remove_any(path):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def remove_lower(top, unpacked):
    """moby's opaque whiteout: delete everything under top that this layer has not unpacked yet."""
    for e in os.listdir(top):
        p = os.path.join(top, e)
        if p not in unpacked:
            remove_any(p)
        elif os.path.isdir(p) and not os.path.islink(p):
            remove_lower(p, unpacked)


def apply_metadata(path, m):
    os.lchown(path, m.uid, m.gid)
    for k, v in m.pax_headers.items():
        if k.startswith("SCHILY.xattr."):
            try:
                os.setxattr(path, k[len("SCHILY.xattr."):], v.encode("utf-8", "surrogateescape"), follow_symlinks=False)
                counts["xattrs"] += 1
            except (PermissionError, OSError) as e:  # moby skips EPERM and ENOTSUP with a warning
                if e.errno not in (errno.EPERM, errno.ENOTSUP):
                    raise
                print(f"warning: xattr {k} on {m.name}: {e}", flush=True)
                counts["xattr_skipped"] += 1
    if os.path.islink(path):  # a symlink, or a hard link to one: no mode, and its own times
        os.utime(path, (m.mtime, m.mtime), follow_symlinks=False)
        return
    os.chmod(path, m.mode)  # after lchown, which clears set-id bits
    if not m.isdir():
        os.utime(path, (m.mtime, m.mtime), follow_symlinks=False)


def apply_layer(blob):
    unpacked, dir_times = set(), []
    with tarfile.open(blob, "r:*") as tar:
        for m in tar:
            name = m.name.lstrip("/")
            while name.startswith("./"):
                name = name[2:]
            name = name.rstrip("/")
            if name in ("", "."):
                continue
            if name.startswith(".wh..wh.") and not name.endswith(WH_OPAQUE):
                raise RuntimeError(f"AUFS metadata entry {m.name}: not handled here")
            parent_rel, base = os.path.split(name)
            parent = resolve(parent_rel, follow_last=True)
            if base.startswith(WH):
                counts["whiteouts"] += 1
                if base == WH_OPAQUE:
                    remove_lower(parent, unpacked)
                else:
                    remove_any(os.path.join(parent, base[len(WH):]))
                continue
            os.makedirs(parent, 0o755, exist_ok=True)
            path = os.path.join(parent, base)
            try:
                st = os.lstat(path)
                if not (stat.S_ISDIR(st.st_mode) and m.isdir()):
                    remove_any(path)
            except FileNotFoundError:
                pass
            if m.isdir():
                if not os.path.isdir(path) or os.path.islink(path):
                    os.mkdir(path, 0o700)
                counts["dirs"] += 1
                dir_times.append((path, m.mtime))
            elif m.isreg():
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as f, tar.extractfile(m) as src:
                    shutil.copyfileobj(src, f, 1 << 22)
                counts["files"] += 1
            elif m.issym():
                os.symlink(m.linkname, path)
                counts["symlinks"] += 1
            elif m.islnk():
                os.link(resolve(m.linkname.lstrip("/"), follow_last=False), path, follow_symlinks=False)
                counts["hardlinks"] += 1
            elif m.ischr() or m.isblk() or m.isfifo():
                kind = stat.S_IFCHR if m.ischr() else stat.S_IFBLK if m.isblk() else stat.S_IFIFO
                os.mknod(path, kind | 0o600, os.makedev(m.devmajor, m.devminor))
                counts["devices"] += 1
            else:
                raise RuntimeError(f"unsupported member type {m.type!r}: {m.name}")
            apply_metadata(path, m)
            unpacked.add(path)
    for path, mtime in reversed(dir_times):
        os.utime(path, (mtime, mtime), follow_symlinks=False)


def main():
    if os.geteuid() != 0:
        sys.exit("STOP: run as root (sudo), so owners, modes and file capabilities are the image's")
    if os.path.exists(ROOT):
        sys.exit(f"STOP: {ROOT} exists; unpack only into a new folder")
    os.mkdir(ROOT, 0o755)
    layers = [line.split()[0] for line in open(os.path.join(OUT, "layers.txt")) if line.strip()]
    t0 = time.time()
    for i, digest in enumerate(layers, 1):
        t = time.time()
        apply_layer(os.path.join(OUT, "blobs", "sha256", digest.split(":", 1)[1]))
        print(f"layer {i}/{len(layers)} {digest[:19]} applied in {time.time() - t:.0f} s", flush=True)
    print(f"DONE: {len(layers)} layers in {time.time() - t0:.0f} s, " + ", ".join(f"{v} {k}" for k, v in counts.items()))


main()
