#!/usr/bin/env python3
"""Interference watch for the 70B evaluation on the shared box vast4xb_20261217.

The author (evaluations/rtx70b/LOG.md, 2026-12-17, about 14:30Z): watch whether other programs affect our evaluation and
if so protect it; "We should have the control over whatever is visible to us, so maybe it's ok to kill programs that
are visible to us. But the server is splitted for GPUs, if they are using the other set of GPUs, it's ok, as long as
it doesn't affect our evaluations." All four GPUs this container sees are ours, so a visible program with a CUDA
context is on our GPUs. Programs on the server's other GPUs are not visible; their effect on us (the shared drive,
the NUMA nodes' memory) is reported only.

Every FAST s it reads /proc and sorts each visible process into
  self    the watch, its sudo and its own children;
  eval    the evaluation: a uid-1002 driver (bash running overnight_70b.sh, top_after_70b.sh, sweep_70B.sh,
          run_baselines.sh, run_tests.sh, check_model.sh, run_campaigns.sh or a chain*.sh), our root SGLang server (a
          root process on our image's python running -m sglang.launch_server with our tree in its command line), the
          sessions they hold (a driver's only when a uid-1002 process leads it, never session 1; kept while any member
          lives, and ended when its leader execs into a program that is not one of these), and every descendant;
  author  uid 1002 in all four ids (the author's and this agent's) or a sudo the author runs (sudo keeps the invoker's
          real uid), every process below one (kept after the link exits), and the members of a session one leads;
  other   the rest: the box's services and other people's programs.
A (pid, start time) once seen as self, eval or author stays so until it ends or execs into another program, and its
descendants with it, across restarts too: the table is kept in IWATCH_STATE (default /run/iwatch_70b.json, root only)
with PID 1's start time and reloaded at START when that still matches. So a process of ours stays ours when its parent
exits, and while it exits (its command line and exe go blank before its fds close); a process exiting (PF_EXITING, or a
SIGKILL pending) is never signalled. An other process alive at START and not in the table gets START_GRACE s before a
CUDA kill, and none while its parent or its session's leader is exiting (EXIT_HOLD s at most).
Each FAST s it also reads every other process's fds for our GPUs; for one whose fds root cannot read (no
CAP_SYS_PTRACE here, so a non-dumpable process is opaque) it reads its threads' names instead, which need no ptrace:
libcuda's threads are named cuda-EvtHandlr and cuda<11 digits>; an opaque one nvidia-smi listed counts as a CUDA
program while it stays opaque. Every SCAN s: the others' CPU and I/O (a process that vanished since the last scan has
its totals taken off its closest living ancestor's children's totals), the drive's other tenants (outside this
container) and this container's own drive I/O, the container's memory headroom, the NUMA nodes' free memory and
/mnt/ssd's free space. It prints to stdout, one line each:
  START; STAT once a minute; NOTE: a passing sighting (e.g. an nvidia-smi opening the GPUs; one line per program and
  10 min, with a count); ALERT / CLEAR: a threshold crossed and its end (CLEAR after 60 s back under; the same ALERT
  at most every 10 min, an onset muted in between announced then); INFO: what nvidia-smi saw; KILL: a signal sent;
  ERROR: a pass that failed (at most one line a minute).
comm and exe are printed escaped; a command line never (the Jupyter server's carries its token). A failed write (a full
disk) does not stop it.
nvidia-smi runs only on a sighting: another program's CUDA context, or an opaque process (when first seen in two
passes, and when its thread count changes): at most once a minute (every 2 s for an opaque process like one killed
for CUDA in the last 30 min: same uid and comm), and once every 5 min while such a process lives; an opaque process's
address space growing by 8 GiB asks at once and again 10, 40 and 100 s later; a failed call is retried. A pid it lists
as a compute app counts as a CUDA context when that process is opaque now or shows one; else it is alerted only
(nvidia-smi might report another pid namespace).
With IWATCH_KILL=1, and only while our evaluation is active (a uid-1002 driver runs), it SIGKILLs another program
with a CUDA context on our GPUs (/dev/nvidia-uvm open, libcuda's threads, or listed by nvidia-smi) at first sight; when
a CUDA program appears after such a kill under one of the killed one's 3 nearest ancestors (not PID 1), that ancestor
too, unless it is ours, exiting, one of the box's services or the Jupyter server (then an ALERT). A program is reported
in full when neither its parent nor its exe has been in the last 10 min; the rest are killed with a count.
With IWATCH_KILL_OTHERS=1 as well it also kills, by SIGTERM and then SIGKILL 10 s later if the same process remains,
  - one using 32 cores or more of its own CPU, averaged over 2 min;
  - one reading and writing 1 GB/s or more (its live threads), averaged over 2 min;
  - the largest other process, 8 GiB or more, while the container's memory headroom is under 32 GiB (if that one is
    spared, nothing; 30 s at least between two);
  - one writing 10 MB/s or more, averaged over 1 min, while /mnt/ssd has under 50 GiB free;
by default these four print 'would SIGTERM' (once per process; the CUDA rule may still kill it). It never signals
self, eval or author processes, PID 1, or a process
that is exiting. For the CUDA rule nothing else is spared: no box service holds a CUDA context, and last night's miner
ran from root IPython kernels and a supervisor program under a kworker name. The other four rules also spare the box's
services (supervisord and the boot sshd (exe /usr/sbin/sshd, parent PID 1) with their ancestors, whatever runs under
/opt/supervisor-scripts/*.sh, cron, caddy, cloudflared, the portal, the tunnel manager, log-tee), the Jupyter server
(not its kernels), and a process whose command line names our tools or that runs our interpreter. A GPU program
without CUDA (a device held open for 5 s) is alerted, not killed. A CUDA program of the author's class is alerted, not
killed: once, if first seen after START; if alive at START, only when its command line names none of our tools.
So a root program of the author's is safe from the CUDA rule only when started from the author's account: sudo from a
uid-1002 shell, not detached by setsid or a double fork before the watch sees it. One started as root from the Jupyter
server or the portal's terminal looks like anyone else's. Restart the watch while no SGLang server of ours is stopping.
  host: bash -c 'cd /home/wanhr/sglang/agent_cache && setsid nohup sudo -n env IWATCH_KILL=1 taskset -c 64-127,192-255 \
          nice -n 19 ionice -c3 /usr/bin/python3 -I -B evaluations/rtx70b/setup/sweep_vast4xb_20261217/iwatch_70b.py \
          >> evaluations/rate/interference_70B_vast4xb_20261217.log 2>&1 < /dev/null &'
  (root, to read root processes' fds and I/O; uid-1002 and other users' ones it reads as their owner, by seteuid, and a
  root process of another group with that group. The shell's redirect keeps the log the author's.)
  stop (the pid of the last START line, once its command line names the watch):
    W=evaluations/rate/interference_70B_vast4xb_20261217.log; P=$(grep '^START ' $W | tail -n 1 | sed -n 's/^START [^ ]* pid \\([0-9]*\\);.*/\\1/p')
    tr '\\0' ' ' < /proc/$P/cmdline | grep -q 'iwatch_70b\\.py' && sudo -n kill -TERM $P
Testing: IWATCH_PROC, IWATCH_SYS, IWATCH_SSD, IWATCH_ETC and IWATCH_AC move the roots it reads; IWATCH_SMI=0 skips
nvidia-smi and IWATCH_SMI_BIN replaces it; IWATCH_STATE moves the table (none by default under a moved proc root);
IWATCH_FAST and IWATCH_SCAN set the periods; IWATCH_ONCE=N stops after N passes; IWATCH_DUMP=1 prints the first pass's
table (no command lines) as DUMP lines. Under a moved proc root it signals with os.kill only (no pidfd), and kill mode
from the environment is refused unless IWATCH_FAKE_KILL=1.
"""
import collections
import glob
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time

PROC = os.environ.get("IWATCH_PROC", "/proc")
SYS = os.environ.get("IWATCH_SYS", "/sys")
SSD = os.environ.get("IWATCH_SSD", "/mnt/ssd")
ETC = os.environ.get("IWATCH_ETC", "/etc")
AC = os.environ.get("IWATCH_AC", "/home/wanhr/sglang/agent_cache")
KILL = os.environ.get("IWATCH_KILL") == "1"
REFUSED = KILL and PROC != "/proc" and os.environ.get("IWATCH_FAKE_KILL") != "1"
KILL = KILL and not REFUSED
KILL_OTHERS = KILL and os.environ.get("IWATCH_KILL_OTHERS") == "1"
SMI = os.environ.get("IWATCH_SMI", "1") == "1"
SMI_BIN = os.environ.get("IWATCH_SMI_BIN") or "/usr/bin/nvidia-smi"
FAST = float(os.environ.get("IWATCH_FAST", "1"))
SCAN = float(os.environ.get("IWATCH_SCAN", "5"))
ONCE = int(os.environ.get("IWATCH_ONCE", "0"))
DUMP = os.environ.get("IWATCH_DUMP") == "1"
STATE = os.environ.get("IWATCH_STATE", "/run/iwatch_70b.json" if PROC == "/proc" else "")
PIDFD = PROC == "/proc"
DEV = "nvme0n1"
OUR_UID = "1002"
TICK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")
NCPU = os.cpu_count() or 1
GIB, MB = 2**30, 1e6
PF_EXITING = 0x4  # include/linux/sched.h; set before exit_mm blanks cmdline and exe
SIGKILL_BIT = 1 << (signal.SIGKILL - 1)  # in /proc/<pid>/status SigPnd and ShdPnd

EVAL_RE = re.compile(r"(^|/)bash .*(overnight_70b|top_after_70b|sweep_70B|run_baselines|run_tests|check_model|run_campaigns|chain[a-z_]*)\.sh")
OUR_WORDS = re.compile(r"agent_cache|sglang|vllm|lmcache|replay_|continuum|tokencake|iomon|iwatch", re.I)
OUR_TREE = ("/home/wanhr/sglang/agent_cache", "/sgl-workspace/sglang/agent_cache")
OUR_EXE = ("/opt/sglang_image/", "/home/wanhr/")
LAUNCH_RE = re.compile(r"(^|\s)-m sglang\.launch_server(\s|$)")  # how start_server.sh starts our SGLang server
SERVICE_COMM = {"sudo", "sshd", "supervisord", "cron", "caddy", "cloudflared", "ssh", "tee", "boot_default.sh", "syncthing"}
SERVICE_EXE = ("/opt/portal-aio/", "/opt/instance-tools/", "/opt/supervisor-scripts/", "/usr/sbin/sshd", "/usr/sbin/cron")
SERVICE_PATHS = ("/opt/portal-aio/", "/opt/supervisor-scripts/", "/opt/instance-tools/", "/.launch", "/usr/local/bin/log-tee")
SSHD_COMM = ("sshd", "sshd-session")
SSHD_EXE = "/usr/sbin/sshd"
GPU_RE = re.compile(r"^/dev/nvidia(\d+|-uvm|ctl)$")
CUDA_THREAD = re.compile(r"^cuda(-EvtHandlr|\d{11})$")  # libcuda's own threads, as seen here on our servers
STOPPAT = re.compile(r"(^|[ :])STOP[ :]|STAGE FAILED")
RUNNER = f"{AC}/evaluations/rate/runner_70B.log"

# thresholds: (alert, kill)
CPU_ALERT, CPU_KILL = 4.0, 32.0          # cores; alert over 1 min (children's CPU included), kill over 2 min (own CPU)
IO_ALERT, IO_KILL = 300 * MB, 1000 * MB  # bytes/s of the others in the container; alert over 1 min, kill over 2 min
HOST_IO_ALERT = 500 * MB                 # the drive's other tenants, over 1 min (not ours to act on)
HEAD_ALERT, HEAD_KILL = 64 * GIB, 32 * GIB
RSS_ALERT, RSS_KILL_MIN = 32 * GIB, 8 * GIB
NODE_ALERT = 32 * GIB
SSD_ALERT, SSD_KILL = 100 * GIB, 50 * GIB
SSD_WRITER_MIN = 10 * MB
DEVICE_ALERT = 5                          # s a GPU device stays open without CUDA before an ALERT
SMI_GAP, SMI_OPAQUE = 60, 300             # s between nvidia-smi calls; between calls while an opaque process lives
OPAQUE_VSIZE = 8 * GIB                    # an opaque process's address space growing this much asks nvidia-smi again
START_GRACE = 10                          # s; arbitrary, longer than a dying server's children take to get SIGKILL
EXIT_HOLD = 45                            # s at most of the START hold while a parent or session leader is exiting
SMI_FAST, SMI_LIKE_TTL = 2, 1800          # s between nvidia-smi calls for an unreadable process like a killed one; for how long
RECHECK = (0, 10, 40, 100)                # s after an unreadable process's address space grew by OPAQUE_VSIZE
RESPAWN_DEPTH = 3                         # ancestors searched for the respawner (a watchdog behind a short-lived wrapper)
MEM_HOLD = 30                             # s after a memory kill before the next, for the headroom to show it
STALL = 300
CLEAR_HOLD, REALERT = 60, 600
ERR_EVERY = 300                           # s between ALERTs for a run's rising error count
TERM_GRACE = 10
CMD_REFRESH = 60                          # s; reading a command line takes the target's mmap_lock


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def esc(s):
    return str(s).encode("unicode_escape").decode("ascii")


def tok(s):
    """esc() made a single STAT token."""
    return esc(s).replace(" ", "_").replace("|", "/")


def err(e):
    return esc(f"{type(e).__name__}: {e}")[:300]


def out(kind, msg):
    try:
        print(f"{kind} {now()} {msg}", flush=True)
    except OSError:
        pass  # a full disk: the watch goes on acting, unlogged


def rd(path, binary=False):
    try:
        with open(path, "rb") as f:
            b = f.read()
        return b if binary else b.decode("utf-8", "replace")
    except Exception:
        return None


def tail(path, n):
    """The last n bytes of a regular file, opened without blocking (a FIFO is refused); '' on failure."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except Exception:
        return ""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return ""
        os.lseek(fd, max(0, st.st_size - n), os.SEEK_SET)
        return os.read(fd, n).decode("utf-8", "replace")
    except Exception:
        return ""
    finally:
        os.close(fd)


def parse_stat(s):
    head, tail_ = s.rsplit(")", 1)
    f = tail_.split()
    # f[n - 3] is field n of proc(5): 3 state, 4 ppid, 6 session, 9 flags, 14-17 utime stime cutime cstime,
    # 20 num_threads, 22 starttime, 23 vsize, 24 rss
    return dict(comm=head.split("(", 1)[1], state=f[0], ppid=int(f[1]), sid=int(f[3]), flags=int(f[6]),
                cpu=int(f[11]) + int(f[12]), ccpu=int(f[13]) + int(f[14]), nth=int(f[17]), start=int(f[19]),
                vsize=int(f[20]), rss=int(f[21]) * PAGE)


def as_owner(pid, fn):
    """(True, fn()) run with the target's ids as our fs ids, else (False, None).

    Root here lacks CAP_SYS_PTRACE, so a process's /proc/<pid>/fd, io and exe need our fs ids to equal its ids
    (ptrace_may_access): another user's as that user, a root process of another group with that group alone. A
    non-dumpable target, or one whose ids differ among themselves, stays unreadable.
    """
    if os.geteuid() != 0:
        return False, None
    st = rd(f"{PROC}/{pid}/status") or ""
    mu = re.search(r"^Uid:\s+(\d+)\s+(\d+)\s+(\d+)", st, re.M)
    mg = re.search(r"^Gid:\s+(\d+)\s+(\d+)\s+(\d+)", st, re.M)
    if not mu or not mg or len(set(mu.groups())) != 1 or len(set(mg.groups())) != 1:
        return False, None
    u, g = int(mu.group(1)), int(mg.group(1))
    if u == 0 and g == 0:
        return False, None  # read as root already failed: non-dumpable
    try:
        os.setegid(g)
        if u:
            os.seteuid(u)
        return True, fn()
    except Exception:
        return False, None
    finally:
        os.seteuid(0)
        os.setegid(0)


def live_thread(pid):
    """A zombie leader's first live thread as (tid, stat), or None: its process lives while a thread does."""
    try:
        tids = os.listdir(f"{PROC}/{pid}/task")
    except Exception:
        return None
    for t in tids:
        if t == str(pid):
            continue
        try:
            q = parse_stat(rd(f"{PROC}/{pid}/task/{t}/stat") or "")
        except Exception:
            continue
        if q["state"] != "Z":
            return t, q
    return None


def read_exe(root, pid, uids):
    if uids[0] == OUR_UID:
        return ""  # not needed, and reading it would take a seteuid every pass
    try:
        return os.readlink(f"{root}/exe")
    except PermissionError:
        ok, v = as_owner(pid, lambda: os.readlink(f"{root}/exe"))
        return v if ok and v else ""
    except Exception:
        return ""


def uptime_ticks():
    try:
        return float((rd(f"{PROC}/uptime") or "").split()[0]) * TICK
    except Exception:
        return None


def snapshot(cache, t):
    """(processes, zombies with no live thread, uptime in ticks read before the listing)."""
    up = uptime_ticks()
    P, Z = {}, {}
    for d in os.listdir(PROC):
        if not d.isdigit():
            continue
        try:
            p = parse_stat(rd(f"{PROC}/{d}/stat") or "")
        except Exception:
            continue
        pid = int(d)
        root = f"{PROC}/{d}"
        exiting = bool(p["flags"] & PF_EXITING)
        if p["state"] == "Z":
            lt = live_thread(pid)
            if lt is None:
                Z[pid] = p  # counted as present until reaped: its totals reach its parent only then
                continue
            root = f"{PROC}/{d}/task/{lt[0]}"
            exiting = bool(lt[1]["flags"] & PF_EXITING)
        st = rd(f"{root}/status") or ""
        m = re.search(r"^Uid:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", st, re.M)
        uids = m.groups() if m else ("?",) * 4
        # a SIGKILL pending (a death signal, a group exit) also counts as exiting: it cannot be blocked
        exiting = exiting or any(int(x, 16) & SIGKILL_BIT for x in re.findall(r"^(?:SigPnd|ShdPnd):\s+([0-9a-f]+)$", st, re.M))
        p.update(pid=pid, root=root, exiting=exiting, uid=uids[0], uids=uids)
        p["exe"] = read_exe(root, pid, uids)
        key = (pid, p["start"])
        c = cache.get(key)
        # an exec to another program (both exes readable and different; a blank one means it is exiting)
        p["exec"] = bool(c is not None and c[1][0] and p["exe"] and c[1][0] != p["exe"])
        if c is None or c[1] != (p["exe"], p["comm"]) or t - c[2] >= CMD_REFRESH:
            cl = rd(f"{root}/cmdline", True)
            cmd = cl.replace(b"\0", b" ").decode("utf-8", "replace").strip() if cl else ""
            c = cache[key] = (cmd, (p["exe"], p["comm"]), t)
        p["cmd"] = c[0]
        P[pid] = p
    for k in [k for k in cache if k[0] not in P or P[k[0]]["start"] != k[1]]:
        del cache[k]
    return P, Z, up


def ancestors(P, pid):
    seen, q = set(), P[pid]["ppid"]
    while q in P and q not in seen and q > 1:
        seen.add(q)
        yield q
        q = P[q]["ppid"]


def genuine(p):
    return p["uids"] == (OUR_UID,) * 4


def link(p):
    """A uid-1002 link: the author's process, or a sudo the author runs (sudo keeps the invoker's real uid)."""
    return genuine(p) or (p["uids"][0] == OUR_UID and p["comm"] == "sudo")


def classify(P, anc, me, sticky, esids):
    def anchor(p):
        if genuine(p):
            return bool(EVAL_RE.search(p["cmd"]))
        return (p["uids"] == ("0",) * 4 and p["exe"].startswith(OUR_EXE) and bool(LAUNCH_RE.search(p["cmd"]))
                and any(x in p["cmd"] for x in OUR_TREE))
    anchors = {pid for pid, p in P.items() if anchor(p)}
    esids.intersection_update({p["sid"] for p in P.values()})
    # a driver's session counts only when a uid-1002 process leads it (or its leader is gone), never session 1
    esids.update(P[a]["sid"] for a in anchors if P[a]["sid"] == a or (
        genuine(P[a]) and P[a]["sid"] > 1 and (P[a]["sid"] not in P or genuine(P[P[a]["sid"]]))))
    # a session leader that exec'd into a program that is not an anchor (a disguise: our server's argv for a moment,
    # then a miner) ends its session's standing and its members' kept classes
    gone = {pid for pid, p in P.items() if p.get("exec") and p["sid"] == pid and pid not in anchors}
    esids.difference_update(gone)
    asids = {pid for pid, p in P.items() if p["sid"] == pid and link(p)}
    kept = {pid: ("other" if p.get("exec") or p["sid"] in gone else sticky.get((pid, p["start"]), "other"))
            for pid, p in P.items()}
    selfp = {me} | {pid for pid, p in P.items() if p["ppid"] == me}
    if me in P and P[me]["ppid"] in P and P[P[me]["ppid"]]["comm"] == "sudo":
        selfp.add(P[me]["ppid"])
    cls = {}
    for pid, p in P.items():
        a = anc[pid]
        if pid in selfp:
            c = "self"
        elif pid in anchors or p["sid"] in esids or any(x in anchors or P[x]["sid"] in esids or kept[x] == "eval" for x in a):
            c = "eval"
        elif link(p) or p["sid"] in asids or any(link(P[x]) or kept[x] in ("author", "self") for x in a):
            c = "author"
        else:
            c = kept[pid]
        cls[pid] = c
    sticky.clear()
    sticky.update({(pid, P[pid]["start"]): c for pid, c in cls.items() if c != "other"})
    active = any(genuine(p) and EVAL_RE.search(p["cmd"]) for p in P.values())
    return cls, active


def cuda_spared(P, pid, cls):
    """Why the CUDA rule spares a process, or None."""
    if cls.get(pid) != "other":
        return "ours"
    if pid == 1:
        return "pid 1"
    if P[pid]["exiting"]:
        return "exiting"
    return None


def boot_sshd(P):
    """The boot sshd: exe /usr/sbin/sshd, parent PID 1."""
    return {pid for pid, p in P.items() if p["ppid"] == 1 and p["exe"] == SSHD_EXE and p["comm"] in SSHD_COMM}


def service_pids(P, anc, boot):
    """The box's services: supervisord and the boot sshd with their ancestors, and all under a supervisor script."""
    roots = boot | {pid for pid, p in P.items() if p["comm"] == "supervisord"}
    svc = set(roots)
    for r in roots:
        svc.update(anc[r])
    scripts = {pid for pid, p in P.items() if "/opt/supervisor-scripts/" in p["cmd"]}
    svc |= {pid for pid in P if pid in scripts or any(a in scripts for a in anc[pid])}
    return svc


def respawn_spared(P, pid, cls, svc, boot):
    """Why the respawner kill spares a process, or None: ours, PID 1, exiting, the box's services, the Jupyter server.
    Not a command line's words or our interpreter: every root python3 here runs our image's interpreter."""
    why = cuda_spared(P, pid, cls)
    if why:
        return why
    p = P[pid]
    if pid in svc or sshd_monitor(P, pid, boot) or p["exe"].startswith(SERVICE_EXE) or any(x in p["cmd"] for x in SERVICE_PATHS):
        return "a service of the box"
    if "jupyter" in p["cmd"] and "ipykernel" not in p["cmd"]:
        return "the Jupyter server"
    return None


def spared(P, pid, cls, svc):
    """Why the CPU, I/O, memory and /mnt/ssd rules (and a respawner's kill) spare a process, or None."""
    why = cuda_spared(P, pid, cls)
    if why:
        return why
    p = P[pid]
    if pid in svc or p["comm"] in SERVICE_COMM or p["exe"].startswith(SERVICE_EXE) or any(x in p["cmd"] for x in SERVICE_PATHS):
        return "a service of the box"
    if "jupyter" in p["cmd"] and "ipykernel" not in p["cmd"]:
        return "the Jupyter server"
    if OUR_WORDS.search(p["cmd"]) or OUR_WORDS.search(p["exe"]) or p["exe"].startswith(OUR_EXE):
        return "names our tools or runs our interpreter"
    return None


def sshd_monitor(P, pid, boot):
    """A child or grandchild of the boot sshd named sshd: its per-connection processes, non-dumpable by design."""
    p = P[pid]
    if p["comm"] not in SSHD_COMM:
        return False
    q = P.get(p["ppid"])
    return p["ppid"] in boot or (q is not None and q["comm"] in SSHD_COMM and q["ppid"] in boot)


def _gpu_devs(root, first):
    devs = set()
    for fd in os.listdir(f"{root}/fd"):
        try:
            m = GPU_RE.match(os.readlink(f"{root}/fd/{fd}"))
        except FileNotFoundError:
            continue
        if m:
            devs.add(m.group(1))
            if first and m.group(1) == "-uvm":
                break
    return devs


def gpu_devs(p, first=False):
    """The GPU devices p holds, or None when its fds cannot be read."""
    try:
        return _gpu_devs(p["root"], first)
    except PermissionError:
        ok, v = as_owner(p["pid"], lambda: _gpu_devs(p["root"], first))
        return v if ok else None
    except Exception:
        return set()


def cuda_threads(pid):
    """Whether one of pid's threads carries a libcuda thread's name; thread names need no ptrace access."""
    try:
        tids = os.listdir(f"{PROC}/{pid}/task")
    except Exception:
        return False
    return any(CUDA_THREAD.match((rd(f"{PROC}/{pid}/task/{t}/comm") or "").strip()) for t in tids)


def _io(path):
    s = rd(path)
    if not s:
        return None
    d = dict(l.split(": ", 1) for l in s.splitlines() if ": " in l)
    try:
        return int(d["read_bytes"]) + int(d["write_bytes"]), int(d["write_bytes"])
    except Exception:
        return None


def _io_threads(pid):
    tot = wr = 0
    found = False
    try:
        tids = os.listdir(f"{PROC}/{pid}/task")
    except Exception:
        tids = []
    for tid in tids:
        v = _io(f"{PROC}/{pid}/task/{tid}/io")
        if v:
            tot, wr, found = tot + v[0], wr + v[1], True
    return (tot, wr) if found else _io(f"{PROC}/{pid}/io")


def io_bytes(pid, whole):
    """(read + write, write) bytes so far: whole, /proc/<pid>/io with its exited threads and reaped children; else its
    live threads' own counters."""
    f = (lambda: _io(f"{PROC}/{pid}/io")) if whole else (lambda: _io_threads(pid))
    v = f()
    if v is None:
        ok, v = as_owner(pid, f)
        v = v if ok else None
    return v


MAJMIN = (rd(f"{SYS}/block/{DEV}/dev") or "").strip()


def drive_io():
    """The drive's bytes read and written, and this container's on it; None if either is missing."""
    f = (rd(f"{SYS}/block/{DEV}/stat") or "").split()
    if len(f) < 7 or not MAJMIN:
        return None
    for line in (rd(f"{SYS}/fs/cgroup/io.stat") or "").splitlines():
        if line.startswith(MAJMIN + " "):
            d = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            return int(f[2]) * 512, int(f[6]) * 512, int(d.get("rbytes", 0)), int(d.get("wbytes", 0))
    return None


def headroom():
    mx = (rd(f"{SYS}/fs/cgroup/memory.max") or "").strip()
    cur = (rd(f"{SYS}/fs/cgroup/memory.current") or "").strip()
    if not (mx.isdigit() and cur.isdigit()):
        return None
    m = re.search(r"^inactive_file (\d+)", rd(f"{SYS}/fs/cgroup/memory.stat") or "", re.M)
    return int(mx) - (int(cur) - (int(m.group(1)) if m else 0))


def node_free():
    v = []
    for n in (0, 1):
        m = re.search(r"MemFree:\s+(\d+) kB", rd(f"{SYS}/devices/system/node/node{n}/meminfo") or "")
        v.append(int(m.group(1)) * 1024 if m else None)
    return v


def ssd_free():
    try:
        s = os.statvfs(SSD)
        return s.f_bavail * s.f_frsize
    except Exception:
        return None


def live_run():
    """The newest driver log of a rate point, its label, last time, errors and age; the runner's last run line."""
    best = None
    for g in glob.glob(f"{AC}/evaluations/rate/r*/70B_FreeInference/points/n40_s0/driver_*.log"):
        try:
            st = os.stat(g)
        except Exception:
            continue
        if stat.S_ISREG(st.st_mode) and (best is None or st.st_mtime > best[0]):
            best = (st.st_mtime, g)
    r = dict(label="-", t=None, errors=None, age=None, file=None, live=False)
    if best:
        m, g = best
        rows = [l for l in tail(g, 8192).splitlines() if re.match(r"^\[\d+ s\]", l)]
        last = rows[-1] if rows else ""
        mt, me = re.match(r"^\[(\d+) s\]", last), re.search(r"errors (\d+)", last)
        point = g.split("/evaluations/rate/", 1)[1].split("/", 1)[0]
        method = re.sub(r"^driver_|_\d{4}_\d{6}\.log$", "", os.path.basename(g))
        r.update(label=tok(f"{method}@{point}"), t=int(mt.group(1)) if mt else None,
                 errors=int(me.group(1)) if me else None, age=time.time() - m, file=g)
    rl = [l for l in tail(RUNNER, 65536).splitlines() if re.match(r"^[a-z_]+ (LAUNCH|DONE|STOP) ", l)]
    r["live"] = bool(rl) and rl[-1].split()[1] == "LAUNCH"
    return r


def run_cmd(args, timeout=10):
    """(stdout or None, error or None); a child that ignores its kill is left behind rather than waited on."""
    try:
        pr = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
    except Exception as e:
        return None, err(e)
    try:
        o, _ = pr.communicate(timeout=timeout)
        return (o, None) if pr.returncode == 0 else (None, f"exit status {pr.returncode}")
    except subprocess.TimeoutExpired:
        pr.kill()
        try:
            pr.communicate(timeout=5)
        except Exception:
            pass
        return None, f"timed out after {timeout} s"
    except Exception as e:
        return None, err(e)


def smi():
    """({pid: MiB} of the compute apps, or None; a one-line summary)."""
    a, ea = run_cmd([SMI_BIN, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    if a is None:
        return None, f"nvidia-smi failed: {ea}"
    b, _ = run_cmd([SMI_BIN, "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"])
    apps = {}
    for line in a.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 2 and f[0].isdigit():
            apps[int(f[0])] = f[1]
    gpus = esc((b or "?").strip().replace("\n", "; "))
    return apps, f"apps [{' '.join(f'{k}:{esc(v)}MiB' for k, v in sorted(apps.items())) or '-'}] gpus [{gpus}]"


def describe(p):
    return f"pid {p['pid']} uid {p['uid']} comm {esc(p['comm'])} exe {esc(p['exe']) or '?'}"


def same(p):
    """Whether p's pid still names the same live process, not one that is exiting."""
    try:
        q = parse_stat(rd(f"{PROC}/{p['pid']}/stat") or "")
    except Exception:
        return False
    if q["start"] != p["start"]:
        return False
    if q["state"] == "Z":
        lt = live_thread(p["pid"])
        return lt is not None and not lt[1]["flags"] & PF_EXITING
    return not q["flags"] & PF_EXITING


def send(p, sig):
    """Signal p if its pid still names it; a pidfd taken first makes a reused pid unreachable. True if sent."""
    fd = None
    if PIDFD:
        try:
            fd = os.pidfd_open(p["pid"])
        except ProcessLookupError:
            return False
    try:
        if not same(p):
            return False
        if fd is not None:
            signal.pidfd_send_signal(fd, sig)
        else:
            os.kill(p["pid"], sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


class Edge:
    """An alert that fires when its condition starts and clears once it has been off for `hold` s; the same key
    prints again only REALERT s after its last ALERT, an onset muted in between announced once REALERT has passed."""

    def __init__(self):
        self.on, self.off, self.said, self.muted = {}, {}, {}, collections.Counter()

    def __call__(self, key, cond, msg, clear_msg="", hold=CLEAR_HOLD):
        t = time.monotonic()
        if cond:
            self.off.pop(key, None)
            if key in self.on:
                last = self.said.get(key)
                if last is not None and last < self.on[key] and t - last >= REALERT:
                    out("ALERT", msg + f" (began {t - self.on[key]:.0f} s ago; {self.muted.pop(key, 0)} onset(s) muted)")
                    self.said[key] = t
                return
            self.on[key] = t
            if key not in self.said or t - self.said[key] >= REALERT:
                n = self.muted.pop(key, 0)
                out("ALERT", msg + (f" (and {n} more time(s) since the last such ALERT)" if n else ""))
                self.said[key] = t
            else:
                self.muted[key] += 1
        elif key in self.on:
            if t - self.off.setdefault(key, t) >= hold:
                start = self.on.pop(key)
                self.off.pop(key)
                if self.said.get(key, -1.0) >= start:
                    out("CLEAR", f"{clear_msg or key} (after {t - start:.0f} s)")


class State:
    def __init__(self, me):
        n_hist = max(1, int(round(120 / SCAN)))
        self.me = me
        self.n_hist, self.n_min = n_hist, max(1, int(round(60 / SCAN)))
        self.cache, self.sticky, self.esids = {}, {}, set()
        self.cls, self.start_keys, self.state_sig, self.started, self.n_cuda_kills = {}, set(), None, False, 0
        self.cuda_seen, self.alerted, self.groups = {}, {}, {}  # CUDA holders: first sight; ALERTed; by parent and by exe
        self.dev_seen, self.dev_alerted, self.notes = {}, {}, {}  # device-open holders; ALERTed; NOTE groups by exe
        self.opaque, self.opaque_new, self.smi_said, self.smi_pending = {}, {}, set(), None
        self.smi_cuda, self.smi_like, self.smi_fast = set(), {}, False  # listed while unreadable; (uid, comm) -> until
        self.would, self.refused, self.anc_kill = set(), set(), {}     # 'would' said; refusals said; ancestor -> last kill
        self.state_err, self.state_said = 0, -1e12
        self.uid_cuda_said, self.start_all = set(), set()
        self.hist = collections.deque(maxlen=n_hist)  # per scan: others' cores, others' io, host others' r/w, container r/w
        self.per_cpu = collections.defaultdict(lambda: collections.deque(maxlen=n_hist))  # (pid, start) -> own cores
        self.per_io = collections.defaultdict(lambda: collections.deque(maxlen=n_hist))   # (pid, start) -> (io, w) B/s
        self.prev, self.prev_all, self.prev_t, self.prev_d, self.prev_up = None, None, None, None, None
        self.edge, self.killed, self.pending, self.attempts = Edge(), set(), {}, {}
        self.respawn_said, self.mem_said, self.mem_kill_t = set(), set(), -1e12
        self.last_smi = self.last_stat = -1e12
        self.run_err = {}
        try:
            self.runner_size = os.path.getsize(RUNNER)
        except Exception:
            self.runner_size = 0
        self.top, self.orss = [], 0
        self.hr, self.nf, self.sf = None, [None, None], None
        self.run = dict(label="-", t=None, errors=None, live=False)
        self.dumped = False


def load_state(S, P):
    """Reload the kept classes whose (pid, start) still match, and the kept eval sessions that still have members; none
    of it if PID 1 started at another time (the container restarted, and pids were reused)."""
    if not STATE:
        return 0
    try:
        d = json.loads(rd(STATE) or "{}")
        if not d:
            return 0
        if 1 not in P or d.get("pid1_start") != P[1]["start"]:
            out("NOTE", f"the kept table {STATE} is from another start of the container: not reloaded")
            return 0
        keep = {(int(a), int(b)): c for a, b, c in d.get("sticky", []) if int(a) in P and P[int(a)]["start"] == int(b)}
        sids = {p["sid"] for p in P.values()}
        S.sticky.update(keep)
        S.esids.update(int(x) for x in d.get("esids", []) if int(x) in sids and int(x) > 1)
        return len(keep)
    except Exception as e:
        out("NOTE", f"the kept table {STATE} was not reloaded: {err(e)}")
        return 0


def save_state(S, P):
    if not STATE or 1 not in P:
        return
    sig = (frozenset(S.sticky.items()), frozenset(S.esids))
    if sig == S.state_sig:
        return
    try:
        tmp = STATE + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(dict(pid1_start=P[1]["start"], sticky=[[k[0], k[1], c] for k, c in S.sticky.items()],
                           esids=sorted(S.esids)), f)
        os.replace(tmp, STATE)
        S.state_sig = sig
    except Exception as e:
        S.state_err += 1
        t = time.monotonic()
        if t - S.state_said >= REALERT:
            out("NOTE", f"the kept table {STATE} was not written: {err(e)} ({S.state_err} failed write(s) since the last such line)")
            S.state_said, S.state_err = t, 0


def kill(S, p, sig, why, armed=None, quiet=False):
    """Send sig to an other process, once per (pid, start); when not armed (kill mode off, or a rule that only
    alerts), an ALERT says once what it would do, and an armed rule may still act on it later. A protected target is
    refused here too. True if sent (or, the first time, would be)."""
    key = (p["pid"], p["start"])
    if key in S.killed:
        return False
    name = signal.Signals(sig).name
    if p["pid"] <= 1 or p["pid"] == S.me or S.cls.get(p["pid"]) != "other":
        if key not in S.refused:
            S.refused.add(key)
            out("ALERT", f"refused to {name} a process of ours or PID 1 ({why}): {describe(p)}")
        return False
    if not (KILL if armed is None else armed):
        if key in S.would:
            return False
        S.would.add(key)
        if not quiet:
            out("ALERT", f"would {name} ({why}; {'this rule only alerts' if KILL else 'kill mode off'}): {describe(p)}")
        return True
    try:
        sent = send(p, sig)
    except Exception as e:
        S.attempts[key] = S.attempts.get(key, 0) + 1
        if S.attempts[key] >= 3:
            S.killed.add(key)
        out("ALERT", f"{name} failed ({why}; attempt {S.attempts[key]}): {describe(p)}: {err(e)}")
        return False
    S.killed.add(key)
    if not sent:
        if not quiet:
            out("NOTE", f"gone before the {name} ({why}): {describe(p)}")
        return False
    if sig == signal.SIGTERM:
        S.pending[key] = (time.monotonic() + TERM_GRACE, p, why)
    if not quiet:
        out("KILL", f"{name} ({why}): {describe(p)}")
    return True


def reap_pending(S):
    t = time.monotonic()
    for key, (deadline, p, why) in list(S.pending.items()):
        if not same(p):
            del S.pending[key]
            out("KILL", f"gone after SIGTERM: pid {p['pid']}")
        elif t >= deadline:
            del S.pending[key]
            try:
                sent = send(p, signal.SIGKILL)
            except Exception as e:
                out("ALERT", f"SIGKILL failed: pid {p['pid']}: {err(e)}")
                continue
            out("KILL", f"SIGKILL after {TERM_GRACE} s ({why}): pid {p['pid']}" if sent else f"gone before the SIGKILL: pid {p['pid']}")


def signatures(P, p):
    """The groups a CUDA program is reported in: its parent (pid, start), unless PID 1, and its exe (or comm)."""
    q = P.get(p["ppid"])
    g = [("exe", p["exe"] or p["comm"])]
    if q is not None and p["ppid"] > 1:
        g.append(("parent", p["ppid"], q["start"]))
    return g


def cuda_holder(S, P, cls, svc, boot, anc, p, how, active, t):
    """A CUDA program of another's on our GPUs: report it (in full once per 10 min for its parent and for its exe,
    counted otherwise) and kill it; then look for the respawner among its nearest ancestors."""
    key = (p["pid"], p["start"])
    first = key not in S.cuda_seen
    if first:
        S.cuda_seen[key] = t
    why = cuda_spared(P, p["pid"], cls)
    if first:
        gs = [S.groups.setdefault(g, dict(said=None, muted=0)) for g in signatures(P, p)]
        if all(g["said"] is None or t - g["said"] >= REALERT for g in gs):
            n = max(g["muted"] for g in gs)
            more = f" (and {n} more like it since the last such line)" if n else ""
            out("ALERT", f"another program on our GPUs ({how}): {describe(p)}{'; spared: ' + why if why else ''}{more}")
            for g in gs:
                g["said"], g["muted"] = t, 0
            S.alerted[key] = True
        else:
            for g in gs:
                g["muted"] += 1
        if why is None:
            S.smi_pending = S.smi_pending or "a CUDA context"
    if why or not active:
        return
    if key in S.start_keys:
        # alive when the watch started and not in its kept table: a second look first, and none while its parent or its
        # session's leader is exiting (a server of ours killed by -9 tears down its GPU memory before its children
        # get their death signal; a restart in between has no record of them), for EXIT_HOLD s at most
        par, lead = P.get(p["ppid"]), P.get(p["sid"])
        age = t - S.cuda_seen[key]
        if age < START_GRACE or (age < EXIT_HOLD and any(x is not None and x["exiting"] for x in (par, lead))):
            return
    if key in S.killed:
        return
    if not kill(S, p, signal.SIGKILL, f"a CUDA context on our GPUs ({how})", quiet=not S.alerted.get(key)):
        return
    S.n_cuda_kills += KILL
    near = [x for x in anc.get(p["pid"], [])[:RESPAWN_DEPTH] if x in P]
    # a respawn: a CUDA program first seen after an earlier kill under one of its nearest ancestors (its parent, or a
    # watchdog behind a short-lived wrapper); that ancestor is the respawner
    resp = next((x for x in near if S.anc_kill.get((x, P[x]["start"]), t) < S.cuda_seen[key]), None)
    for x in near:
        S.anc_kill[(x, P[x]["start"])] = t
    if resp is None:
        return
    rk = (resp, P[resp]["start"])
    if rk in S.respawn_said:
        return
    S.respawn_said.add(rk)
    pwhy = respawn_spared(P, resp, cls, svc, boot)
    if pwhy:
        out("ALERT", f"CUDA programs on our GPUs respawn under a process that is spared ({pwhy}): {describe(P[resp])}")
    else:
        kill(S, P[resp], signal.SIGKILL, "it respawns CUDA programs on our GPUs")


def device_holder(S, p, devs, t):
    """A GPU device held without CUDA (e.g. nvidia-smi): a NOTE per exe and 10 min; an ALERT if held 5 s."""
    key = (p["pid"], p["start"])
    if key not in S.dev_seen:
        S.dev_seen[key] = t
        k = p["exe"] or p["comm"]
        n = S.notes.setdefault(k, dict(said=None, muted=0))
        if n["said"] is None or t - n["said"] >= REALERT:
            more = f" (and {n['muted']} more since the last such line)" if n["muted"] else ""
            out("NOTE", f"GPU device open ({','.join(sorted(devs))}): {describe(p)}{more}")
            n["said"], n["muted"] = t, 0
        else:
            n["muted"] += 1
    elif t - S.dev_seen[key] >= DEVICE_ALERT and key not in S.dev_alerted:
        S.dev_alerted[key] = True
        out("ALERT", f"another program holds our GPU devices without CUDA ({','.join(sorted(devs))}; "
                     f"{t - S.dev_seen[key]:.0f} s; alert only): {describe(p)}")


def gpu_pass(S, P, cls, active, svc, boot, anc):
    """Every pass: the other processes' GPU fds (thread names where fds cannot be read; an unreadable one nvidia-smi
    listed counts as a CUDA program while it stays unreadable), and nvidia-smi."""
    t = time.monotonic()
    cuda_now, dev_now, opaque_now, fast = {}, {}, set(), False
    for pid, c in cls.items():
        if c != "other":
            continue
        p = P[pid]
        key = (pid, p["start"])
        devs = gpu_devs(p)
        if devs is None:
            if sshd_monitor(P, pid, boot):
                continue
            if cuda_threads(pid):
                cuda_now[key] = "CUDA driver threads; its fds cannot be read"
                continue
            opaque_now.add(key)
            if key in S.smi_cuda:
                cuda_now[key] = "listed by nvidia-smi; its fds cannot be read"
                continue
            like = S.smi_like.get((p["uid"], p["comm"]), -1e12) > t  # like an unreadable CUDA program killed lately
            rec = S.opaque.get(key)
            if rec is None:
                if key not in S.opaque_new:
                    S.opaque_new[key] = t  # a process between fork and exec can be unreadable for an instant
                else:
                    S.opaque[key] = dict(first=t, nth=p["nth"], vsize=p["vsize"], due=[])
                    out("NOTE", f"cannot read the fds of {describe(p)} (non-dumpable; root here lacks CAP_SYS_PTRACE)")
                    S.smi_pending = S.smi_pending or "a process whose fds cannot be read"
                    fast |= like
            elif p["vsize"] - rec["vsize"] >= OPAQUE_VSIZE:
                # a CUDA context reserves tens of GiB of address space: nvidia-smi at once, and again on RECHECK in case
                # it does not list the process yet, or fails
                rec.update(nth=p["nth"], vsize=p["vsize"], due=[t + d for d in RECHECK])
            elif p["nth"] != rec["nth"]:
                rec.update(nth=p["nth"])
                S.smi_pending = S.smi_pending or "an unreadable process changed its threads"
                fast |= like
            continue
        S.opaque_new.pop(key, None)
        S.opaque.pop(key, None)
        S.smi_cuda.discard(key)
        if "-uvm" in devs:
            cuda_now[key] = f"CUDA context {','.join(sorted(devs))}"
        elif devs:
            dev_now[key] = devs
    S.opaque = {k: v for k, v in S.opaque.items() if k in opaque_now}
    S.opaque_new = {k: v for k, v in S.opaque_new.items() if k in opaque_now and k not in S.opaque}
    S.smi_cuda &= opaque_now
    S.edge("opaque", bool(S.opaque), f"{len(S.opaque)} other process(es) whose fds cannot be read: a CUDA context there "
           "shows by its threads' names or in nvidia-smi", "no unreadable other process is left")
    for key, how in cuda_now.items():
        cuda_holder(S, P, cls, svc, boot, anc, P[key[0]], how, active, t)
    for key, devs in dev_now.items():
        device_holder(S, P[key[0]], devs, t)
    for key in [k for k in S.cuda_seen if k not in cuda_now]:
        if S.alerted.get(key) and key not in S.killed:
            out("CLEAR", f"pid {key[0]} no longer holds our GPUs (after {t - S.cuda_seen[key]:.0f} s)")
        S.cuda_seen.pop(key)
        S.alerted.pop(key, None)
    for key in [k for k in S.dev_seen if k not in dev_now]:
        if S.dev_alerted.pop(key, None) and key not in cuda_now:
            out("CLEAR", f"pid {key[0]} no longer holds our GPU devices (after {t - S.dev_seen[key]:.0f} s)")
        S.dev_seen.pop(key)
    if any(r["due"] and r["due"][0] <= t for r in S.opaque.values()):
        S.smi_pending = S.smi_pending or "an unreadable process's address space grew by GiBs"
        fast = True
    S.smi_fast |= fast
    want = S.smi_pending or ("unreadable processes live" if S.opaque else None)
    gap = (SMI_FAST if S.smi_fast else SMI_GAP) if S.smi_pending else SMI_OPAQUE
    if SMI and want and t - S.last_smi >= gap:
        S.last_smi, S.smi_pending, S.smi_fast = t, None, False
        for r in S.opaque.values():
            r["due"] = [d for d in r["due"] if d > t]
        apps, text = smi()
        out("INFO", f"nvidia-smi ({want}): {text}")
        if apps is None:
            S.smi_pending = want  # failed: again after SMI_GAP, not SMI_OPAQUE
        for pid in sorted(apps or {}):
            if pid not in P or sshd_monitor(P, pid, boot):
                continue
            p = P[pid]
            key = (pid, p["start"])
            if cls.get(pid) == "author" and key not in S.uid_cuda_said and not (key in S.start_all and OUR_WORDS.search(p["cmd"])):
                S.uid_cuda_said.add(key)
                out("ALERT", f"nvidia-smi lists a program of the author's class, not one of our runs' "
                             f"({esc(apps[pid])} MiB; alert only): {describe(p)}")
                continue
            if cuda_spared(P, pid, cls) or key in S.killed:
                continue
            # act only where our own reading agrees or cannot look: a pid of another namespace must not hit a bystander
            if key in opaque_now or key in cuda_now:
                if key in opaque_now:
                    S.smi_cuda.add(key)
                    S.smi_like[(p["uid"], p["comm"])] = t + SMI_LIKE_TTL
                cuda_holder(S, P, cls, svc, boot, anc, p, f"a compute app in nvidia-smi, {esc(apps[pid])} MiB", active, t)
            elif key not in S.smi_said:
                S.smi_said.add(key)
                out("ALERT", f"nvidia-smi lists {describe(p)} as a compute app ({esc(apps[pid])} MiB), but its fds show no "
                             "CUDA context, so it is not acted on")


def measure(S, P, Z, others, t, up):
    """Every SCAN s: the others' CPU and I/O since the last scan. The per-process series (for the kill rules) take
    own CPU and live threads' I/O. The sum (for the alerts) adds children's CPU and the whole I/O (/proc/<pid>/io, with
    reaped children), less what a process that vanished since the last scan had already done by then: that lands, at
    its reaping, in its closest ancestor still alive, and was counted before or is not this interval's. Where such a
    process's I/O was not read (ours, unreadable, a zombie), that ancestor's I/O is its live threads' alone. PID 1 counts
    its own CPU and live threads' I/O alone."""
    dt = t - S.prev_t if S.prev_t is not None else None
    allp = {(pid, p["start"]): [p["ppid"], p["cpu"] + p["ccpu"], None] for pid, p in P.items()}
    allp.update({(pid, z["start"]): [z["ppid"], z["cpu"] + z["ccpu"], None] for pid, z in Z.items()})
    cur = {}
    for pid in others:
        p = P[pid]
        it = io_bytes(pid, whole=False)
        iw = it if pid == 1 else io_bytes(pid, whole=True)
        cur[(pid, p["start"])] = (p["cpu"], p["ccpu"], it, iw)
        allp[(pid, p["start"])][2] = iw
    lump_cpu, lump_io, io_unknown = collections.Counter(), collections.Counter(), set()
    prev_all = S.prev_all or {}
    by_pid = {k[0]: k for k in prev_all}
    for k, (ppid, tot, iw) in prev_all.items():
        if k in allp:
            continue
        a, seen, target = ppid, set(), None
        while a > 1 and a not in seen:
            seen.add(a)
            ka = by_pid.get(a)
            if ka is None:
                break
            if ka in allp:
                target = ka
                break
            a = prev_all[ka][0]
        if target is None:
            continue
        lump_cpu[target] += tot
        if iw is None:
            io_unknown.add(target)
        else:
            lump_io[target] += iw[0]
    cores, io, top = 0.0, 0.0, []
    if S.prev is not None and dt and dt > 0:
        for key, (cpu, ccpu, it, iw) in cur.items():
            pv = S.prev.get(key)
            if pv is None:
                # new since the last scan: all its CPU and I/O fell in this interval; else no baseline yet
                if S.prev_up is None or up is None or key[1] <= S.prev_up or key in prev_all:
                    continue
                pv = (0, 0, (0, 0) if it else None, (0, 0) if iw else None)
            own = max(0.0, (cpu - pv[0]) / TICK / dt)
            child = 0.0 if key[0] == 1 else max(0.0, (ccpu - pv[1] - lump_cpu[key]) / TICK / dt)
            S.per_cpu[key].append(own)
            cores += own + child
            top.append((own + child, key[0]))
            if it and pv[2]:
                r = (max(0, it[0] - pv[2][0]) / dt, max(0, it[1] - pv[2][1]) / dt)
                S.per_io[key].append(r)
                whole = key[0] != 1 and key not in io_unknown and iw and pv[3]
                io += max(0, iw[0] - pv[3][0] - lump_io[key]) / dt if whole else r[0]
    for k in [k for k in S.per_cpu if k not in cur]:
        S.per_cpu.pop(k, None)
        S.per_io.pop(k, None)
    d = drive_io()
    host, ct = (0.0, 0.0), (0.0, 0.0)
    if S.prev is not None and dt and dt > 0 and d and S.prev_d:
        host = (max(0, (d[0] - S.prev_d[0]) - (d[2] - S.prev_d[2])) / dt, max(0, (d[1] - S.prev_d[1]) - (d[3] - S.prev_d[3])) / dt)
        ct = (max(0, d[2] - S.prev_d[2]) / dt, max(0, d[3] - S.prev_d[3]) / dt)
        io = min(io, max(0, (d[0] - S.prev_d[0]) + (d[1] - S.prev_d[1])) / dt)
    if S.prev is not None and dt and dt > 0:
        S.hist.append((min(cores, NCPU), io, host[0], host[1], ct[0], ct[1]))
    S.prev, S.prev_all, S.prev_t, S.prev_d, S.prev_up = cur, allp, t, d, up
    S.top = top


def rules(S, P, cls, active, svc, others):
    """Every SCAN s: the CPU, I/O, memory and disk alerts, and their kills when IWATCH_KILL_OTHERS=1."""
    edge = S.edge
    if len(S.hist) >= S.n_min:
        last = list(S.hist)[-S.n_min:]
        avg_cores = sum(h[0] for h in last) / len(last)
        avg_io = sum(h[1] for h in last) / len(last)
        avg_host = sum(h[2] + h[3] for h in last) / len(last)
        tops = ", ".join(f"{tok(P[q]['comm'])}({q}) {c:.1f}" for c, q in sorted(S.top, reverse=True)[:3] if c >= 0.1 and q in P) or "-"
        edge("cpu", avg_cores >= CPU_ALERT, f"other programs use {avg_cores:.1f} cores over 1 min: {tops}", "the others' CPU is back under 4 cores")
        edge("io", avg_io >= IO_ALERT, f"other programs move {avg_io / MB:.0f} MB/s on the drive over 1 min", "the others' I/O is back under 300 MB/s")
        edge("host-io", avg_host >= HOST_IO_ALERT, f"the drive's other tenants (outside this container) move {avg_host / MB:.0f} MB/s over 1 min; not ours to act on", "the drive's other tenants are back under 500 MB/s")
    for key, h in list(S.per_cpu.items()):
        if len(h) >= S.n_hist and sum(h) / len(h) >= CPU_KILL and key[0] in P and active and not spared(P, key[0], cls, svc):
            kill(S, P[key[0]], signal.SIGTERM, f"{sum(h) / len(h):.1f} cores over 2 min", KILL_OTHERS)
    for key, h in list(S.per_io.items()):
        if len(h) >= S.n_hist and sum(x[0] for x in h) / len(h) >= IO_KILL and key[0] in P and active and not spared(P, key[0], cls, svc):
            kill(S, P[key[0]], signal.SIGTERM, f"{sum(x[0] for x in h) / len(h) / MB:.0f} MB/s on the drive over 2 min", KILL_OTHERS)
    hr, nf, sf = headroom(), node_free(), ssd_free()
    free = None if None in nf else sum(nf)
    orss = sum(P[q]["rss"] for q in others)
    edge("mem", hr is not None and hr < HEAD_ALERT, f"the container's memory headroom is {(hr or 0) / GIB:.0f} GiB (limit less working set)", "the container's memory headroom is back over 64 GiB")
    edge("other-rss", orss >= RSS_ALERT, f"other programs hold {orss / GIB:.0f} GiB resident", "the others' resident memory is back under 32 GiB")
    edge("node-mem", free is not None and free < NODE_ALERT, f"the NUMA nodes' free memory is {(free or 0) / GIB:.0f} GiB", "the NUMA nodes' free memory is back over 32 GiB")
    edge("ssd", sf is not None and sf < SSD_ALERT, f"/mnt/ssd has {(sf or 0) / GIB:.0f} GiB free", "/mnt/ssd is back over 100 GiB free")
    edge("preload", os.path.exists(f"{ETC}/ld.so.preload"), f"{ETC}/ld.so.preload exists: a preloaded library could hide processes from this watch", f"{ETC}/ld.so.preload is gone")
    if hr is not None and hr < HEAD_KILL and active and others and time.monotonic() - S.mem_kill_t >= MEM_HOLD:
        rss, q = max((P[q]["rss"], q) for q in others)
        if rss >= RSS_KILL_MIN:
            why = spared(P, q, cls, svc)
            if why is None:
                if kill(S, P[q], signal.SIGTERM, f"the largest other process ({rss / GIB:.0f} GiB) at {hr / GIB:.0f} GiB headroom", KILL_OTHERS):
                    S.mem_kill_t = time.monotonic()
            elif (q, P[q]["start"]) not in S.mem_said:
                S.mem_said.add((q, P[q]["start"]))
                out("ALERT", f"the largest other process ({rss / GIB:.0f} GiB) at {hr / GIB:.0f} GiB headroom is spared ({why}): {describe(P[q])}")
    if sf is not None and sf < SSD_KILL and active:
        for key, h in list(S.per_io.items()):
            w = [x[1] for x in list(h)[-S.n_min:]]
            if len(w) >= S.n_min and sum(w) / len(w) >= SSD_WRITER_MIN and key[0] in P and not spared(P, key[0], cls, svc):
                kill(S, P[key[0]], signal.SIGTERM, f"writing {sum(w) / len(w) / MB:.0f} MB/s with {sf / GIB:.0f} GiB free on /mnt/ssd", KILL_OTHERS)
    S.hr, S.nf, S.sf, S.orss = hr, nf, sf, orss


def run_checks(S):
    """Every SCAN s: our run's errors, a stalled driver log, the runner's STOP lines."""
    r = live_run()
    t = time.monotonic()
    if r["file"] and r["errors"] is not None:
        seen, said = S.run_err.get(r["file"], (0, -1e12))
        if r["errors"] > seen and t - said >= ERR_EVERY:
            out("ALERT", f"{r['label']}: errors {r['errors']} (was {seen}) at {r['t']} s")
            S.run_err[r["file"]] = (r["errors"], t)
    stalled = r["live"] and r["age"] is not None and r["age"] > STALL and (r["t"] or 0) < 3550
    S.edge("stall", stalled, f"{r['label']}: its driver log has not moved for {r['age'] or 0:.0f} s at {r['t']} s",
           f"{r['label']}: its driver log moves again" if r["live"] else f"{r['label']}: no longer live", hold=0)
    try:
        sz = os.path.getsize(RUNNER)
        if sz > S.runner_size:
            for l in tail(RUNNER, sz - S.runner_size).splitlines():
                if STOPPAT.search(l):
                    out("ALERT", f"runner: {esc(l[:200])}")
        S.runner_size = sz
    except Exception:
        pass
    S.run = r


def author_cuda(S, P, cls):
    """Once a minute: a CUDA program of the author's class (by its fds, or by libcuda's thread names when its fds cannot
    be read) is alerted, never killed: any first seen after START; one alive at START only if its command line names
    none of our tools (a vLLM server of ours running when the watch starts without its kept table is of this class)."""
    for pid, c in cls.items():
        p = P[pid]
        key = (pid, p["start"])
        if c != "author" or key in S.uid_cuda_said or (key in S.start_all and OUR_WORDS.search(p["cmd"])):
            continue
        devs = gpu_devs(p, first=True)
        if ("-uvm" in devs) if devs is not None else cuda_threads(pid):
            S.uid_cuda_said.add(key)
            out("ALERT", f"a CUDA program of the author's class, not one of our runs' (alert only): {describe(p)}")


def stat_line(S, P, cls, active, others):
    last = list(S.hist)[-S.n_min:]
    ours_gpu = sum(1 for q, c in cls.items() if c != "other" and "-uvm" in (gpu_devs(P[q], first=True) or ()))
    tops = ",".join(f"{tok(P[q]['comm'])}:{c:.1f}" for c, q in sorted(S.top, reverse=True)[:3] if c >= 0.05 and q in P) or "-"
    r = S.run

    def gib(x):
        return "?" if x is None else f"{x / GIB:.0f}"
    holders = sorted({k[0] for k in S.cuda_seen} | {k[0] for k in S.dev_seen})
    q = lambda x: "?" if x is None else x  # noqa: E731
    out("STAT", f"active {int(active)} run {r['label']}{' live' if r['live'] else ''} t {q(r['t'])} err {q(r['errors'])} | "
                f"others {len(others)} cpu {sum(h[0] for h in last) / len(last):.2f} top {tops} rss {S.orss / GIB:.1f}GiB "
                f"io {sum(h[1] for h in last) / len(last) / MB:.0f}MB/s | host-others r/w {sum(h[2] for h in last) / len(last) / MB:.0f}/"
                f"{sum(h[3] for h in last) / len(last) / MB:.0f}MB/s | headroom {gib(S.hr)}GiB node-free "
                f"{'/'.join(gib(x) for x in S.nf)}GiB ssd-free {gib(S.sf)}GiB | container r/w {sum(h[4] for h in last) / len(last) / MB:.0f}/"
                f"{sum(h[5] for h in last) / len(last) / MB:.0f}MB/s | opaque {len(S.opaque)} | "
                f"gpu ours {ours_gpu} others {','.join(str(x) for x in holders) or '-'} | CUDA kills {S.n_cuda_kills}")


def dump(P, cls, active, svc):
    out("DUMP", f"active {int(active)}; columns: pid uids sid ppid class cuda-rule other-rules | comm | exe | gpu; no command line")
    for pid in sorted(P):
        p = P[pid]
        g = gpu_devs(p)
        gt = ("cuda-threads" if cuda_threads(pid) else "opaque") if g is None else (",".join(sorted(g)) or "-")
        out("DUMP", f"{pid} {'/'.join(p['uids'])} {p['sid']} {p['ppid']} {cls[pid]} {(cuda_spared(P, pid, cls) or 'KILLABLE').replace(' ', '_')} "
                    f"{(spared(P, pid, cls, svc) or 'KILLABLE').replace(' ', '_')} | {esc(p['comm'])} | {esc(p['exe']) or '?'} | {gt}")


def prune(S, P):
    live = {(pid, p["start"]) for pid, p in P.items()}
    S.killed &= live
    S.would &= live
    S.refused &= live
    S.smi_said &= live
    S.smi_cuda &= live
    S.anc_kill = {k: v for k, v in S.anc_kill.items() if k in live}
    S.smi_like = {k: v for k, v in S.smi_like.items() if v > time.monotonic()}
    S.uid_cuda_said &= live
    S.start_all &= live
    S.mem_said &= live
    S.start_keys &= live
    S.attempts = {k: v for k, v in S.attempts.items() if k in live}
    S.respawn_said &= live
    t = time.monotonic()
    for groups in (S.groups, S.notes):
        for k in [k for k, g in groups.items() if g["said"] is not None and t - g["said"] > 3600 and not g["muted"]]:
            del groups[k]


def main():
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except Exception:
        pass
    me = os.getpid()
    S = State(me)
    k_scan = max(1, int(round(SCAN / FAST)))
    mode = ("on (all rules)" if KILL_OTHERS else "on (the CUDA rule; the others alert)") if KILL else "off"
    out("START", f"pid {me}; pass {FAST:g} s, scan {SCAN:g} s; kill mode {mode}{' (refused: a moved proc root)' if REFUSED else ''}; "
                 f"nvidia-smi on a sighting {'on' if SMI else 'off'}; drive {DEV} ({MAJMIN or '?'}); proc {PROC}; "
                 f"kept table {STATE or 'none'}")
    passes, errors, last_error = 0, 0, -1e12
    while True:
        t0 = time.monotonic()
        try:
            P, Z, up = snapshot(S.cache, t0)
            anc = {pid: list(ancestors(P, pid)) for pid in P}
            if not S.started:
                n = load_state(S, P)
            cls, active = classify(P, anc, me, S.sticky, S.esids)
            S.cls = cls
            if not S.started:
                S.start_keys = {(pid, P[pid]["start"]) for pid, c in cls.items() if c == "other"}
                S.start_all = {(pid, p["start"]) for pid, p in P.items()}
                S.started = True
                out("NOTE", f"kept table: {n} process(es) of ours restored; {len(S.start_keys)} other process(es) alive at START "
                            f"get {START_GRACE} s before a CUDA kill")
            save_state(S, P)
            boot = boot_sshd(P)
            svc = service_pids(P, anc, boot)
            if DUMP and not S.dumped:
                S.dumped = True
                dump(P, cls, active, svc)
            others = [pid for pid, c in cls.items() if c == "other"]
            scan = passes % k_scan == 0
            if scan:
                measure(S, P, Z, others, t0, up)
            reap_pending(S)
            gpu_pass(S, P, cls, active, svc, boot, anc)
            if scan:
                rules(S, P, cls, active, svc, others)
                run_checks(S)
                prune(S, P)
                if t0 - S.last_stat >= 60 and len(S.hist) >= 1:
                    S.last_stat = t0
                    author_cuda(S, P, cls)
                    stat_line(S, P, cls, active, others)
        except Exception as e:
            # a pass a second: a failure that repeats prints once a minute, with the count in between
            errors += 1
            if t0 - last_error >= 60:
                out("ERROR", err(e) + (f" ({errors - 1} more failed pass(es) since the last ERROR line)" if errors > 1 else ""))
                errors, last_error = 0, t0
        passes += 1
        if ONCE and passes >= ONCE:
            return
        time.sleep(max(0.05, FAST - (time.monotonic() - t0)))


if __name__ == "__main__":
    main()
