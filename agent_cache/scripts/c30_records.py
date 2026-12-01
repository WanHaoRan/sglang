"""The run records behind results/compare_c30_baselines/, read on any host (standard library only).

c30_baseline_figures.py imports this module. It stands in for the three box-only modules the figures used to need
(frozen/oracle_scripts_staging: adapt_runs, compare_arms, plot_pricing_vs_jit) and was checked against their outputs:
adapt_client() writes the box's adapted client files byte for byte, and load_arm() + paired() give the box's
paired_with_ours.csv, intervals included.

It also gives what the box's figures left out:
  complete_requests()    every request a client sent. A client writes a record only when a request ends, so a request
                         still in flight when it stopped (the 7,200 s deadline + 30 s grace) leaves none, and a request
                         that got no data for 3,600 s and was re-sent is recorded with the re-send's send time.
                         Continuum logs every request it received (scheduler_timestamps): one it had not answered by the
                         stop enters with its wait until the stop, or until the server first admitted it (a first token
                         cannot come earlier), a lower bound. For the other arms the client's in-flight count says how
                         many requests were still in flight in each minute, but not whether their first token had
                         come; they count as sent, with no TTFT.
  exact_waiting()        users waiting for a session slot: arrivals minus the client's count of users let in.
  first_token_pending()  users in session whose first request has no first token yet.
Only arrival-mode runs of scripts/replay_programs.py (and baselines/common/replay_baseline.py, which reuses it).
"""
from __future__ import annotations

import bisect
import collections
import json
import math
import os
import random
from typing import NamedTuple

SOCK_READ_S = 3600.0   # aiohttp sock_read of the clients (baselines/common/replay_baseline.py, scripts/replay_programs.py)
MATCH_TOL_S = 5.0      # client send to Continuum's arrival of the same request: measured 2 ms to 2.7 s in campaign 30


# ----------------------------------------------------------------------------- raw client records
def read_raw(path: str) -> dict:
    """A programs client's client.jsonl: run, req (file order), lanes (time order), play by id, cancelled, summary."""
    out = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r.get("kind")].append(r)
    run = out["run"][0]
    if not run["args"].get("arrival_rate") or run["args"].get("lanes"):
        raise ValueError(f"{path}: not an arrival-mode run; users and unrecorded requests are derived for those only")
    return dict(path=path, t_start=run["t_start"], args=run["args"], trees=run.get("trees"), reqs=out["req"],
                lanes=sorted(out["lanes"], key=lambda r: r["t"]), plays={p["play"]: p for p in out["play"]},
                cancelled=out["cancelled"], summary=(out["summary"] or [None])[0])


def stop_time(raw: dict) -> float:
    """When the client cancelled what was still in flight: its "cancelled" record, else the deadline + grace."""
    if raw["cancelled"]:
        return raw["cancelled"][0]["t"]
    return float(raw["args"]["duration"]) + float(raw["args"].get("grace") or 30.0)


def answered(r: dict) -> bool:
    return r.get("phase") == "profile" and not r.get("error") and r.get("ttft") is not None


# ----------------------------------------------------------------------------- the box's adapter
def _raw_cached(r: dict) -> int:
    details = r.get("cached_details") or {}
    if details:
        return sum(int(details.get(k) or 0) for k in ("device", "host", "storage"))
    return int(r.get("cached_tokens") or 0)


def adapt_records(rows: list, host_tokens_at) -> list:
    """The box's adapt_runs: raw records to timeline.py's format (run, turn, users, summary; play and cancelled
    dropped). A turn is a recorded request with a TTFT; conv is the stream instance, turn its index k."""
    out, args = [], {}
    for r in rows:
        kind = r.get("kind")
        if kind == "run":
            args = r.get("args") or {}
            out.append({"kind": "run", "t_start": r["t_start"],
                        "args": {"tag": args.get("tag"), "recipe": args.get("recipe"), "hints": args.get("hints"),
                                 "host_tokens_before": host_tokens_at(r["t_start"])}})
        elif kind == "req":
            if r.get("error") or r.get("ttft") is None or r.get("phase", "profile") != "profile":
                continue
            cd = r.get("cached_details") or {}
            t = {"kind": "turn", "conv": r["inst"], "turn": r["k"]}
            t.update({k: r[k] for k in ("t_send", "ttft", "latency", "prompt_tokens", "completion_tokens", "cached_tokens")})
            t["cached_details"] = {k: int(cd.get(k) or 0) for k in ("device", "host", "storage")}
            t["gap_slept"] = r["wait_s"]
            t["mid_start"] = False
            t["reply_reprefilled"] = max(0, int(r.get("ideal_cached") or 0) - _raw_cached(r))
            t["role"] = r.get("role")
            t["gap_kind"] = r.get("gap")
            t["tree"] = r.get("tree")
            out.append(t)
        elif kind == "lanes":
            out.append({"kind": "users", "t": r["t"], "live": r["live"], "waiting": r.get("waiting", 0),
                        "cap": args.get("max_active"), "in_flight": r["in_flight"]})
        elif kind == "summary":
            out.append(dict(r))
    return out


def adapt_client(raw_client_path: str, dst_path: str, host_tokens_at) -> str:
    rows = [json.loads(line) for line in open(raw_client_path) if line.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "w") as f:
        for rec in adapt_records(rows, host_tokens_at):
            f.write(json.dumps(rec) + "\n")
    return dst_path


# ----------------------------------------------------------------------------- compare_arms.py's pairing
def load_arm(raw_client_path: str, cut: float) -> dict:
    """compare_arms.load_arm's requests sent before the cut: (play, stream, k) -> TTFT of each recorded request."""
    raw = read_raw(raw_client_path)
    return {(r["play"], r["stream"], r["k"]): r["ttft"] for r in raw["reqs"] if answered(r) and r["t_send"] < cut}


def paired(a: dict, b: dict, rng: random.Random) -> dict:
    """b - a on the keys both have; 95 % interval from resampling users (plays), 2,000 draws, as compare_arms.py."""
    by_play = {}
    for k in a.keys() & b.keys():
        s, n = by_play.get(k[0], (0.0, 0))
        by_play[k[0]] = (s + (b[k] - a[k]), n + 1)
    plays = sorted(by_play)
    boots = []
    for _ in range(2000):
        s = n = 0
        for p in rng.choices(plays, k=len(plays)):
            s += by_play[p][0]
            n += by_play[p][1]
        boots.append(s / n)
    boots.sort()
    n = sum(v[1] for v in by_play.values())
    return dict(n=n, diff=sum(v[0] for v in by_play.values()) / n, lo=boots[50], hi=boots[1949])


def user_interval(values: dict, rng: random.Random) -> tuple:
    """95 % interval of a mean over requests, resampling users as paired() does: values maps (play, ...) -> value."""
    by_play = {}
    for k, v in values.items():
        s, n = by_play.get(k[0], (0.0, 0))
        by_play[k[0]] = (s + v, n + 1)
    plays = sorted(by_play)
    boots = []
    for _ in range(2000):
        s = n = 0
        for p in rng.choices(plays, k=len(plays)):
            s += by_play[p][0]
            n += by_play[p][1]
        boots.append(s / n)
    boots.sort()
    return boots[50], boots[1949]


# ----------------------------------------------------------------------------- users
def arrival_times(raw: dict) -> list:
    """The client's user arrivals (replay_programs.run_arrivals): play p is the p-th one, while trees last."""
    args = raw["args"]
    rng, t, out = random.Random(f"{args['seed']}:arrivals"), 0.0, []
    while t < args["duration"] and (raw["trees"] is None or len(out) < raw["trees"]):
        out.append(t)
        t += rng.expovariate(args["arrival_rate"])
    return out


def exact_waiting(raw: dict) -> list:
    """At every lanes record: users arrived minus users let into a session (lanes "plays" counts every user let in,
    whether or not any of its requests has a record)."""
    arr = arrival_times(raw)
    return [dict(t=ln["t"], waiting=bisect.bisect_right(arr, ln["t"]) - ln["plays"], live=ln["live"],
                 cap=raw["args"].get("max_active") or 0, in_flight=ln["in_flight"]) for ln in raw["lanes"]]


def first_token_pending(raw: dict) -> list:
    """At every lanes record: users let in whose first request (stream 0, k 0) has no first token yet. A user with no
    record of it was still waiting when the client stopped (or admitted with the first token not logged); a re-sent
    request's record holds the re-send's send and TTFT, whose sum is still its first-token time."""
    first_token = {}
    for r in raw["reqs"]:
        if r.get("phase") == "profile" and r["stream"] == 0 and r["k"] == 0:
            first_token[r["play"]] = r["t_send"] + r["ttft"] if answered(r) else math.inf
    return [dict(t=ln["t"], pending=sum(1 for p in range(ln["plays"]) if first_token.get(p, math.inf) > ln["t"]))
            for ln in raw["lanes"]]


# ----------------------------------------------------------------------------- re-sent requests
def client_timeouts(raw: dict) -> set:
    """rids of re-sent requests whose first attempt waited SOCK_READ_S for data, told from the client's own records:
    the client re-sends once after any connection error, and only a read timeout re-sends that late. A request is due
    at its stream predecessor's end plus the recorded wait, a user's first at the user's let-in (its play record).
    One with no such record counts as a connection retry; were it a timeout, its first attempt would be in flight
    unaccounted for 3,600 s, and unrecorded_by_minute() raises on that."""
    ends = {(r["play"], r["stream"], r["k"]): r["t_send"] + r["latency"] for r in raw["reqs"] if answered(r)}
    out = set()
    for r in raw["reqs"]:
        if not r.get("retried"):
            continue
        if r["k"] > 0 and (r["play"], r["stream"], r["k"] - 1) in ends:
            due = ends[(r["play"], r["stream"], r["k"] - 1)] + r["wait_s"]
        elif r["k"] == 0 and r["stream"] == 0 and r["play"] in raw["plays"]:
            due = raw["plays"][r["play"]]["start"]
        else:
            continue
        if r["t_send"] - due >= SOCK_READ_S - MATCH_TOL_S:
            out.add(r["rid"])
    return out


# ----------------------------------------------------------------------------- Continuum's scheduler
class ServerReq(NamedTuple):
    """One request as Continuum's scheduler logged it; times in seconds since the client started (None: never)."""
    job: str
    conv: int
    n: int                 # the job's n-th arrival (a timed-out request arrives twice)
    arrival: float
    first_run: float | None
    departure: float | None


def load_scheduler(run_dir: str, t_start: float) -> list:
    """<run>/scheduler_timestamps: job "<tag>-c<conv>" -> events in order. Its stamps are on the client's clock."""
    with open(os.path.join(run_dir, "scheduler_timestamps")) as f:
        jobs = json.load(f)
    out = []
    for job, events in jobs.items():
        cur, n = None, 0
        for e in events:
            if "Request_arrival_time" in e:
                if cur is not None:
                    out.append(ServerReq(**cur))
                cur = dict(job=job, conv=int(job.rsplit("-c", 1)[1]), n=n, arrival=e["Request_arrival_time"] - t_start,
                           first_run=None, departure=None)
                n += 1
            elif cur is None:
                continue   # pins and unpins between requests
            elif "waiting_to_running" in e and cur["first_run"] is None:
                cur["first_run"] = e["waiting_to_running"] - t_start
            elif "Request_departure_time" in e:
                cur["departure"] = e["Request_departure_time"] - t_start
                out.append(ServerReq(**cur))
                cur = None
        if cur is not None:
            out.append(ServerReq(**cur))
    return out


def match(reqs: list, server: list, tag: str) -> tuple:
    """(pairs, server requests no record matched, records no server request matched): each record goes to its job's
    arrival nearest its send, one to one."""
    by_job = collections.defaultdict(list)
    for s in server:
        by_job[s.job].append(s)
    pairs, lost_client, used = [], [], set()
    for r in sorted(reqs, key=lambda r: r["t_send"]):
        cands = [s for s in by_job.get(f"{tag}-c{r['inst']}", ()) if (s.job, s.n) not in used]
        best = min(cands, key=lambda s: abs(s.arrival - r["t_send"]), default=None)
        if best is None or abs(best.arrival - r["t_send"]) > MATCH_TOL_S:
            lost_client.append(r)
            continue
        used.add((best.job, best.n))
        pairs.append((r, best))
    return pairs, [s for s in server if (s.job, s.n) not in used], lost_client


def server_timeouts(pairs: list, lost: list) -> tuple:
    """(rids of re-sent requests whose first attempt waited SOCK_READ_S at the server, (job, n) of those first
    attempts). A first attempt is an arrival of the same job with no record of its own, never admitted, which left
    when the re-send arrived, SOCK_READ_S after it came. The other re-sends followed a failed pooled connection that
    never reached the scheduler: their record is true."""
    lost_by_job = collections.defaultdict(list)
    for s in lost:
        lost_by_job[s.job].append(s)
    rids, firsts = set(), set()
    for r, s in pairs:
        if not r.get("retried"):
            continue
        for p in lost_by_job[s.job]:
            if p.first_run is None and p.departure is not None and abs(p.departure - s.arrival) < MATCH_TOL_S \
                    and abs(s.arrival - p.arrival - SOCK_READ_S) < MATCH_TOL_S:
                rids.add(r["rid"])
                firsts.add((p.job, p.n))
    return rids, firsts


def conv_owners(raw_paths: list) -> dict:
    """conv -> (play, stream) from every given client's records. The clients number a user's streams when they let
    it in, in arrival order, so a conv is the same stream in every arm (checked: no conflict over campaigns 30, 34
    and 40)."""
    out = {}
    for path in raw_paths:
        for r in read_raw(path)["reqs"]:
            key = (r["play"], r["stream"])
            if out.setdefault(r["inst"], key) != key:
                raise ValueError(f"{path}: conv {r['inst']} is {key} here and {out[r['inst']]} elsewhere")
    return out


# ----------------------------------------------------------------------------- the complete request set
class Sent(NamedTuple):
    """A request the client sent. ttft is the time to first token, a lower bound when bound is True, or NaN when
    unknown (in flight at the stop on an arm with no scheduler log). play, stream and k are None for a request known
    only from the client's in-flight count."""
    play: int | None
    stream: int | None
    k: int | None
    conv: int | None
    t_send: float
    ttft: float
    bound: bool
    status: str   # answered | timeout_resent | timeout_error | cancelled_waiting | cancelled_running | in_flight_at_stop


# The client stamps a send (rounded to 1 ms) and counts it in flight in one event-loop step, and stops counting it and
# stamps its latency (rounded to 0.1 ms) in one step (replay_programs.py _post); lanes stamps are rounded to 1 ms too.
# So a recorded send at a lanes stamp's millisecond, or an end this close to it, may fall on either side of it.
TIE_S = 0.0011


def _recorded_in_flight(ok: list, t: float) -> tuple:
    """(recorded requests surely in the client's in-flight count at the lanes stamp t, ones a tie leaves undecided)."""
    sure = tie = 0
    for r in ok:
        start, end = r["t_send"], r["t_send"] + r["latency"]
        if start > t + 0.0005 or end <= t - TIE_S:
            continue
        if start < t - 0.0005 and end > t + TIE_S:
            sure += 1
        else:
            tie += 1
    return sure, tie


def unrecorded_by_minute(raw: dict, timeouts: set) -> tuple:
    """(windows, (lo, hi)). A window (t0, t1, n): n requests the client never recorded were sent in (t0, t1], between
    two lanes records; lo to hi of them were in flight at the stop. At each lanes record the client's in-flight count
    minus the recorded requests in flight then (and error requests and the first attempts of requests re-sent after a
    timeout) is the unrecorded requests sent by then. Such a request never ends before the stop, so the count never
    falls. A millisecond tie can leave a recorded request's side undecided at a lanes record, so the count is known
    within a range there: the windows are the earliest the records allow, which keeps a check that none was sent
    before a cut safe. Records that allow no never-falling count raise."""
    deadline = float(raw["args"]["duration"])
    if not raw["lanes"] or raw["lanes"][-1]["t"] < deadline:
        raise ValueError(f"{raw['path']}: the last lanes record comes before the deadline: later sends would go uncounted")
    ok = [r for r in raw["reqs"] if not r.get("error") and r.get("latency") is not None]   # any phase: all were in flight
    errs = sorted((r for r in raw["reqs"] if r.get("error")), key=lambda r: r["t_send"])
    resent = [r for r in raw["reqs"] if r["rid"] in timeouts]
    stamps, bounds = [], []
    for ln in raw["lanes"]:
        t = ln["t"]
        sure, tie = _recorded_in_flight(ok, t)
        late_errs = len(errs) - ln["errors"]
        err = sum(1 for r in errs[len(errs) - late_errs:] if r["t_send"] <= t) if late_errs > 0 else 0
        first = sum(1 for r in resent if r["t_send"] - SOCK_READ_S < t <= r["t_send"])
        most = ln["in_flight"] - sure - err - first   # every undecided request outside the client's count
        stamps.append(t)
        bounds.append((most - tie, most))
    least, prev = [], 0   # the smallest never-falling count within the bounds
    for lo, _hi in bounds:
        prev = max(prev, lo)
        least.append(prev)
    greatest, nxt = [], math.inf   # the largest one: it rises at the earliest stamps the records allow
    for _lo, hi in reversed(bounds):
        nxt = min(nxt, hi)
        greatest.append(nxt)
    greatest.reverse()
    for t, a, b in zip(stamps, least, greatest):
        if b < a:
            raise ValueError(f"{raw['path']}: at {t:.3f} s the unrecorded requests in flight would have to fall, more "
                             "than its millisecond ties allow: a record does not match the client's in-flight count")
    out, prev_u, prev_t = [], 0, 0.0
    for t, u in zip(stamps, greatest):
        if u > prev_u:
            out.append((prev_t, t, u - prev_u))
        prev_u, prev_t = u, t
    return out, (least[-1], greatest[-1])


def _resent_or_failed(raw: dict, timeouts: set) -> tuple:
    """({rid: Sent} for records re-placed at their first send, [Sent] for requests the client gave up on)."""
    replaced, failed = {}, []
    for r in raw["reqs"]:
        if r["rid"] in timeouts:   # first sent SOCK_READ_S before the recorded re-send, which answered it
            if not answered(r):
                raise ValueError(f"{r['rid']}: re-sent after a timeout and then failed")
            replaced[r["rid"]] = Sent(r["play"], r["stream"], r["k"], r["inst"], r["t_send"] - SOCK_READ_S,
                                      r["ttft"] + SOCK_READ_S, False, "timeout_resent")
        elif r.get("error") and r.get("phase") == "profile":
            if "Timeout" not in str(r["error"]):
                raise ValueError(f"{r['rid']}: an error other than the read timeout: {r['error']}")
            failed.append(Sent(r["play"], r["stream"], r["k"], r["inst"], r["t_send"], SOCK_READ_S, True, "timeout_error"))
    return replaced, failed


def _from_scheduler(raw: dict, run_dir: str, owners: dict) -> tuple:
    """(re-placed records, requests with no record, notes) for a Continuum run, from its scheduler_timestamps."""
    stop = stop_time(raw)
    server = load_scheduler(run_dir, raw["t_start"])
    pairs, lost_server, lost_client = match(raw["reqs"], server, raw["args"]["tag"])
    if lost_client:
        raise ValueError(f"{run_dir}: {len(lost_client)} client records without a server request")
    timeouts, first_attempts = server_timeouts(pairs, lost_server)
    replaced, missing = _resent_or_failed(raw, timeouts)
    by_job = collections.defaultdict(list)
    for r, s in sorted(pairs, key=lambda p: p[1].arrival):
        by_job[s.job].append((r, s))
    for s in lost_server:
        if (s.job, s.n) in first_attempts:
            continue   # the first attempt of a request re-sent after a timeout, placed through its record
        if any(x.arrival > s.arrival for _, x in by_job[s.job]):
            raise ValueError(f"{s.job}: request {s.n} has no record but a later one does")
        if s.departure is not None and s.departure < stop - MATCH_TOL_S:
            raise ValueError(f"{s.job}: request {s.n} has no record but left at {s.departure:.1f} s, before the stop")
        recs = by_job[s.job]
        k = recs[-1][0]["k"] + 1 if recs else 0
        play, stream = owners.get(s.conv, (None, None))
        running = s.first_run is not None and s.first_run < stop
        # a first token cannot come before the first admission; one never admitted waited until the stop
        bound = (s.first_run if running else stop) - s.arrival
        missing.append(Sent(play, stream, k, s.conv, s.arrival, bound, True,
                            "cancelled_running" if running else "cancelled_waiting"))
    _windows, (lo, hi) = unrecorded_by_minute(raw, timeouts)
    server_view = sum(1 for m in missing if m.status.startswith("cancelled"))
    if not lo <= server_view <= hi:
        raise ValueError(f"{run_dir}: the client's in-flight count leaves {lo} to {hi} unrecorded requests, the "
                         f"server {server_view}")
    return replaced, missing, dict(server_requests=len(server), timeouts=timeouts)


def _from_client(raw: dict) -> tuple:
    """(re-placed records, requests with no record, notes) for an arm with no scheduler log. A request the client
    never recorded was in flight at the stop; whether its first token had come is unknown. Where a millisecond tie
    leaves their number open, the largest the records allow is taken and notes give the range."""
    timeouts = client_timeouts(raw)
    replaced, missing = _resent_or_failed(raw, timeouts)
    windows, (lo, hi) = unrecorded_by_minute(raw, timeouts)
    missing += [Sent(None, None, None, None, t0, math.nan, False, "in_flight_at_stop")
                for t0, _t1, n in windows for _ in range(n)]
    notes = dict(timeouts=timeouts)
    if lo != hi:
        notes["in_flight_at_stop_range"] = (lo, hi)
    return replaced, missing, notes


def complete_requests(raw_path: str, run_dir: str | None = None, owners: dict | None = None) -> tuple:
    """(every request the client sent as Sent, notes). With run_dir holding Continuum's scheduler_timestamps the
    unrecorded requests come from the server, else from the client's in-flight count. owners maps conv -> (play,
    stream) for requests with no record (conv_owners())."""
    raw = read_raw(raw_path)
    if run_dir is not None and os.path.exists(os.path.join(run_dir, "scheduler_timestamps")):
        replaced, missing, notes = _from_scheduler(raw, run_dir, owners or {})
    else:
        replaced, missing, notes = _from_client(raw)
    sent = [replaced.get(r["rid"]) or Sent(r["play"], r["stream"], r["k"], r["inst"], r["t_send"], r["ttft"], False,
                                           "answered")
            for r in raw["reqs"] if answered(r)]
    notes.update(collections.Counter(s.status for s in sent + missing))
    return sent + missing, notes
