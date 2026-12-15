"""The recorded prompt tokens of each GAIA session's first call in MiniMax-M2.5's OpenHands archive (read-only), for
the plan's "the first prompt is 6.8K tokens against 11.8K recorded". The first call is the first reply event's
llm_response_id, as convert_openhands_index.session_calls finds it; its usage is the record's
metrics.token_usages entry with that response_id (present for part of the sessions only)."""
import json
import os
import re
import statistics as st
import tarfile

from common import AC, HERE

ARCHIVE = os.path.join(AC, "data/raw/openhands_index_gaia/MiniMax-M2.5.tar.gz")
ATTEMPT_FILE = re.compile(r"(?:^|/)output\.critic_attempt_(\d+)\.jsonl$")


def main():
    with tarfile.open(ARCHIVE, "r:*") as tar:
        names = [m.name for m in tar if m.isfile() and ATTEMPT_FILE.search(m.name)]
    rec, total, no_usage = [], 0, 0
    with tarfile.open(ARCHIVE, "r:*") as tar:
        for name in sorted(names, key=lambda n: int(ATTEMPT_FILE.search(n).group(1))):
            with tar.extractfile(name) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    total += 1
                    usage = {u["response_id"]: u for u in (r.get("metrics") or {}).get("token_usages") or []}
                    first = next((e["llm_response_id"] for e in r.get("history") or []
                                  if e.get("kind") in ("ActionEvent", "MessageEvent") and e.get("llm_response_id")),
                                 None)
                    u = usage.get(first) if first else None
                    if u and u.get("prompt_tokens"):
                        rec.append(int(u["prompt_tokens"]))
                    else:
                        no_usage += 1
    out = {"archive": os.path.relpath(ARCHIVE, AC), "records": total, "first_call_with_usage": len(rec),
           "without_usage": no_usage, "median": st.median(rec) if rec else None,
           "mean": round(st.mean(rec), 1) if rec else None, "min": min(rec, default=None), "max": max(rec, default=None)}
    print(json.dumps(out))
    with open(os.path.join(HERE, "first_prompt_recorded.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
