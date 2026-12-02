"""Decode speed of two runs at the same load, from SGLang's "Decode batch" lines: gen throughput per running request,
by #running-req bucket, over the whole run. A slower GPU unit shows as lower throughput at equal batch size.

    python3 gpu_speed.py <server.log of A> <server.log of B>
"""
import re
import statistics as st
import sys

LINE = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+), .*gen throughput \(token/s\): ([0-9.]+)")


def load(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            n, tok, thr = int(m.group(1)), int(m.group(2)), float(m.group(3))
            if n < 4 or thr <= 0:
                continue
            b = min(n // 8 * 8, 64)
            kb = min(tok // 200_000 * 200_000, 600_000)
            out.setdefault((b, kb), []).append(thr / n)
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
print("bucket (#running-req from, #token from): n_A, n_B, median tokens/s per request A, B, B/A")
for key in sorted(set(a) & set(b)):
    if len(a[key]) < 50 or len(b[key]) < 50:
        continue
    ma, mb = st.median(a[key]), st.median(b[key])
    print(f"  running {key[0]:>2}+, tokens {key[1]:>7}+: {len(a[key]):>6} {len(b[key]):>6}  {ma:7.2f} {mb:7.2f}  {mb / ma:5.3f}")
