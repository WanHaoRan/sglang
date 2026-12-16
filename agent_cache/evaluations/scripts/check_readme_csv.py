"""Check a cell's numbers in evaluations/rate/README.md against its rate-sweep CSV. Host, CPU only:

    python3 -B evaluations/scripts/check_readme_csv.py <cell> [--figures DIR] [--tag TAG]       e.g. 14B_GAIA

Reads the README's lines for the cell: its per-run lines and 0.125-pair table rows, its "<rate> complete" paragraphs
and its cell table, written in the layout of the GAIA and Terminal-Bench cells (the SWE-bench sections have another
layout and give 0 numbers). Checks requests answered a second and TTFT mean, p50, p95 and p99 against
evaluations/rate/figures/<cell>/<cell>_rate_sweep_s0.csv (rows of kind "run"). A printed number matches when it is
within half a unit of its last digit of the CSV value. Ratios ("1.04 times") and rates without a CSV row (the dropped
0.150 runs) are skipped. Prints "<cell>: <n> of <m> numbers match the CSV", then one line per mismatch (exit 1).
--figures names another folder holding <cell>/<cell>_rate_sweep_s0.csv, such as the archive of the Terminal-Bench v1
runs (results/eval_tb_v1_20261214/rate/figures). --tag v2 reads the lines written "`<cell>` (v2) at ..." instead of
"`<cell>` at ...": the Terminal-Bench rerun's records, which the untagged lines (the v1 runs) leave out.
"""
import argparse
import csv
import os
import re
import sys

RATE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rate"))
BY_NAME = {"`unified`": "unified", "Continuum": "continuum_lmcache", "vLLM + LMCache": "vllm_lmcache",
           "HiCache": "sglang_hicache", "TokenCake": "tokencake"}
NAME_RE = r"(`unified`|Continuum|vLLM \+ LMCache|HiCache|TokenCake)"
RATES = ("0.025", "0.050", "0.075", "0.100", "0.125")
RUN_FIELDS = (("answered_per_s", r"window 900-3000 s: (\d+\.\d+) requests a second"),
              ("ttft_mean_s", r"mean TTFT (\d+\.\d+) s"), ("ttft_p50_s", r"\bp50 (\d+\.\d+)"),
              ("ttft_p95_s", r"\bp95 (\d+\.\d+)"), ("ttft_p99_s", r"\bp99 (\d+\.\d+) s"))
SUMMARY_FIELDS = (("answered_per_s", "Requests answered a second: "), ("ttft_mean_s", "Mean TTFT: "),
                  ("ttft_p95_s", "p95: "), ("ttft_p99_s", "p99: "))


def load_runs(cell: str, figures: str) -> dict:
    """(rate, method) -> the CSV's run row."""
    with open(os.path.join(figures, cell, f"{cell}_rate_sweep_s0.csv")) as f:
        return {(f"{float(r['rate']):.3f}", r["method"]): r for r in csv.DictReader(f) if r["kind"] == "run"}


def run_line_numbers(line: str, cell: str, where: int):
    """A per-run line or a 0.125-pair table row: its (where, rate, method, column, printed number)."""
    m1 = re.match(rf"^{cell} at (0\.\d{{3}}), `(\w+)`", line)
    m2 = re.match(rf"^\| {cell} \| \d+ \| `(\w+)` \|", line)
    if not (m1 or m2):
        return
    rate, method = (m1.group(1), m1.group(2)) if m1 else ("0.125", m2.group(1))
    for key, pattern in RUN_FIELDS:
        x = re.search(pattern, line)
        if x:
            yield where, rate, method, key, x.group(1)


def summary_numbers(line: str, cell: str, where: int):
    """A "<rate> complete" paragraph's ranked lists, ratios left out."""
    m = re.match(rf"^\*\*{cell} (0\.\d{{3}}) complete", line)
    if not m:
        return
    for key, label in SUMMARY_FIELDS:
        x = re.search(re.escape(label) + r"([^;.]*(?:\.\d+[^;.]*)*)", line)
        if x:
            for name, num in re.findall(NAME_RE + r" (\d+\.\d+)(?!\d| times)", x.group(1)):
                yield where, m.group(1), BY_NAME[name], key, num


def table_numbers(lines: list, i: int, cell: str):
    """The cell table below a "complete (`ALL DONE` ...)" line: answered a second / mean TTFT / p99 a rate."""
    if not re.match(rf"^\*\*{cell} complete", lines[i]):
        return
    for j in range(i + 2, min(i + 9, len(lines))):
        x = re.match(rf"^\| {NAME_RE} \| (.*) \|$", lines[j])
        if not x:
            continue
        for rate, cell_text in zip(RATES, x.group(2).split(" | ")):
            for key, num in zip(("answered_per_s", "ttft_mean_s", "ttft_p99_s"), cell_text.split(" / ")):
                yield j + 1, rate, BY_NAME[x.group(1)], key, num


def printed_numbers(lines: list, cell: str):
    for i, line in enumerate(lines):
        yield from run_line_numbers(line, cell, i + 1)
        yield from summary_numbers(line, cell, i + 1)
        yield from table_numbers(lines, i, cell)


def matches(printed: str, value: float) -> bool:
    digits = len(printed.split(".")[1]) if "." in printed else 0
    return abs(float(printed.replace(",", "")) - value) <= 0.5 * 10 ** -digits + 1e-9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cell")
    ap.add_argument("--figures", default=os.path.join(RATE_DIR, "figures"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cell = a.cell
    runs = load_runs(cell, a.figures)
    # The README label as a pattern: `<cell>`, then " (<tag>)" for a tagged record.
    label = re.escape(f"`{cell}`") + (rf" \({re.escape(a.tag)}\)" if a.tag else "")
    with open(os.path.join(RATE_DIR, "README.md")) as f:
        lines = f.read().splitlines()
    n_ok, bad = 0, []
    for where, rate, method, key, num in printed_numbers(lines, label):
        if (rate, method) not in runs:
            continue
        want = float(runs[(rate, method)][key])
        if matches(num, want):
            n_ok += 1
        else:
            bad.append(f"line {where}: {rate} {method} {key} printed {num}, CSV {want}")
    print(f"{cell}{' (' + a.tag + ')' if a.tag else ''}: {n_ok} of {n_ok + len(bad)} numbers match the CSV")
    for b in bad:
        print(b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
