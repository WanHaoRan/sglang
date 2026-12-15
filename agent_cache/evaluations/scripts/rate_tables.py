"""The rate sweeps' cross-cell result, as evaluations/rate/README.md gives it in "The four cells' result". Host, CPU
only; reads only the six cells' rate-sweep CSVs:

    python3 -B evaluations/scripts/rate_tables.py

From evaluations/rate/figures/<cell>/<cell>_rate_sweep_s0.csv (rows of kind "run": the window 900-3000 s) it prints,
as the README's Markdown lines:
- unified's requests answered a second over the best baseline's, a row a cell and a column a rate;
- the best baseline at 0.075, 0.100 and 0.125;
- unified's p99 TTFT against the lowest baseline p99 at those rates;
- where a baseline has a lower mean or p99 TTFT than unified, on the four GAIA and Terminal-Bench cells.
--fig CELL=DIR (repeatable) reads that cell's CSV from DIR/<cell>/ instead. The README's section, written before the
Terminal-Bench rerun, holds the v1 runs' rows, now archived:

    python3 -B evaluations/scripts/rate_tables.py \
        --fig 14B_TerminalBench=results/eval_tb_v1_20261214/rate/figures \
        --fig 30B_TerminalBench=results/eval_tb_v1_20261214/rate/figures
"""
import argparse
import csv
import os
import sys

RATE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rate"))
# Each cell's cap, as in its point folders' names n<cap>_s0; the label of its rows only.
CELLS = (("14B_FreeInference", 48), ("30B_FreeInference", 64), ("14B_GAIA", 48), ("30B_GAIA", 64),
         ("14B_TerminalBench", 48), ("30B_TerminalBench", 64))
NEW_CELLS = ("14B_GAIA", "30B_GAIA", "14B_TerminalBench", "30B_TerminalBench")
OURS = "unified"
BASELINES = ("continuum_lmcache", "vllm_lmcache", "sglang_hicache", "tokencake")
NAME = {"continuum_lmcache": "Continuum", "vllm_lmcache": "vLLM + LMCache", "sglang_hicache": "HiCache",
        "tokencake": "TokenCake"}
RATES = ("0.025", "0.050", "0.075", "0.100", "0.125")
SATURATED = RATES[2:]


def load(cell: str, figures: str) -> dict:
    """(rate, method) -> the CSV's run row."""
    with open(os.path.join(figures, cell, f"{cell}_rate_sweep_s0.csv")) as f:
        return {(f"{float(r['rate']):.3f}", r["method"]): r for r in csv.DictReader(f) if r["kind"] == "run"}


def value(runs: dict, rate: str, method: str, key: str) -> float:
    return float(runs[(rate, method)][key])


def best_baseline(runs: dict, rate: str, key: str, low: bool) -> tuple:
    """(value, method) of the baseline with the lowest (low) or highest value of key at the rate."""
    pick = min if low else max
    return pick((value(runs, rate, m, key), m) for m in BASELINES)


def pair_text(theirs: float, ours: float, decimals: int) -> str:
    """'<theirs> against <ours> s', with one more decimal while the two would print the same."""
    while f"{theirs:.{decimals}f}" == f"{ours:.{decimals}f}" and decimals < 6:
        decimals += 1
    return f"{theirs:.{decimals}f} against {ours:.{decimals}f} s"


def exceptions(runs: dict, cell: str, key: str, decimals: int) -> list:
    """Rates at which a baseline's key is below unified's, as the README words them."""
    out = []
    for rate in RATES:
        theirs, method = best_baseline(runs, rate, key, low=True)
        ours = value(runs, rate, OURS, key)
        if theirs < ours:
            out.append(f"`{cell}` at {rate} ({NAME[method]} {pair_text(theirs, ours, decimals)})")
    return out


def ratio_table(data: dict) -> list:
    out = ["| Cell (cap) | " + " | ".join(RATES) + " |", "|---" * (len(RATES) + 1) + "|"]
    for cell, cap in CELLS:
        ratios = [value(data[cell], q, OURS, "answered_per_s") / best_baseline(data[cell], q, "answered_per_s",
                                                                                 low=False)[0] for q in RATES]
        out.append(f"| `{cell}` ({cap}) | " + " | ".join(f"{r:.2f}" for r in ratios) + " |")
    return out


def best_names(data: dict) -> str:
    parts = []
    for cell, _cap in CELLS:
        names = [NAME[best_baseline(data[cell], q, "answered_per_s", low=False)[1]] for q in SATURATED]
        parts.append(f"`{cell}` {', '.join(names)}")
    return "The best baseline at 0.075, 0.100 and 0.125: " + "; ".join(parts) + "."


def p99_table(data: dict) -> list:
    out = ["| Cell (cap) | " + " | ".join(SATURATED) + " |", "|---" * (len(SATURATED) + 1) + "|"]
    for cell, cap in CELLS:
        pairs = [f"{value(data[cell], q, OURS, 'ttft_p99_s'):.1f} / "
                 f"{best_baseline(data[cell], q, 'ttft_p99_s', low=True)[0]:.1f}" for q in SATURATED]
        out.append(f"| `{cell}` ({cap}) | " + " | ".join(pairs) + " |")
    return out


def lowest_ttft(data: dict) -> str:
    def everywhere_but(exc: list) -> str:
        return "`unified` everywhere" + (" except " + "; ".join(exc) if exc else "")

    mean = [e for c in NEW_CELLS for e in exceptions(data[c], c, "ttft_mean_s", decimals=2)]
    p99 = [e for c in NEW_CELLS for e in exceptions(data[c], c, "ttft_p99_s", decimals=1)]
    return (f"Lowest mean TTFT on the four new cells: {everywhere_but(mean)}. "
            f"Lowest p99: {everywhere_but(p99)}.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fig", action="append", default=[], metavar="CELL=DIR")
    a = ap.parse_args()
    where = dict(f.split("=", 1) for f in a.fig)
    data = {cell: load(cell, where.get(cell, os.path.join(RATE_DIR, "figures"))) for cell, _cap in CELLS}
    missing = [f"{cell} {q} {m}" for cell, _cap in CELLS for q in RATES for m in (OURS,) + BASELINES
               if (q, m) not in data[cell]]
    if missing:
        sys.exit(f"STOP: no run row for {', '.join(missing)}")
    print("\n".join(ratio_table(data)))
    print()
    print(best_names(data))
    print()
    print("p99 TTFT in seconds, `unified` / the lowest baseline:")
    print()
    print("\n".join(p99_table(data)))
    print()
    print(lowest_ttft(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
