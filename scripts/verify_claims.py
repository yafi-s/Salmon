"""Reproduce published v1.0-salmon numbers on a CPU.

    python scripts/verify_claims.py           # about 2 minutes: 1,000 positions, 400 puzzles, C++ parity
    python scripts/verify_claims.py --full    # about 25 minutes: all 10,000 positions and 10,000 puzzles

The default run needs no download. Its positions are the first 1,000 and its puzzles the first 400 of the
published 10,000-item sets. --full needs scripts/fetch_eval_sets.py first. Exits 1 if any check misses.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_parity_fixture import write_fixtures  # noqa: E402

from salmon.engine import SalmonEngine  # noqa: E402
from salmon.eval import eval_chessbench_av, eval_puzzles, wilson_interval  # noqa: E402

CKPT = ROOT / "checkpoints/v1.0-salmon"
SAMPLE = ROOT / "docs/benchmarks/cpu-verification"
FULL = ROOT / "benchmarks/eval_sets"


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, name: str, value: float, expected: float, tolerance: float, source: str, n: int = 0) -> None:
        row = {"metric": name, "value": value, "expected": expected, "tolerance": tolerance, "source": source}
        ci = ""
        if n:
            row["n"], row["wilson_95"] = n, wilson_interval(round(value * n), n)
            ci = f"  95% CI {row['wilson_95'][0]:.3f}-{row['wilson_95'][1]:.3f} (n={n})"
        row["ok"] = abs(value - expected) <= tolerance + 1e-9
        self.rows.append(row)
        verdict = "ok  " if row["ok"] else "MISS"
        print(f"  {verdict} {name:<24} {value:.5f}  expected {expected:.5f} +/- {tolerance:g}  [{source}]{ci}", flush=True)


def cpp_parity() -> str:
    """Compare C++ and Python encoding, move indices and PUCT on seeded positions. Needs no weights."""
    if shutil.which("g++") is None:
        return "skipped: g++ not found"
    with tempfile.TemporaryDirectory() as tmp:
        counts = write_fixtures(Path(tmp))
        binary = f"{tmp}/test_cpp_parity"
        flags = ["-std=c++17", "-O1", "-pthread", "-Isrc", "-Ithird_party"]
        subprocess.run(["g++", *flags, "tests/test_cpp_parity.cpp", "-o", binary], check=True, cwd=ROOT / "cpp")
        fixtures = ["--fixture", f"{tmp}/encoding.tsv", "--search-fixture", f"{tmp}/search.tsv"]
        run = subprocess.run([binary, *fixtures], capture_output=True, text=True)
    if run.returncode != 0:
        return "FAILED: " + (run.stderr.strip() or run.stdout.strip())
    return (
        f"exact on {counts['encoding_positions']:,} positions / {counts['encoding_moves']:,} legal moves; "
        f"same PUCT move and value on {counts['search_positions']} positions"
    )


def require_full_sets() -> None:
    if not (FULL / "chessbench_av_10k.jsonl").exists():
        raise SystemExit("Run `python scripts/fetch_eval_sets.py` first.")


def without_near_duplicates() -> None:
    require_full_sets()
    audit = json.loads((SAMPLE / "near_duplicate_audit.json").read_text())
    indices = audit["sets"]["chessbench_av_10k"]["indices"]
    near = {i for kind in ("same_board", "color_flip", "one_ply_on") for i in indices[kind]}
    lines = (FULL / "chessbench_av_10k.jsonl").read_text().splitlines()
    engine = SalmonEngine.from_pretrained(str(CKPT), device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        for name, keep in (("with a near-duplicate", True), ("without", False)):
            path = Path(tmp) / "subset.jsonl"
            path.write_text("\n".join(line for i, line in enumerate(lines) if (i in near) == keep) + "\n")
            r = eval_chessbench_av(engine, str(path), batch_size=64)
            ci = wilson_interval(round(r["top1_acc"] * r["n_positions"]), r["n_positions"])
            print(
                f"{name}: n={r['n_positions']} top1={r['top1_acc']:.4f} (95% CI {ci[0]:.3f}-{ci[1]:.3f}) "
                f"top3={r['top3_acc']:.4f} regret={r['mean_wp_regret']:.5f} value_mae={r['value_mae']:.4f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="use all 10,000 positions and puzzles")
    parser.add_argument(
        "--without-near-duplicates",
        action="store_true",
        help="score only the positions with no near-duplicate in training (scripts/audit_leakage.py), then stop",
    )
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()

    if args.without_near_duplicates:
        without_near_duplicates()
        return

    print("Python <-> C++ parity:", parity := cpp_parity(), flush=True)

    published = json.loads((CKPT / "eval_10k.json").read_text())
    if args.full:
        require_full_sets()
        av_path, puzzle_path = FULL / "chessbench_av_10k.jsonl", FULL / "chessbench_puzzles_10k.json"
        av_expected = published["chessbench_av"]
    else:
        av_path, puzzle_path = SAMPLE / "chessbench_av_first1000.jsonl", SAMPLE / "puzzles_first400.json"
        av_expected = published["q_alpha_sweep"]["0.0"]  # published on these same 1,000 positions

    engine = SalmonEngine.from_pretrained(str(CKPT), device="cpu")
    report = Report()
    # The published runs used bfloat16 on a GPU. FP32 on a CPU flips a handful of near-tied moves.
    source = "published GPU run, same positions"
    av = eval_chessbench_av(engine, str(av_path), batch_size=64)
    n = av["n_positions"]
    print(f"ChessBench action values, one forward pass ({av['elapsed_sec']:.0f} s):")
    report.check("top1_acc", av["top1_acc"], av_expected["top1_acc"], 0.003, source, n)
    report.check("top3_acc", av["top3_acc"], av_expected["top3_acc"], 0.003, source, n)
    report.check("mean_wp_regret", av["mean_wp_regret"], av_expected["mean_wp_regret"], 0.0003, source)
    report.check("value_mae", av["value_mae"], av_expected["value_mae"], 0.0005, source)

    puzzles = eval_puzzles(engine, str(puzzle_path), batch_size=64)
    if args.full:
        expected, tolerance, source = published["puzzles_1pass"]["solve_rate"], 0.003, "published GPU run, same puzzles"
    else:
        reference = json.loads((SAMPLE / "expected.json").read_text())
        expected, tolerance, source = reference["puzzle_solve_rate_first400"], 0.005, "earlier CPU run, same puzzles"
    print(f"Lichess puzzles, one forward pass per move ({puzzles['elapsed_sec']:.0f} s):")
    report.check("solve_rate", puzzles["solve_rate"], expected, tolerance, source, puzzles["n_puzzles"])

    ok = all(r["ok"] for r in report.rows) and not parity.startswith("FAILED")
    seconds = time.time() - started
    print(f"{'PASS' if ok else 'FAIL'} in {seconds:.0f} s ({args.threads} threads, torch {torch.__version__})")
    if args.out:
        machine = {"platform": platform.platform(), "threads": args.threads, "torch": torch.__version__}
        result = {
            "ok": ok,
            "seconds": round(seconds, 1),
            "machine": machine,
            "cpp_parity": parity,
            "checks": report.rows,
            "chessbench_av": av,
            "puzzles_1pass": puzzles,
        }
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
