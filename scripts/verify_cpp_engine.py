"""Compare the C++ UCI engine with the Python engine on the real v1.0 weights, on a CPU.

Exports the checkpoint to ONNX, builds salmon-uci against the ONNX Runtime library inside the installed
`onnxruntime` wheel (plus its public headers from GitHub), then asks both engines for a move over UCI.

    pip install onnx onnxruntime
    python scripts/verify_cpp_engine.py --positions 20
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_parity_fixture import playout_boards  # noqa: E402

from salmon.engine import SalmonEngine  # noqa: E402
from salmon.uci import _wp_to_cp  # noqa: E402

CKPT = ROOT / "checkpoints/v1.0-salmon"
WORK = ROOT / "benchmarks/cpp_engine"
HEADERS = ("c_api", "cxx_api", "cxx_inline", "float16", "ep_c_api", "ep_device_ep_metadata_keys", "error_code")
HEADER_URL = "https://raw.githubusercontent.com/microsoft/onnxruntime/v{}/include/onnxruntime/core/session/{}"
MODES = {"1-pass": (1, 0), "rerank-6": (1, 6), "PUCT-64": (64, 0)}  # name: (nodes, rerank_top_k)


def build_engine() -> tuple[Path, Path]:
    import onnxruntime

    include, lib = WORK / "ort/include", WORK / "ort/lib"
    include.mkdir(parents=True, exist_ok=True)
    lib.mkdir(parents=True, exist_ok=True)
    for header in HEADERS:
        name = f"onnxruntime_{header}.h"
        if not (include / name).exists():
            try:
                urllib.request.urlretrieve(HEADER_URL.format(onnxruntime.__version__, name), include / name)
            except urllib.error.HTTPError as err:
                if err.code != 404:  # older releases have fewer headers
                    raise
    shared = next((Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so.*"))
    for name in ("libonnxruntime.so", "libonnxruntime.so.1"):
        (lib / name).unlink(missing_ok=True)
        (lib / name).symlink_to(shared)

    model, binary = WORK / "salmon_v1.onnx", WORK / "salmon-uci"
    if not model.exists():
        subprocess.run([sys.executable, ROOT / "scripts/export_onnx.py", "--out", model], check=True)
    flags = ["-std=c++17", "-O2", "-pthread", "-DSALMON_ENABLE_ORT", f"-I{include}", "-Isrc", "-Ithird_party"]
    link = [f"-L{lib}", "-lonnxruntime", f"-Wl,-rpath,{lib}"]
    subprocess.run(["g++", *flags, "src/main.cpp", "-o", binary, *link], check=True, cwd=ROOT / "cpp")
    return binary, model


class Uci:
    def __init__(self, binary: Path, model: Path, threads: int) -> None:
        command = [binary, "--onnx", model, "--cpu", "--threads", str(threads)]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(self, *lines: str) -> None:
        self.proc.stdin.write("\n".join(lines) + "\n")
        self.proc.stdin.flush()

    def search(self, start: str, moves: str, nodes: int, rerank: int) -> tuple[str, int]:
        self.send("ucinewgame", f"setoption name RerankTopK value {rerank}")
        self.send(f"position fen {start}" + (f" moves {moves}" if moves else ""), f"go nodes {nodes}")
        cp = 0
        for line in self.proc.stdout:
            tokens = line.split()
            if "cp" in tokens:
                cp = int(tokens[tokens.index("cp") + 1])
            if tokens and tokens[0] == "bestmove":
                return tokens[1], cp
        raise RuntimeError("salmon-uci exited")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=int, default=20)
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    binary, model = build_engine()
    uci = Uci(binary, model, args.threads)
    engine = SalmonEngine.from_pretrained(str(CKPT), device="cpu")
    candidates = [(s, b) for s, b in playout_boards(40, 40, seed=11) if b.legal_moves.count() > 1]
    chosen = random.Random(11).sample(candidates, args.positions)

    summary = {}
    for mode, (nodes, rerank) in MODES.items():
        rows = []
        for start, board in chosen:
            moves = " ".join(m.uci() for m in board.move_stack)
            cpp_move, cpp_cp = uci.search(start, moves, nodes, rerank)
            pred = engine.predict_move(board, search_nodes=nodes, rerank_top_k=rerank)
            rows.append({
                "fen": board.fen(),
                "cpp": [cpp_move, cpp_cp],
                "python": [pred.move.uci(), _wp_to_cp(pred.win_prob)],
            })
        same = sum(r["cpp"][0] == r["python"][0] for r in rows)
        cp_diff = max(abs(r["cpp"][1] - r["python"][1]) for r in rows)
        summary[mode] = {"same_move": same, "positions": len(rows), "max_abs_cp_diff": cp_diff, "rows": rows}
        print(f"{mode:<9} same move {same}/{len(rows)}, largest score difference {cp_diff} cp", flush=True)
    uci.send("quit")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if all(m["same_move"] == m["positions"] for m in summary.values()) else 1)


if __name__ == "__main__":
    main()
