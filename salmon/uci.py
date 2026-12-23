"""Standard UCI chess engine interface for Salmon (PyTorch or ONNX Runtime backend).

Usage:
    python -m salmon.uci --ckpt checkpoints/v1.0-salmon --nodes 64
    python -m salmon.uci --ckpt checkpoints/v1.0-salmon --nodes 1 --rerank 6
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Optional

import chess

from .engine import SalmonEngine


def _wp_to_cp(wp: float) -> int:
    w = max(1e-5, min(1.0 - 1e-5, float(wp)))
    return int(round(math.log(w / (1.0 - w)) / 0.00368208))


class SalmonUCI:
    """UCI protocol adapter for SalmonEngine."""

    def __init__(
        self,
        ckpt_dir: str,
        device: Optional[str] = None,
        nodes: int = 64,
        rerank_top_k: int = 0,
        c_puct: float = 1.75,
        use_bf16: bool = True,
    ):
        self.ckpt_dir = ckpt_dir
        self.device = device
        self.nodes = nodes
        self.rerank_top_k = rerank_top_k
        self.c_puct = c_puct
        self.use_bf16 = use_bf16
        self.engine: Optional[SalmonEngine] = None
        self.board = chess.Board()

    def _ensure_loaded(self) -> SalmonEngine:
        if self.engine is None:
            self.engine = SalmonEngine.from_pretrained(
                self.ckpt_dir,
                device=self.device,
                use_bf16=self.use_bf16,
            )
        return self.engine

    def _handle_position(self, tokens: list[str]) -> None:
        idx = 1
        if idx < len(tokens) and tokens[idx] == "startpos":
            self.board = chess.Board()
            idx += 1
        elif idx < len(tokens) and tokens[idx] == "fen":
            idx += 1
            fen_parts = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            self.board = chess.Board(" ".join(fen_parts))

        if idx < len(tokens) and tokens[idx] == "moves":
            for uci in tokens[idx + 1 :]:
                self.board.push_uci(uci)

    def _handle_go(self, tokens: list[str]) -> None:
        if not any(self.board.legal_moves):
            print("bestmove 0000", flush=True)
            return
        eng = self._ensure_loaded()
        nodes = self.nodes
        rerank = self.rerank_top_k
        i = 1
        movetime_ms = None
        wtime_ms = None
        btime_ms = None
        winc_ms = 0
        binc_ms = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "nodes" and i + 1 < len(tokens):
                nodes = max(1, int(tokens[i + 1]))
                if nodes > 1:
                    rerank = 0
                i += 2
            elif tok == "movetime" and i + 1 < len(tokens):
                movetime_ms = int(tokens[i + 1])
                i += 2
            elif tok == "wtime" and i + 1 < len(tokens):
                wtime_ms = int(tokens[i + 1])
                i += 2
            elif tok == "btime" and i + 1 < len(tokens):
                btime_ms = int(tokens[i + 1])
                i += 2
            elif tok == "winc" and i + 1 < len(tokens):
                winc_ms = int(tokens[i + 1])
                i += 2
            elif tok == "binc" and i + 1 < len(tokens):
                binc_ms = int(tokens[i + 1])
                i += 2
            else:
                i += 1

        # Simple clock-to-node heuristic when clock is given without explicit node count
        if movetime_ms is None and (wtime_ms is not None or btime_ms is not None):
            rem = wtime_ms if self.board.turn == chess.WHITE else btime_ms
            inc = winc_ms if self.board.turn == chess.WHITE else binc_ms
            if rem is not None:
                budget_ms = max(20.0, rem / 30.0 + 0.7 * inc)
                if budget_ms < 60.0:
                    nodes = 1
                    rerank = 6
                elif budget_ms < 250.0:
                    nodes = min(max(nodes, 64), 128)

        t0 = time.time()
        pred = eng.predict_move(
            self.board,
            search_nodes=nodes,
            rerank_top_k=rerank,
            c_puct=self.c_puct,
        )
        dt = max(time.time() - t0, 1e-4)
        cp = _wp_to_cp(pred.win_prob)
        nps = int(pred.nodes / dt)
        w, d, l = pred.wdl
        print(
            f"info depth 1 nodes {pred.nodes} nps {nps} time {int(dt*1000)} "
            f"score cp {cp} wdl {int(w*1000)} {int(d*1000)} {int(l*1000)} pv {pred.move.uci()}",
            flush=True,
        )
        print(f"bestmove {pred.move.uci()}", flush=True)

    def _handle_setoption(self, line: str) -> None:
        parts = line.split()
        try:
            name_idx = parts.index("name") + 1
            val_idx = parts.index("value")
        except ValueError:
            return
        opt_name = " ".join(parts[name_idx:val_idx]).strip().lower()
        opt_val = " ".join(parts[val_idx + 1 :]).strip()
        if opt_name == "nodes":
            self.nodes = max(1, int(opt_val))
        elif opt_name == "reranktopk":
            self.rerank_top_k = max(0, int(opt_val))
        elif opt_name == "cpuct":
            self.c_puct = float(opt_val) / 100.0 if float(opt_val) > 20.0 else float(opt_val)

    def run(self) -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            cmd = tokens[0]
            if cmd == "uci":
                print("id name Salmon v1.0 (67.5M Chessformer)", flush=True)
                print("id author Safwan Ali & Qualia", flush=True)
                print(f"option name Nodes type spin default {self.nodes} min 1 max 100000", flush=True)
                print(f"option name RerankTopK type spin default {self.rerank_top_k} min 0 max 32", flush=True)
                print(f"option name CPuct type string default {self.c_puct}", flush=True)
                print("uciok", flush=True)
            elif cmd == "isready":
                self._ensure_loaded()
                print("readyok", flush=True)
            elif cmd == "setoption":
                self._handle_setoption(line)
            elif cmd == "ucinewgame":
                self.board = chess.Board()
            elif cmd == "position":
                self._handle_position(tokens)
            elif cmd == "go":
                self._handle_go(tokens)
            elif cmd == "stop":
                pass
            elif cmd == "quit":
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Salmon UCI Chess Engine (Python)")
    parser.add_argument("--ckpt", default="checkpoints/v1.0-salmon")
    parser.add_argument("--device", default=None)
    parser.add_argument("--nodes", type=int, default=64)
    parser.add_argument("--rerank", type=int, default=0)
    parser.add_argument("--cpuct", type=float, default=1.75)
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()
    SalmonUCI(
        ckpt_dir=args.ckpt,
        device=args.device,
        nodes=args.nodes,
        rerank_top_k=args.rerank,
        c_puct=args.cpuct,
        use_bf16=not args.no_bf16,
    ).run()


if __name__ == "__main__":
    main()
