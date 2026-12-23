"""Regression tests for encoding, draw rules and search. No checkpoint or GPU needed."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_parity_fixture import HashNetEngine, playout_boards, write_fixtures  # noqa: E402

from salmon.encoding import (  # noqa: E402
    IDX_TO_MOVE,
    NUM_MOVES,
    encode_board_compact,
    encode_fen_fast,
    encode_move,
    legal_move_mask,
)
from salmon.engine import _PUCTNode  # noqa: E402
from salmon.uci import SalmonUCI  # noqa: E402

CPP_SOURCES = ["-Isrc", "-Ithird_party", "tests/test_cpp_parity.cpp"]


class FixedEngine(HashNetEngine):
    """Hash engine with a chosen value function and optional chosen policy."""

    def __init__(self, value, policy=None):
        super().__init__()
        self.value = value
        self.policy = policy

    def evaluate_batch(self, boards):
        policy, q, _, wdl = super().evaluate_batch(boards)
        if self.policy is not None:
            policy = np.zeros_like(policy)
            for i, b in enumerate(boards):
                for uci, logit in self.policy.items():
                    move = chess.Move.from_uci(uci)
                    if move in b.legal_moves:
                        policy[i, encode_move(move, b.turn == chess.BLACK)] = logit
        return policy, q, np.array([self.value(b) for b in boards], dtype=np.float32), wdl


def test_vocabulary_is_unique_and_covers_playouts():
    assert len(IDX_TO_MOVE) == len(set(IDX_TO_MOVE)) == NUM_MOVES == 1880
    for _, board in playout_boards(n_games=30, plies=80, seed=3):
        assert legal_move_mask(board).sum() == board.legal_moves.count()


def test_live_board_encodes_like_its_fen():
    """A played-out board and the same position read from FEN must give the network the same input."""
    board = chess.Board()
    board.push_uci("e2e4")
    assert board.ep_square == chess.E3 and not board.has_legal_en_passant()
    assert encode_board_compact(board)[2] == 255

    for _, board in playout_boards(n_games=30, plies=60, seed=5):
        squares, meta, ep = encode_board_compact(board)
        squares_fen, meta_fen, ep_fen, _ = encode_fen_fast(board.fen())
        assert np.array_equal(squares, squares_fen) and (meta, ep) == (meta_fen, ep_fen), board.fen()


def test_color_flip_changes_only_the_was_black_bit():
    for _, board in playout_boards(n_games=20, plies=60, seed=9):
        squares, meta, ep = encode_board_compact(board)
        squares_m, meta_m, ep_m = encode_board_compact(board.mirror())
        assert np.array_equal(squares, squares_m) and ep == ep_m and meta ^ meta_m == 16


@pytest.mark.parametrize(
    "fen",
    [
        "7k/8/8/8/8/8/R7/K7 w - - 99 80",  # any rook or king move completes the fifty-move count
        "7k/8/8/8/8/8/R7/K7 w - - 100 80",
        "7k/8/8/8/8/8/N7/K7 w - - 0 1",  # insufficient material
    ],
)
def test_search_returns_a_legal_move_when_a_draw_is_available(fen):
    board = chess.Board(fen)
    assert HashNetEngine().predict_move(board, search_nodes=64).move in board.legal_moves


def test_fifty_move_claim_does_not_hide_a_win():
    """At a clock of 99 the side to move may claim a draw, but it may also just win."""
    board = chess.Board("7k/8/5K2/8/8/8/6Q1/8 w - - 99 80")
    engine = HashNetEngine()
    assert engine._terminal_value_stm(board) is None
    board.push_uci("g2g7")
    assert engine._terminal_value_stm(board) == 0.0  # checkmate outranks the fifty-move rule
    board.pop()
    board.push_uci("g2g3")
    assert engine._terminal_value_stm(board) == 0.5


def test_repetition_is_seen_inside_the_tree():
    """Black is losing everywhere except by completing the threefold with Ng8."""
    board = chess.Board()
    for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():
        board.push_uci(uci)
    engine = FixedEngine(value=lambda b: 0.95 if b.turn == chess.WHITE else 0.05)
    pred = engine.predict_move(board, search_nodes=200)
    assert pred.move.uci() == "f6g8" and pred.win_prob == pytest.approx(0.5)


def test_backup_sign_prefers_the_move_that_is_bad_for_the_opponent():
    def value(b):  # good for White after 1.e4, at any depth; bad otherwise
        white = 0.9 if b.piece_at(chess.E4) else 0.1
        return white if b.turn == chess.WHITE else 1.0 - white

    pred = FixedEngine(value, policy={}).predict_move(chess.Board(), search_nodes=400)
    assert pred.move.uci() == "e2e4" and pred.win_prob == pytest.approx(0.9, abs=0.02)


def _search_and_capture_nodes(monkeypatch, engine, board, nodes):
    created = []

    class Node(_PUCTNode):
        __slots__ = ()

        def __init__(self, prior=0.0):
            super().__init__(prior)
            created.append(self)

    monkeypatch.setattr("salmon.engine._PUCTNode", Node)
    engine.predict_move(board, search_nodes=nodes)
    return created


def test_tree_invariants(monkeypatch):
    """Virtual loss is fully undone, priors are normalized and visits add up."""
    for seed, nodes in ((1, 64), (2, 400)):
        _, board = playout_boards(n_games=8, plies=30, seed=seed)[-1]
        tree = _search_and_capture_nodes(monkeypatch, HashNetEngine(), board, nodes)
        assert tree[0].visits == nodes
        for node in tree:
            assert -1e-9 <= node.value_sum <= node.visits + 1e-9
            if node.children:
                assert sum(c.prior for c in node.children.values()) == pytest.approx(1.0, abs=1e-3)
                child_visits = sum(c.visits for c in node.children.values())
                assert 0 <= node.visits - child_visits
                # Only leaf evaluations stop at a node: one, plus collisions within a batch (at most 8).
                assert node.visits - child_visits <= 8


def test_transposition_reuses_real_priors(monkeypatch):
    """A node evaluated twice in one batch used to overwrite its cached priors with an empty map."""
    # One pawn each and few moves, so transpositions and in-batch collisions are common.
    board = chess.Board("8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1")
    tree = _search_and_capture_nodes(monkeypatch, HashNetEngine(), board, 600)
    sums = [sum(c.prior for c in n.children.values()) for n in tree if n.children]
    assert len(sums) > 50
    assert min(sums) == pytest.approx(1.0, abs=1e-3)


def test_rerank_plays_mate_over_a_likelier_winning_move():
    board = chess.Board("7k/8/5K2/8/8/8/6Q1/8 w - - 0 1")
    # Qg7# has a low prior; the favourite g2g5 is also evaluated as almost completely won.
    engine = FixedEngine(value=lambda b: 0.001, policy={"g2g5": 9.0, "g2g7": 4.0})
    pred = engine.predict_move(board, search_nodes=1, rerank_top_k=6)
    assert pred.move.uci() == "g2g7" and pred.win_prob == 1.0


def test_finished_game():
    mated = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    with pytest.raises(ValueError, match="No legal moves"):
        HashNetEngine().predict_move(mated, search_nodes=64)
    uci = SalmonUCI("unused")
    uci.board = mated
    out = io.StringIO()
    with redirect_stdout(out):
        uci._handle_go(["go"])
    assert out.getvalue() == "bestmove 0000\n"


def test_shard_shuffle_is_stable_across_processes(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("zstandard")
    fens = [" ".join(b.fen().split()[:4]) for _, b in playout_boards(n_games=4, plies=30, seed=2)]
    fens = list(dict.fromkeys(fens))
    lines = [next(iter(chess.Board(f + " 0 1").legal_moves)).uci() for f in fens]
    n = len(fens)
    columns = {"fen": fens, "line": lines, "depth": [30] * n, "knodes": [1] * n, "cp": [0] * n}
    pq.write_table(pa.table({**columns, "mate": pa.array([None] * n, pa.int64())}), tmp_path / "s.parquet")
    code = (
        "import sys; from salmon.data import pack_lichess_parquet_shard as p; "
        "p(sys.argv[1], sys.argv[2], set(), min_depth=1)"
    )
    outputs = []
    for seed in ("1", "2"):
        out = tmp_path / f"{seed}.bin"
        env = {**os.environ, "PYTHONHASHSEED": seed}
        subprocess.run([sys.executable, "-c", code, tmp_path / "s.parquet", out], check=True, cwd=ROOT, env=env)
        outputs.append(out.read_bytes())
    assert len(outputs[0]) == 64 * n and outputs[0] == outputs[1]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_cpp_engine_matches_python(tmp_path):
    """Build the C++ tests and compare encodings, move indices and PUCT results with Python."""
    write_fixtures(tmp_path)
    binary = tmp_path / "test_cpp_parity"
    build = ["g++", "-std=c++17", "-O1", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-unused-parameter", "-pthread"]
    subprocess.run([*build, *CPP_SOURCES, "-o", str(binary)], check=True, cwd=ROOT / "cpp")
    fixtures = ["--fixture", tmp_path / "encoding.tsv", "--search-fixture", tmp_path / "search.tsv"]
    run = subprocess.run([binary, *fixtures], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
