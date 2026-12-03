"""Comprehensive unit and end-to-end smoke tests for Salmon."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmon.checkpoint import load_checkpoint, save_checkpoint
from salmon.data import RECORD_DTYPE, PackedShardPool, records_to_batch_tensors
from salmon.encoding import (
    NUM_MOVES,
    cp_mate_to_win_prob,
    decode_move,
    encode_board_compact,
    encode_fen_fast,
    encode_move,
    encode_move_uci,
    legal_move_mask,
    pack_squares_nibbles,
    stockfish_wdl_from_cp_mate,
    unpack_squares_nibbles,
)
from salmon.engine import SalmonEngine
from salmon.eval import eval_chessbench_av, eval_puzzles, eval_stockfish_match
from salmon.losses import LossWeights, compute_salmon_loss, hl_gauss_targets
from salmon.model import SalmonConfig, SalmonModel


def test_encoding_and_move_roundtrip() -> None:
    rng = np.random.default_rng(7)
    test_fens = [
        chess.STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # Kiwipete
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",  # Kiwipete Black
        "8/P6k/8/8/8/8/6p1/K7 w - - 0 1",  # White promotion
        "8/P6k/8/8/8/8/6p1/K7 b - - 0 1",  # Black promotion (underpromotions!)
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",  # En passant White
        "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",  # En passant Black
        "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - - 0 40",
    ]

    # Add 200 random legal positions played out from startpos
    for _ in range(15):
        b = chess.Board()
        for _ in range(25):
            if b.is_game_over():
                break
            test_fens.append(b.fen())
            moves = list(b.legal_moves)
            b.push(moves[int(rng.integers(0, len(moves)))])

    total_moves_checked = 0
    for fen in test_fens:
        b = chess.Board(fen)
        sq1, m1, ep1 = encode_board_compact(b)
        sq2, m2, ep2, is_b = encode_fen_fast(fen)
        assert is_b == (b.turn == chess.BLACK)
        assert np.array_equal(sq1, sq2), f"Square mismatch for {fen}"
        assert m1 == m2, f"Meta mismatch for {fen}: {m1} vs {m2}"
        assert ep1 == ep2, f"EP mismatch for {fen}: {ep1} vs {ep2}"

        # Verify nibble packing roundtrip
        nib = pack_squares_nibbles(sq1)
        assert nib.shape == (32,)
        assert np.array_equal(unpack_squares_nibbles(nib), sq1)

        # Verify EVERY legal move roundtrips identically (including promotions & castling)
        mask = legal_move_mask(b)
        legal_list = list(b.legal_moves)
        assert mask.sum() == len(legal_list), f"Mask count mismatch for {fen}"
        for mv in legal_list:
            idx1 = encode_move(mv, is_b)
            idx2 = encode_move_uci(mv.uci(), is_b)
            assert idx1 == idx2, f"UCI vs Move idx mismatch: {mv.uci()}"
            assert 0 <= idx1 < NUM_MOVES
            assert mask[idx1]
            decoded = decode_move(idx1, is_b)
            assert decoded == mv, f"Move roundtrip failed: {mv} -> {idx1} -> {decoded}"
            total_moves_checked += 1

    # Verify cp/mate -> win_prob sign convention (White POV input -> STM output)
    assert cp_mate_to_win_prob(300, None, is_black_to_move=False) > 0.7
    assert cp_mate_to_win_prob(300, None, is_black_to_move=True) < 0.3
    assert cp_mate_to_win_prob(None, -3, is_black_to_move=True) > 0.99  # Black delivers mate in 3!
    assert cp_mate_to_win_prob(None, 3, is_black_to_move=True) < 0.01   # White mates Black in 3!
    w, d, l = stockfish_wdl_from_cp_mate(0, None, False)
    assert abs((w + d + l) - 1.0) < 1e-6 and d > 0.5
    print(f"[PASS] test_encoding_and_move_roundtrip ({len(test_fens)} boards, {total_moves_checked} moves)")


def test_model_forward_backward_and_sharded_checkpoint() -> None:
    cfg = SalmonConfig(
        d_model=128,
        n_layers=3,
        n_heads=4,
        d_ff=256,
        d_policy=32,
        d_q=32,
        d_pv_aux=16,
        smolgen_compress=16,
        smolgen_hidden=64,
        smolgen_gen=64,
        use_smolgen=True,
        use_ma_gating=True,
        use_q_head=True,
        use_pv_heads=True,
        version="test-smoke",
    )
    model = SalmonModel(cfg)
    n_params = model.num_parameters()
    assert n_params > 100_000

    # Construct synthetic valid packed records (half evals, half puzzles)
    recs = np.zeros(8, dtype=RECORD_DTYPE)
    b = chess.Board()
    sq, meta, ep = encode_board_compact(b)
    nib = pack_squares_nibbles(sq)
    for i in range(8):
        recs[i]["board_nibbles"] = nib
        recs[i]["meta"] = meta | (32 if i >= 4 else 0)
        recs[i]["ep_sq"] = ep
        recs[i]["depth"] = 30
        recs[i]["num_multipv"] = 3 if i < 4 else 1
        recs[i]["alt_moves"] = np.array([10, 20, 30, 65535, 65535], dtype=np.uint16)
        recs[i]["alt_wps"] = np.array([0.55, 0.52, 0.48, 0.0, 0.0], dtype=np.float16)
        recs[i]["pv_move2"] = 15
        recs[i]["pv_move3"] = 25
        recs[i]["wdl_u8"] = np.array([80, 140, 35], dtype=np.uint8)

    batch = records_to_batch_tensors(recs, device=torch.device("cpu"))
    out = model(batch["squares"], batch["meta"], batch["ep_sq"], return_aux=True)
    assert out["policy_logits"].shape == (8, NUM_MOVES)
    assert out["q_logits"].shape == (8, NUM_MOVES)
    assert out["value_bins"].shape == (8, 128)
    assert out["wdl_logits"].shape == (8, 3)
    assert out["pv2_logits"].shape == (8, NUM_MOVES)
    assert out["pv3_logits"].shape == (8, NUM_MOVES)

    # HL-Gauss check
    hl = hl_gauss_targets(torch.tensor([0.0, 0.5, 1.0]), num_bins=128)
    assert torch.allclose(hl.sum(dim=-1), torch.ones(3), atol=1e-5)

    loss, metrics = compute_salmon_loss(out, batch, LossWeights())
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"

    # Verify sharded safetensors save + reload (force multi-shard with tiny max_shard_mb=1.0)
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        info = save_checkpoint(model, tmp, metrics={"test": 1.0}, dtype=torch.float32, max_shard_mb=1.0)
        assert len(info["files"]) >= 2, f"Expected multi-shard save, got {info['files']}"
        reloaded = load_checkpoint(tmp, device="cpu", dtype=torch.float32)
        with torch.inference_mode():
            out1 = model(batch["squares"], batch["meta"], batch["ep_sq"], return_aux=False)
            out2 = reloaded(batch["squares"], batch["meta"], batch["ep_sq"], return_aux=False)
            for k in ("policy_logits", "q_logits", "win_prob"):
                assert torch.allclose(out1[k], out2[k], atol=1e-5), f"Mismatch on {k} after sharded reload"

    print(f"[PASS] test_model_forward_backward_and_sharded_checkpoint ({n_params:,} params, {len(info['files'])} shards)")


def test_engine_puct_and_eval_harness() -> None:
    cfg = SalmonConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_policy=16, d_q=16, smolgen_compress=8, smolgen_hidden=32, smolgen_gen=32)
    model = SalmonModel(cfg)
    eng = SalmonEngine(model, device="cpu", use_bf16=False, q_fusion_alpha=0.25)

    # 1-pass and PUCT search
    b = chess.Board()
    p1 = eng.predict_move(b, search_nodes=1)
    assert p1.move in b.legal_moves
    p16 = eng.predict_move(b, search_nodes=16)
    assert p16.move in b.legal_moves and p16.nodes == 16

    # Smoke eval against locked benchmarks if present
    av_path = Path("benchmarks/eval_sets/chessbench_av_2k.jsonl")
    pz_path = Path("benchmarks/eval_sets/chessbench_puzzles_2k.json")
    op_path = Path("benchmarks/eval_sets/match_openings_60.json")
    sf_path = Path("benchmarks/stockfish/stockfish/stockfish-linux-x86-64-universal")
    if av_path.exists() and pz_path.exists():
        av_res = eval_chessbench_av(eng, str(av_path), batch_size=16, max_positions=20)
        assert av_res["n_positions"] == 20
        pz_res = eval_puzzles(eng, str(pz_path), batch_size=16, max_puzzles=20)
        assert pz_res["n_puzzles"] == 20
        print(f"[PASS] Eval harness smoke: AV top1={av_res['top1_acc']:.3f}, Puzzles Elo={pz_res['puzzle_elo']:.0f}")
    if sf_path.exists() and op_path.exists():
        match_res = eval_stockfish_match(
            eng, str(sf_path), str(op_path), sf_elo=1320, sf_movetime=0.01, n_openings=1, search_nodes=1, max_plies=40
        )
        assert match_res["games"] == 2
        print(f"[PASS] Stockfish 19 match smoke: {match_res['wins']}W-{match_res['draws']}D-{match_res['losses']}L")


if __name__ == "__main__":
    test_encoding_and_move_roundtrip()
    test_model_forward_backward_and_sharded_checkpoint()
    test_engine_puct_and_eval_harness()
    print("ALL SALMON TESTS PASSED!")
