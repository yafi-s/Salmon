# C++17 UCI Migration, ONNX/TensorRT Export, and Engine Improvements

This document details the zero-retraining migration of **Salmon v1.0** (`67.5M` Chessformer) from its Python PyTorch research harness (`salmon/engine.py`) into a standalone **C++17 UCI + GPU-batched PUCT engine** (`cpp/salmon-uci`), the concrete algorithmic and systems improvements introduced in the migration, the exact verification methodology, and expected performance on consumer GPUs such as an **NVIDIA RTX 3070 (8 GB)**.

---

## 1. Motivation: Zero-Retraining Inference Acceleration

Salmon `v1.0` reaches **2519** in a single forward pass, **2750** with a single batched 1-ply top-6 value rerank, and **2819** with 64-node PUCT search on Stockfish 19's nominal `UCI_Elo` scale at 50 ms per move ([what that scale does and does not mean](../README.md#games-against-strength-limited-stockfish-19)). However, in the Python reference engine (`salmon/engine.py`), per-node overhead is dominated by Python rather than GPU compute:
- `python-chess` legal move generation, `Board.copy()`, and FEN string formatting bottleneck CPU throughput to ~400–600 nodes/sec even on an H100.
- The Python engine rebuilds the search tree from scratch on every move and does not speak the standard **UCI protocol** required by chess GUIs (`BanksiaGUI`, `Arena`, `En Croissant`) or tournament runners (`cutechess-cli`).

Because all chess knowledge resides in the trained `v1.0-salmon` weights (**128.7 MB** in FP16/BF16), moving inference and tree search to **C++17 + ONNX Runtime / TensorRT** requires **zero retraining** and preserves exact numerical equivalence while unlocking an estimated **~10×–50× search speedup** on GPU. Any future retrained checkpoint drops into the exact same binary via one 10-second ONNX export.

---

## 2. TensorRT-Safe ONNX Export (`scripts/export_onnx.py`)

Exporting a modern PyTorch Transformer directly to TensorRT often hits unsupported ops (`BitwiseAnd` on `int64`, `OneHot`, or opset-23 fused SDPA). `SalmonOnnxWrapper` eliminates all of them while staying mathematically identical to `SalmonModel`:

1. **Zero Dead Weights / Dead FLOPs**: Drops the training-only 2-ply/3-ply PV lookahead heads (`pv2_head`, `pv3_head`) and unused `q_head` (`alpha = 0.0` won all `v1.0` sweeps), leaving only `policy_logits[B, 1880]`, `win_prob[B]`, and `wdl_probs[B, 3]`.
2. **Pre-Unpacked TensorRT-Native Inputs**:
   - `squares: int32 [B, 64]` — canonical piece IDs `0..12`, embedded via `F.embedding(squares, eye(13))` (emits a standard `Gather` instead of `OneHot`).
   - `meta_bits: float32 [B, 5]` — `[us_K, us_Q, them_K, them_Q, was_black]` computed in C++ in nanoseconds (eliminates `BitwiseAnd` on `int64`).
   - `ep_plane: float32 [B, 64, 1]` — `1.0` at the canonical en-passant square, `0.0` elsewhere.
3. **Explicit Universal Attention (`MatMul + Add + Softmax + MatMul`)**: Replaces `F.scaled_dot_product_attention` with standard opset-17 matrix ops so TensorRT 8/9/10 and ONNX Runtime CUDA automatically fuse attention in FP16/INT8 across all GPUs.
4. **FP32 Output Stability**: Keeps final `policy_logits`, `win_prob`, and `wdl_probs` in `float32` for clean PUCT accumulation.

### Verified PyTorch ↔ ONNX Numerical Parity (`v1.0-salmon`, 67.5M)
Measured across 6 diverse positions (starting position, White/Black Kiwipete, en passant, promotions, tactical middlegame):

| Output Tensor | Max Absolute Difference (ONNX vs. PyTorch FP32) |
| --- | ---: |
| `win_prob` (`[B]`) | **`0.000000`** |
| `wdl_probs` (`[B, 3]`) | **`0.000000`** |
| `policy_logits` (`[B, 1880]`) | **`0.000011`** |

---

## 3. Concrete Improvements Over the Python Engine

| Dimension | Python Reference (`salmon/engine.py`) | C++17 UCI Engine (`cpp/src/`) | Practical Impact |
| --- | --- | --- | --- |
| **Move Generation** | `python-chess` (~20k moves/sec, heap objects per move) | Vendored MIT [`Disservin/chess-library`](https://github.com/Disservin/chess-library) bitboards (>50M moves/sec, stack `Movelist`) | Eliminates CPU bottleneck during tree traversal and expansion |
| **Board & Move Encoding** | Python dict/loop + `numpy` tensor copies | Flat C++ O(1) `lookup[64][64][5]` table & bitboard `occ.pop()` direct buffer fill (`encoding.hpp`) | Zero intermediate allocations per leaf batch |
| **Transposition Cache** | Python `dict` keyed by 4-field FEN string (max `8,192` entries) | `std::unordered_map<uint64_t, CachedEval>` keyed by native 64-bit Zobrist `board.hash()` (max `131,072` entries) | 16× larger cache, zero string formatting, faster transposition hits |
| **Subtree Reuse** | Rebuilds PUCT tree from scratch every move | `advance_root_by_moves` carries explored subtree across consecutive game moves (`ReuseTree` UCI option) | Fewer new evaluations per move. Inherited visits count toward `Nodes`, so the budget is the tree size at the root, not new work |
| **WDL Contempt** | 3-way WDL head predicted but unused during PUCT | `Contempt` UCI spin option (`-30..+30`) computes `w + (0.5 - contempt) * d` from the root side's point of view, on Salmon's WDL head and on rule draws | Prevents premature draw repetitions against weaker opponents or encourages solidity against stronger ones |
| **GPU Inference Backends** | PyTorch eager/compiled Python dispatch | Dual compiled backends (`backend.hpp`): **ONNX Runtime C++** (CUDA EP / TensorRT FP16 EP / CPU) + **Native TensorRT C++** (`enqueueV3` with persistent device buffers) | Full GPU batch saturation (`BatchSize=16..32`), minimal host-to-device launch latency |
| **Search & Protocol** | Synchronous Python API only (plus new `salmon/uci.py`) | Full asynchronous **UCI protocol** (`main.cpp`) with dedicated search thread, non-blocking `stop`, `wtime/btime/winc/binc/movestogo/movetime/nodes/infinite` clock management, live `info depth/nodes/nps/score cp/wdl/pv` | Plug-and-play in `cutechess-cli`, `BanksiaGUI`, `Arena`, `En Croissant`, and Lichess bots |
| **1-Ply Top-K Rerank** | Supported via Python loop | Native C++ batched `run_single_or_rerank` (`Nodes=1, RerankTopK=6`) | ~3–5 ms/move at **2750 SF19 Elo** on RTX 3070 |

---

## 4. Real Edge-Case Bugs Caught & Resolved During Migration

Strict end-to-end compilation and live differential testing caught five concrete issues before release:

1. **Internal Castling Move Representation in `chess.hpp`**: `Disservin/chess-library` stores standard castling moves internally as king-captures-rook (`e1h1`, `e1a1`) rather than king-destination (`e1g1`, `e1c1`). `salmon::encode_move` explicitly checks `mv.typeOf() == chess::Move::CASTLING` and maps the destination file to `FILE_G` or `FILE_C` before applying the canonical `sq ^ 56` Black flip.
2. **GCC 12.2 `-std=c++20` Internal Compiler Error**: Compiling `chess.hpp`'s templated `setFenCommon` lambda under GCC 12.2 with `-std=c++20` triggered a GCC compiler ICE (`tsubst_copy`). Switching `CMakeLists.txt` and `Makefile` to `-std=c++17` compiled cleanly with zero warnings across GCC, Clang, and MSVC without sacrificing any language features.
3. **UCI `go nodes 1` Overwriting `RerankTopK`**: Initially, `go nodes 1` unconditionally zeroed `rerank_top_k`, preventing GUIs from combining `setoption name RerankTopK value 6` with `go nodes 1`. Both `cpp/src/main.cpp` and `salmon/uci.py` now clear `rerank_top_k` only when `nodes > 1`.
4. **Uncapturable En-Passant Target Squares**: Live differential testing caught a 6 cp difference (`+136 cp` vs `+130 cp`) on a Sicilian FEN carrying pseudo-legal `c6` with no adjacent White pawn. `chess.hpp` automatically strips uncapturable en-passant squares—matching Lichess's normalized training FEN convention and `python-chess`'s `board.fen()` UCI wire format.
5. **ONNX Runtime C++ SDK Distribution**: Microsoft's official signed C++ headers and CUDA/TensorRT shared libraries are reliably distributed via NuGet (`Microsoft.ML.OnnxRuntime.Gpu.Linux` / `Microsoft.ML.OnnxRuntime.Gpu.Windows`), requiring only a `libonnxruntime.so.1 -> libonnxruntime.so` SONAME symlink on Linux. Documented as copy-paste commands in `cpp/README.md`.

---

## 5. End-to-End Verification Results

Every layer of the migration was compiled and verified live against the real **67.5M `v1.0-salmon`** checkpoint:

1. **Encoding & Move-Table Parity (`cpp/tests/test_cpp_parity.cpp`)**:
   - Reproducible check, no weights needed: `scripts/make_parity_fixture.py` writes 3,535 positions (96,461 legal moves) and 60 searches with a hash in place of the network. `pytest` builds the C++ test and requires exact encodings, the same best move and the same value.
   - Original check: tested against a fixture dumped by Python `salmon/encoding.py` covering **309 real ChessBench + edge-case positions** (Kiwipete, White/Black castling, White/Black en passant, all Q/R/B/N promotions) and **8,971 legal moves**.
   - Result: **100.000% bit-exact match** across every `squares[64]`, `meta_bits[5]`, `ep_plane[64]`, and canonical move index.
2. **Search Unit Tests**:
   - Verified instant Mate-in-1 root shortcut (`h5f7`, `win_prob=1.0`), 1-ply top-6 value reranking, PUCT-64 expansion/backprop, and `advance_root_by_moves` subtree reuse.
3. **Live 67.5M `v1.0-salmon` C++ UCI vs. PyTorch Differential Test (via `python-chess` `SimpleEngine.popen_uci`)**:

| Position | PyTorch 1-Pass | C++ `salmon-uci` 1-Pass | PyTorch Rerank-6 | C++ `salmon-uci` Rerank-6 | Discrepancy |
| --- | --- | --- | --- | --- | --- |
| Sicilian (`1.e4 c5`) | `g1f3` (`+130 cp`) | `g1f3` (`+130 cp`) | `g1f3` | `g1f3` (`7` nodes) | **0 cp / exact** |
| Kiwipete (complex) | `e2a6` (`-180 cp`) | `e2a6` (`-180 cp`) | `e2a6` | `e2a6` (`7` nodes) | **0 cp / exact** |
| Tactical Middlegame (Black) | `e2d2` (`+244 cp`) | `e2d2` (`+244 cp`) | `e2d2` | `e2d2` (`7` nodes) | **0 cp / exact** |
| Pawn Endgame | `b4b5` (`+1166 cp`) | `b4b5` (`+1166 cp`) | `b4b5` | `b4b5` (`7` nodes) | **0 cp / exact** |

4. **Live UCI Sparring vs. Stockfish 19**: Verified multi-ply UCI game loop with PUCT + `ReuseTree=true` against strength-limited Stockfish 19 (`1. e4 e5 2. Nf3 Nc6 3. d4 d5`, clean UCI handshake, `info` telemetry, and shutdown).

---

## 6. RTX 3070 (8 GB) Performance Profile & Scaling Past 3000 Elo

With `v1.0-salmon`'s **128.7 MB** FP16 weight footprint and ~8 GFLOPs per forward pass, an **NVIDIA RTX 3070** (8 GB GDDR6 @ 448 GB/s, ~81 TFLOPS FP16 Tensor Cores) uses **< 0.6 GB VRAM** total at `BatchSize = 32–64`:

| Inference Operating Point | Measured / Projected SF19 Elo | Estimated RTX 3070 Latency (TensorRT FP16) | Recommended Time Control |
| --- | --- | --- | --- |
| Pure 1-Pass (`--nodes 1`) | **2519 Elo** *(verified)* | ~1.5 – 2.5 ms/move | Instant / analysis |
| 1-Ply Top-6 Rerank (`--nodes 1 --rerank 6`) | **2750 Elo** *(verified)* | ~3 – 5 ms/move | Ultrabullet / hyperbullet |
| Batched PUCT-64 (`--nodes 64 --batch-size 4`) | **2819 Elo** *(verified)* | ~25 – 45 ms/move | 1+0 bullet |
| Batched PUCT-1,600 (`--nodes 1600 --batch-size 32`) | **~3000 – 3150+ Elo** *(projected)* | ~0.35 – 0.60 s/move (~3,500–5,500 nps) | 3+2 blitz / rapid |

For complete Linux and Windows build steps, `trtexec --fp16` engine compilation, and `cutechess-cli` match templates, see **[`cpp/README.md`](../cpp/README.md)**.
