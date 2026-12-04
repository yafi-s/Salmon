# Salmon Architecture Specification

**Salmon** is a 64-square board Transformer ("Chessformer") designed for high-strength neural next-move prediction and calibrated position evaluation. Its backbone draws from Leela Chess Zero's BT4 / Chessformer line of architectures (64 square tokens, **Smolgen** dynamic position-dependent attention biases, global board context injection, multiplicative-additive square gating, and attention-style bilinear policy heads), modernized with **RMSNorm**, **QK-Norm**, **SwiGLU**, **PyTorch fused SDPA**, **HL-Gauss categorical value prediction**, a **MultiPV action-value Q-head**, and **training-only 2-ply / 3-ply Stockfish PV lookahead heads**.

---

## 1. End-to-End Tensor Flow (`salmon_66m` / `v1.0-salmon`, 67.5M params)

```text
Input: chess.Board / FEN (canonicalized to side-to-move via vertical flip sq ^ 56 when Black)
  ├─ squares [B, 64]      (uint8 in 0..12: empty, 6 us P..K, 6 them P..K)
  ├─ meta    [B]          (uint8 bitmask: 4 castling rights + original color)
  └─ ep_sq   [B]          (uint8 in 0..63 or 255)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BoardInputEmbedding (salmon/model.py)                                   │
│  • 13 one-hot piece channels + 1 en-passant + 5 meta + 3 static geom    │
│  • 4 king-relative displacement channels (pure matmul, zero breaks)     │
│  • 32-ch Lc0-style global piece projection: Linear(768 -> 64*32)        │
│  • Concat [B, 64, 58] -> Linear(58 -> 512) -> RMSNorm                   │
│  • MA-Gating: x = x * (1 + ma_mul) + ma_add   (per-square [1, 64, 512]) │
│  • Pre-Encoder SwiGLU FFN residual block (d_ff = 1536)                  │
└─────────────────────────────────────────────────────────────────────────┘
        │  x: [B, 64, 512]
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 12 × TransformerBlock (d_model=512, n_heads=16, d_head=32, d_ff=1536)   │
│  1. Pre-RMSNorm -> SmolgenAttention:                                    │
│     • QKV projection (no bias) + per-head QK-RMSNorm                    │
│     • Static 2D relative bias table [16, 225] indexed by (dr+7, df+7)   │
│     • Smolgen dynamic bias:                                             │
│         [B,64,512] -> compress(32) -> flatten(2048) -> fc1(256)+RMS+SiLU│
│         -> fc2(16*256)+RMS+SiLU -> shared Linear(256->4096) -> [B,16,64,64]
│     • PyTorch fused scaled_dot_product_attention(q, k, v, attn_mask)    │
│     • Residual scaled by LayerScale ls1 (init 1/sqrt(24))               │
│  2. Pre-RMSNorm -> SwiGLUFFN (512 -> 2*1536 -> 512) + LayerScale ls2    │
└─────────────────────────────────────────────────────────────────────────┘
        │  Final RMSNorm -> h: [B, 64, 512]
        ▼
┌─────────────────────┬───────────────────────┬───────────────────────────┐
│ Policy Head         │ Action-Value Q-Head   │ State-Value Head          │
│ BilinearMoveHead    │ BilinearMoveHead      │ 4-Query Attention Pooling │
│ d_policy = 128      │ d_q = 128             │ -> 2-layer SiLU+RMS MLP   │
│ -> [B, 1880] logits │ -> [B, 1880] Q-logits │ -> [B, 128] HL-Gauss bins │
│                     │    (sigmoid = W(s,a)) │ -> [B, 3]   WDL logits    │
│                     │                       │ -> [B]      expected W(s) │
└─────────────────────┴───────────────────────┴───────────────────────────┘
        │ (Training only — skipped at inference, 0 ms inference cost)
        ▼
┌─────────────────────────────────────────────┐
│ 2-Ply & 3-Ply PV Lookahead Auxiliary Heads  │
│  • pv2_head(h[:, FLIP_SQ]) -> [B, 1880]     │  (Stockfish opponent reply)
│  • pv3_head(h)             -> [B, 1880]     │  (Stockfish 3rd-ply reply)
└─────────────────────────────────────────────┘
```

---

## 2. Canonical 64-Square Board Representation (`salmon/encoding.py`)

Every board state is canonicalized to the **side-to-move's perspective**:

- **Vertical Rank Flip (`sq ^ 56`)**: When Black is to move, every square index $s = 8r + f$ is mapped to $s' = 8(7 - r) + f = s \oplus 56$, and White/Black piece channels are swapped so channels `1..6` always represent the mover's `[P, N, B, R, Q, K]` and channels `7..12` represent the opponent's pieces.
  - Because `sq ^ 56` preserves files (`a..h`) and flips ranks (`1<->8`), kingside castling is always `e1g1`, queenside castling is always `e1c1`, pawns always advance upward, and pawn promotions always occur from canonical rank 6 (`squares 48..55`) to rank 7 (`squares 56..63`).
  - Effectively doubles training sample efficiency by sharing all spatial chess patterns symmetrically between White and Black.
- **Per-Square Input Features (`26` local channels + `32` global context channels = `58`)**:
  1. `13` one-hot piece occupancy channels (`0=empty`, `1..6=us`, `7..12=them`).
  2. `1` en-passant target square indicator.
  3. `5` broadcast state planes: `our_kingside`, `our_queenside`, `opp_kingside`, `opp_queenside`, and `was_black` (preserving tiny opening-tempo asymmetry).
  4. `3` static board geometry features: normalized rank `r/7`, normalized file `f/7`, and square color `(r + f) % 2`.
  5. `4` **dynamic king-relative coordinates**: `(r - r_our_king, f - f_our_king, r - r_opp_king, f - f_opp_king)`, computed via pure matrix multiplication (`pieces_oh[:, :, 6] @ sq_rank`) so every square immediately knows its geometric vector to both kings with zero `torch.compile` graph breaks.
  6. `32` **Lc0-style global board context channels**: the 12 non-empty piece channels `[B, 64, 12]` are flattened to `[B, 768]`, projected via `Linear(768, 64 * 32)`, and reshaped to `[B, 64, 32]`. Before Layer 1 even attends, every square token already receives a summary of the full board's material and structure.
- **MA-Gating & Pre-Encoder FFN**:
  - After linear projection to `d_model` and `RMSNorm`, learned per-square multiplicative and additive parameters gate each square: `x = x * (1 + ma_mul) + ma_add` (initialized at zero so initial gating is identity), followed by a residual SwiGLU pre-encoder FFN.

---

## 3. Exact 1,880-Move Canonical Move Vocabulary (`salmon/encoding.py`)

Standard Lc0 uses 1,858 moves by sharing queen-promotion slots with non-pawn moves to the 8th rank. Salmon uses a collision-free **1,880-move canonical vocabulary**:

- **1,792 non-promotion moves**: every valid queen-ray (horizontal, vertical, diagonal) and knight-jump `(from_sq, to_sq)` pair on an 8×8 board. This covers all pawn pushes/captures, piece moves, king moves, and standard castling (`e1g1`, `e1c1`).
- **88 explicit promotion moves**: all `22` valid canonical rank-6 to rank-7 pawn transitions (`8` straight pushes + `7` left captures + `7` right captures) × `4` promotion pieces (`q, r, b, n`).

Separating the 22 queen promotions from non-promotion rank-6→rank-7 rook/queen moves guarantees a **1-to-1 bijection between UCI strings and move indices without inspecting the board**, eliminating an entire class of promotion-decoding bugs.

---

## 4. Backbone Innovations (`salmon/model.py`)

### Smolgen (Dynamic Position-Dependent Attention Biases)
Standard Transformer self-attention computes pairwise scores only from the query and key of two squares (`q_i · k_j`). In chess, whether square `a1` interacts with square `h8` depends critically on whether intervening pieces block the diagonal or whether a pin exists elsewhere on the board.

**Smolgen** (introduced in Lc0 BT2–BT4) injects a learned, board-conditioned `64 × 64` attention logit bias for every attention head at every layer:
1. Compress token states: `s = Linear(d_model, 32)(x)` -> flatten to `[B, 2048]`.
2. Hidden board bottleneck: `s = RMSNorm(SiLU(Linear(2048, 256)(s)))`.
3. Per-head latent code: `s = RMSNorm(SiLU(Linear(256, n_heads * 256)(s)))` -> `[B, 16, 256]`.
4. **Globally shared weight matrix** (`Linear(256, 4096, bias=False)` shared across all 12 layers): projects each head's latent vector to a `64 × 64` attention bias matrix `b_smol`.

In our controlled equal-budget ablation (`v0.2a` vs `v0.1`), adding Smolgen + MA-gating produced **+279 Stockfish 19 1-pass Elo** and **+199 Puzzle Elo** — by far the single largest architectural lever.

### 2D Relative Positional Bias, QK-Norm, Fused SDPA, and LayerScale
- **2D Relative Positional Bias**: Each head has a learned 225-entry table indexed by `(dr + 7) * 15 + (df + 7)` over all relative rank/file offsets `[-7..+7] × [-7..+7]`, giving every head direct geometric priors for knight forks, bishop diagonals, rook files, and pawn chains.
- **QK-RMSNorm**: Normalizes `Q` and `K` per head before dot-product attention, preventing attention logit explosion at high Muon/AdamW learning rates.
- **Fused SDPA**: Uses `torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)` in `bfloat16`, avoiding materialization of an 8+ GB `float32` softmax tensor across layers (cutting `salmon_66m` VRAM at `bs=2048` to **46.0 GB** on H100).
- **LayerScale**: Residual outputs in each block are multiplied by learnable per-channel vectors initialized to `1 / sqrt(2 * n_layers)` for smooth gradient flow across depth.

---

## 5. Multi-Task Output Heads

1. **Bilinear Policy Head (`BilinearMoveHead`, `d_policy = 128`)**:
   - Computes origin-square queries `Q_pol [B, 64, 128]` and destination-square keys `K_pol [B, 64, 128]`.
   - Forms the `64 × 64` scaled bilinear score matrix `(Q_pol @ K_pol^T) / sqrt(128)`, gathers the 1,880 legal move slots, and adds promotion bonuses projected from rank-7 destination keys `Linear(128, 4)(K_pol[:, 56:64])` to the 88 promotion slots plus a learned 1,880-dim move bias.
2. **MultiPV Action-Value Q-Head (`BilinearMoveHead`, `d_q = 128`)**:
   - Independent bilinear head predicting the logit of post-move Stockfish win probability `Q(s, a) ∈ [0, 1]` for every candidate move. Supervised on all MultiPV moves in each position; serves primarily as a dense representation regularizer that sharply improves policy ranking (`Kendall's tau`) and value calibration.
3. **Multi-Query Attention-Pooled Value Head (`ValueHead`)**:
   - 4 learned pooling queries attend over the 64 final square representations (`[B, 4 * 512]`), feeding a 2-layer `RMSNorm + SiLU` MLP (`hidden = 512`) with two outputs:
     - **128-bin HL-Gauss Categorical Distribution** over win probability `[0, 1]`; expected win probability is `sum(softmax(logits) * bin_centers)`.
     - **3-way Stockfish WDL Head** predicting `(Win, Draw, Loss)` probabilities.
4. **Training-Only 2-Ply & 3-Ply PV Lookahead Heads (`d_pv_aux = 64`)**:
   - `pv2_head` predicts the **opponent's optimal Stockfish reply (`m1`)** from vertically flipped square embeddings `h[:, FLIP_SQ]` (aligning opponent moves with the exact same canonical 1,880-move vocabulary!).
   - `pv3_head` predicts **our 3rd-ply Stockfish follow-up (`m2`)** from `h`.
   - Both heads are skipped during inference (`return_aux=False`), adding **zero inference latency** while forcing hidden layers to compute multi-ply tactical refutations internally.

---

## 6. Model Presets & Checkpoint Sharding (`salmon/checkpoint.py`)

| Preset | `d_model` | Layers | Heads | `d_ff` | `d_policy`/`d_q` | Smolgen `(c, h, g)` | Parameters | `bf16` Disk Size | Shards (`<75 MB`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `v0.1-baseline` (no Smolgen/Q/PV) | 256 | 8 | 8 | 768 | 64 / — | — | 9,563,679 | 18.2 MB | 1 |
| `small` (`v0.2`) | 256 | 8 | 8 | 768 | 64 / 64 | (24, 192, 192) | 15,223,603 | 29.0 MB | 1 |
| `medium` | 384 | 12 | 12 | 1152 | 96 / 96 | (32, 256, 256) | 44,315,907 | 88.6 MB | 2 |
| **`salmon_66m` (`v0.3`–`v1.0`)** | **512** | **12** | **16** | **1536** | **128 / 128** | **(32, 256, 256)** | **67,481,523** | **128.7 MB** | **2** |
| `flagship` | 512 | 16 | 16 | 1536 | 128 / 128 | (32, 256, 256) | 87,512,307 | 175.0 MB | 3 |
| `large` | 640 | 16 | 20 | 1792 | 128 / 128 | (32, 256, 256) | 120,804,403 | 241.6 MB | 4 |

Checkpoints are exported in HuggingFace-style sharded `safetensors` (`max_shard_mb = 75.0` so every file stays safely under GitHub's 100 MB per-file limit), paired with `config.json`, `model.safetensors.index.json`, `metrics.json`, and `eval_full.json`.
