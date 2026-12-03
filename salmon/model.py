"""Salmon Chessformer architecture: 64-square Transformer with Smolgen, MA-Gating,
Bilinear Policy & Q-Value Heads, HL-Gauss Value Head, and PV Lookahead Auxiliary Heads.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import FLIP_SQ, MOVE_FROM_SQ, MOVE_PROMO_TYPE, MOVE_TO_SQ, NUM_MOVES


@dataclass
class SalmonConfig:
    """Configuration for a Salmon Chessformer model."""

    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 768
    d_policy: int = 64
    d_q: int = 64
    d_pv_aux: int = 32

    # Board embedding enhancements (Lc0 BT4 style)
    global_embed_channels: int = 32
    use_ma_gating: bool = True
    use_pre_ffn: bool = True

    # Attention enhancements
    use_smolgen: bool = True
    smolgen_compress: int = 32
    smolgen_hidden: int = 256
    smolgen_gen: int = 256
    use_rel_pos_2d: bool = True
    use_qk_norm: bool = True

    # Output heads
    num_value_bins: int = 128
    value_pool_queries: int = 4
    use_q_head: bool = True
    use_pv_heads: bool = True

    # Regularization / architecture variant metadata
    dropout: float = 0.0
    version: str = "v0.1"
    description: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "SalmonConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(gate) * val))


class BoardInputEmbedding(nn.Module):
    """Transforms compact canonical board tensors (squares, meta, ep_sq) into [B, 64, d_model].

    Combines:
    - 13 one-hot piece channels (empty + 6 us + 6 them)
    - En-passant target square indicator (1)
    - 4 castling rights planes + original side-to-move indicator (5)
    - Static board geometry (rank, file, square color) (3)
    - Dynamic king-relative coordinates for both kings (4)
    - Lc0 BT4 global piece-configuration projection concatenated per square (global_embed_channels)
    - Learned multiplicative-additive per-square gating (MA-gating) + pre-encoder FFN
    """

    def __init__(self, cfg: SalmonConfig):
        super().__init__()
        self.cfg = cfg
        self.global_c = cfg.global_embed_channels

        # Static geometry buffers: [64, 1]
        ranks = torch.arange(64, dtype=torch.float32) // 8
        files = torch.arange(64, dtype=torch.float32) % 8
        sq_color = ((ranks + files) % 2).float()
        rank_norm = ranks / 7.0
        file_norm = files / 7.0
        self.register_buffer("sq_rank", rank_norm.unsqueeze(-1), persistent=False)  # [64, 1]
        self.register_buffer("sq_file", file_norm.unsqueeze(-1), persistent=False)  # [64, 1]
        self.register_buffer(
            "static_geom",
            torch.stack([rank_norm, file_norm, sq_color], dim=-1),  # [64, 3]
            persistent=False,
        )
        self.register_buffer("sq_indices", torch.arange(64, dtype=torch.long), persistent=False)

        # 13 (pieces) + 1 (ep) + 5 (meta) + 3 (static geom) + 4 (king rel coords) = 26
        local_dim = 26
        if self.global_c > 0:
            self.global_proj = nn.Linear(64 * 12, 64 * self.global_c, bias=False)
            in_dim = local_dim + self.global_c
        else:
            self.global_proj = None
            in_dim = local_dim

        self.in_proj = nn.Linear(in_dim, cfg.d_model)
        self.in_norm = RMSNorm(cfg.d_model)

        if cfg.use_ma_gating:
            self.ma_mul = nn.Parameter(torch.zeros(1, 64, cfg.d_model))
            self.ma_add = nn.Parameter(torch.zeros(1, 64, cfg.d_model))
        else:
            self.pos_emb = nn.Parameter(torch.randn(1, 64, cfg.d_model) * 0.02)

        if cfg.use_pre_ffn:
            self.pre_ffn_norm = RMSNorm(cfg.d_model)
            self.pre_ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        else:
            self.pre_ffn = None

    def forward(
        self,
        squares: torch.Tensor,
        meta: torch.Tensor,
        ep_sq: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            squares: LongTensor [B, 64] with values in 0..12
            meta: LongTensor [B] bitmask (bits 0..3 castling, bit 4 was_black)
            ep_sq: LongTensor [B] in 0..63 or 255
        Returns:
            x: Tensor [B, 64, d_model]
        """
        B = squares.shape[0]
        dtype = self.in_proj.weight.dtype

        # One-hot piece planes [B, 64, 13]
        pieces_oh = F.one_hot(squares, num_classes=13).to(dtype)

        # En-passant indicator [B, 64, 1]
        ep_plane = (self.sq_indices.unsqueeze(0) == ep_sq.unsqueeze(1)).to(dtype).unsqueeze(-1)

        # Castling & original color planes [B, 64, 5]
        meta_bits = torch.stack(
            [
                (meta & 1).ne(0),
                (meta & 2).ne(0),
                (meta & 4).ne(0),
                (meta & 8).ne(0),
                (meta & 16).ne(0),
            ],
            dim=-1,
        ).to(dtype)  # [B, 5]
        meta_planes = meta_bits.unsqueeze(1).expand(B, 64, 5)

        # Static geometry [B, 64, 3]
        geom = self.static_geom.to(dtype).unsqueeze(0).expand(B, 64, 3)

        # King-relative coordinates [B, 64, 4] via pure matmul (zero graph breaks)
        sq_r = self.sq_rank.to(dtype)  # [64, 1]
        sq_f = self.sq_file.to(dtype)  # [64, 1]
        our_k = pieces_oh[:, :, 6]   # [B, 64] (channel 6 = our King)
        opp_k = pieces_oh[:, :, 12]  # [B, 64] (channel 12 = opp King)
        our_kr = (our_k @ sq_r).unsqueeze(1)  # [B, 1, 1]
        our_kf = (our_k @ sq_f).unsqueeze(1)
        opp_kr = (opp_k @ sq_r).unsqueeze(1)
        opp_kf = (opp_k @ sq_f).unsqueeze(1)
        king_rel = torch.cat(
            [
                sq_r.unsqueeze(0) - our_kr,
                sq_f.unsqueeze(0) - our_kf,
                sq_r.unsqueeze(0) - opp_kr,
                sq_f.unsqueeze(0) - opp_kf,
            ],
            dim=-1,
        )  # [B, 64, 4]

        feats = [pieces_oh, ep_plane, meta_planes, geom, king_rel]

        if self.global_proj is not None:
            # Non-empty pieces [B, 64, 12] -> global context per square [B, 64, global_c]
            g_in = pieces_oh[:, :, 1:].reshape(B, 64 * 12)
            g_out = self.global_proj(g_in).reshape(B, 64, self.global_c)
            feats.append(g_out)

        x = torch.cat(feats, dim=-1)
        x = self.in_norm(self.in_proj(x))

        if self.cfg.use_ma_gating:
            x = x * (1.0 + self.ma_mul) + self.ma_add
        else:
            x = x + self.pos_emb

        if self.pre_ffn is not None:
            x = x + self.pre_ffn(self.pre_ffn_norm(x))

        return x


class SmolgenAttention(nn.Module):
    """Multi-Head Self-Attention with Smolgen dynamic bias, 2D relative bias, and QK-Norm."""

    def __init__(
        self,
        cfg: SalmonConfig,
        rel_pos_idx: torch.Tensor,
        smolgen_shared: Optional[nn.Linear] = None,
    ):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.scale = self.d_head ** -0.5
        self.use_smolgen = cfg.use_smolgen
        self.use_rel_pos_2d = cfg.use_rel_pos_2d
        self.use_qk_norm = cfg.use_qk_norm
        self.dropout_p = cfg.dropout

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

        if self.use_rel_pos_2d:
            # 15 x 15 = 225 relative 2D offsets (dr in -7..7, df in -7..7) per head
            self.rel_pos_table = nn.Parameter(torch.zeros(cfg.n_heads, 225))
            self.register_buffer("rel_pos_idx", rel_pos_idx, persistent=False)

        if self.use_smolgen:
            self.smol_compress = nn.Linear(cfg.d_model, cfg.smolgen_compress, bias=False)
            self.smol_fc1 = nn.Linear(64 * cfg.smolgen_compress, cfg.smolgen_hidden)
            self.smol_norm1 = RMSNorm(cfg.smolgen_hidden)
            self.smol_fc2 = nn.Linear(cfg.smolgen_hidden, cfg.n_heads * cfg.smolgen_gen)
            self.smol_norm2 = RMSNorm(cfg.smolgen_gen)
            self.smol_gen_dim = cfg.smolgen_gen
            self.smol_compress_dim = cfg.smolgen_compress
            # Reference to shared global [smolgen_gen -> 4096] projection (registered on parent)
            self._smolgen_shared_ref = [smolgen_shared]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each [B, 64, H, Dh]
        q = q.transpose(1, 2)  # [B, H, 64, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        attn_bias: Optional[torch.Tensor] = None
        if self.use_rel_pos_2d:
            rel_bias = self.rel_pos_table[:, self.rel_pos_idx]  # [H, 64, 64]
            attn_bias = rel_bias.unsqueeze(0)

        if self.use_smolgen:
            s = self.smol_compress(x).reshape(B, 64 * self.smol_compress_dim)
            s = self.smol_norm1(F.silu(self.smol_fc1(s)))
            s = self.smol_fc2(s).reshape(B, self.n_heads, self.smol_gen_dim)
            s = self.smol_norm2(F.silu(s))
            smol_shared = self._smolgen_shared_ref[0]
            b_smol = smol_shared(s).reshape(B, self.n_heads, 64, 64)
            attn_bias = b_smol if attn_bias is None else (attn_bias + b_smol)

        # Fused SDPA keeps 64x64 attention in H100 SRAM (eliminates 8+ GB fp32 softmax tensor)
        if attn_bias is not None:
            attn_bias = attn_bias.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
            scale=self.scale,
        )  # [B, H, 64, Dh]
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with Smolgen Attention, SwiGLU FFN, and LayerScale."""

    def __init__(
        self,
        cfg: SalmonConfig,
        rel_pos_idx: torch.Tensor,
        smolgen_shared: Optional[nn.Linear] = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = SmolgenAttention(cfg, rel_pos_idx, smolgen_shared)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

        # Residual depth scaling (smooth gradients at high depth)
        init_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        self.ls1 = nn.Parameter(torch.full((cfg.d_model,), init_scale))
        self.ls2 = nn.Parameter(torch.full((cfg.d_model,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1 * self.attn(self.norm1(x))
        x = x + self.ls2 * self.ffn(self.norm2(x))
        return x


class BilinearMoveHead(nn.Module):
    """Attention-style bilinear from-square x to-square + promotion-rank head over 1,880 moves."""

    def __init__(self, d_model: int, d_head: int):
        super().__init__()
        self.scale = d_head ** -0.5
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        # Promotion bonus projection from destination rank-7 key vectors (8 files x 4 promo pieces)
        self.promo_proj = nn.Linear(d_head, 4, bias=True)
        self.move_bias = nn.Parameter(torch.zeros(NUM_MOVES))

        self.register_buffer("move_from", torch.from_numpy(MOVE_FROM_SQ), persistent=False)
        self.register_buffer("move_to", torch.from_numpy(MOVE_TO_SQ), persistent=False)
        # Indices for the 88 explicit promotion entries (1792..1879)
        promo_to_file = MOVE_TO_SQ[1792:] % 8  # 0..7
        promo_type_idx = MOVE_PROMO_TYPE[1792:] - 1  # 0=Q, 1=R, 2=B, 3=N
        self.register_buffer("promo_to_file", torch.from_numpy(promo_to_file), persistent=False)
        self.register_buffer("promo_type_idx", torch.from_numpy(promo_type_idx), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, 64, d_model] -> Returns: logits [B, 1880]."""
        h = self.norm(x)
        q = self.q_proj(h)  # [B, 64, d_head]
        k = self.k_proj(h)  # [B, 64, d_head]
        base = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, 64, 64]

        # Gather all 1,880 legal move slots
        logits = base[:, self.move_from, self.move_to]  # [B, 1880]

        # Add promotion-rank bonuses to the 88 promotion slots
        k_rank7 = k[:, 56:64, :]  # [B, 8, d_head]
        promo_bonus = self.promo_proj(k_rank7)  # [B, 8, 4]
        promo_add = promo_bonus[:, self.promo_to_file, self.promo_type_idx]  # [B, 88]

        # Avoid in-place op for clean autograd/compile
        non_promo = logits[:, :1792]
        promo = logits[:, 1792:] + promo_add
        return torch.cat([non_promo, promo], dim=-1) + self.move_bias


class ValueHead(nn.Module):
    """Multi-query attention-pooled Value Head producing HL-Gauss 128-bin win-prob & WDL logits."""

    def __init__(self, cfg: SalmonConfig):
        super().__init__()
        self.n_queries = cfg.value_pool_queries
        self.norm = RMSNorm(cfg.d_model)
        self.pool_q = nn.Parameter(torch.randn(1, self.n_queries, cfg.d_model) * 0.02)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale = cfg.d_model ** -0.5

        hidden = max(256, cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(self.n_queries * cfg.d_model, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            RMSNorm(hidden),
            nn.SiLU(),
        )
        self.bin_head = nn.Linear(hidden, cfg.num_value_bins)
        self.wdl_head = nn.Linear(hidden, 3)

        # Bin centers in (0, 1) for HL-Gauss expectation
        centers = torch.linspace(
            0.5 / cfg.num_value_bins,
            1.0 - 0.5 / cfg.num_value_bins,
            cfg.num_value_bins,
            dtype=torch.float32,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        h = self.norm(x)
        q = self.pool_q.expand(B, -1, -1)  # [B, Q, D]
        k = self.k_proj(h)  # [B, 64, D]
        v = self.v_proj(h)  # [B, 64, D]
        attn = F.softmax((torch.matmul(q, k.transpose(-2, -1)) * self.scale).float(), dim=-1).to(v.dtype)
        pooled = torch.matmul(attn, v).reshape(B, -1)  # [B, Q*D]
        feat = self.mlp(pooled)
        value_bins = self.bin_head(feat)  # [B, num_value_bins]
        wdl_logits = self.wdl_head(feat)  # [B, 3]
        win_prob = (F.softmax(value_bins.float(), dim=-1) * self.bin_centers).sum(dim=-1)
        return value_bins, wdl_logits, win_prob


class SalmonModel(nn.Module):
    """Salmon Chessformer: Policy + Action-Value Q + HL-Gauss Value + PV Lookahead."""

    def __init__(self, cfg: SalmonConfig):
        super().__init__()
        self.cfg = cfg

        # Build static 64x64 2D relative position index table: (dr+7)*15 + (df+7)
        ranks = np.arange(64) // 8
        files = np.arange(64) % 8
        dr = ranks[:, None] - ranks[None, :] + 7  # 0..14
        df = files[:, None] - files[None, :] + 7  # 0..14
        rel_idx = torch.from_numpy((dr * 15 + df).astype(np.int64))
        self.register_buffer("rel_pos_idx", rel_idx, persistent=False)
        self.register_buffer("flip_sq_idx", torch.from_numpy(FLIP_SQ), persistent=False)

        self.embedding = BoardInputEmbedding(cfg)

        if cfg.use_smolgen:
            self.smolgen_shared = nn.Linear(cfg.smolgen_gen, 4096, bias=False)
        else:
            self.smolgen_shared = None

        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, rel_idx, self.smolgen_shared) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Primary heads
        self.policy_head = BilinearMoveHead(cfg.d_model, cfg.d_policy)
        self.value_head = ValueHead(cfg)

        # Optional MultiPV Action-Value Q-head (predicts logit of post-move win probability for every move)
        if cfg.use_q_head:
            self.q_head = BilinearMoveHead(cfg.d_model, cfg.d_q)
        else:
            self.q_head = None

        # Optional training-only 2-ply (opponent reply) & 3-ply (our follow-up) PV lookahead heads
        if cfg.use_pv_heads:
            self.pv2_head = BilinearMoveHead(cfg.d_model, cfg.d_pv_aux)
            self.pv3_head = BilinearMoveHead(cfg.d_model, cfg.d_pv_aux)
        else:
            self.pv2_head = None
            self.pv3_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Keep Smolgen shared bias initially very small for smooth early optimization
        if self.smolgen_shared is not None:
            nn.init.normal_(self.smolgen_shared.weight, mean=0.0, std=0.005)

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        squares: torch.Tensor,
        meta: torch.Tensor,
        ep_sq: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x = self.embedding(squares, meta, ep_sq)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)

        policy_logits = self.policy_head(x)
        value_bins, wdl_logits, win_prob = self.value_head(x)

        out: Dict[str, torch.Tensor] = {
            "policy_logits": policy_logits,
            "value_bins": value_bins,
            "wdl_logits": wdl_logits,
            "win_prob": win_prob,
        }
        if self.q_head is not None:
            out["q_logits"] = self.q_head(x)

        if return_aux and self.pv2_head is not None and self.pv3_head is not None:
            # Flip square tokens vertically so opponent's reply aligns with canonical promotion frame
            x_flip = x[:, self.flip_sq_idx, :]
            out["pv2_logits"] = self.pv2_head(x_flip)
            out["pv3_logits"] = self.pv3_head(x)

        return out
