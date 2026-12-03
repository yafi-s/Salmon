"""Multi-task Stockfish MultiPV distillation losses for Salmon."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    policy_ce: float = 1.0
    multipv_soft_kl: float = 0.5
    multipv_soft_temp: float = 0.05  # Win-prob temperature (~14 cp = sharp near-optimal preference)
    value_hl_gauss: float = 1.0
    value_wdl: float = 0.25
    q_bce: float = 0.6
    pv2_ce: float = 0.15
    pv3_ce: float = 0.08
    label_smoothing: float = 0.0


def hl_gauss_targets(
    targets: torch.Tensor,
    num_bins: int = 128,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Compute HL-Gauss categorical target distribution over [0, 1] (Farebrother et al. 2024).

    Args:
        targets: FloatTensor [B] in [0, 1]
    Returns:
        probs: FloatTensor [B, num_bins] summing to 1 along dim=-1
    """
    t = targets.float().clamp(0.0, 1.0).unsqueeze(-1)  # [B, 1]
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=targets.device, dtype=torch.float32)
    sigma = sigma_ratio / float(num_bins)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - t) / (sigma * math.sqrt(2.0))))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-12)
    return probs / probs.sum(dim=-1, keepdim=True)


def compute_salmon_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    weights: LossWeights,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute combined multi-task distillation loss.

    Expected batch keys:
        best_move: LongTensor [B] in 0..1879
        best_wp: FloatTensor [B] in [0, 1]
        wdl_target: FloatTensor [B, 3] (win, draw, loss)
        alt_moves: LongTensor [B, 5] (valid move indices or 65535 padding)
        alt_wps: FloatTensor [B, 5] (win prob per MultiPV move)
        num_multipv: LongTensor [B] (1..5)
        pv_move2: LongTensor [B] (0..1879 or 65535 padding)
        pv_move3: LongTensor [B] (0..1879 or 65535 padding)
        sample_weight: FloatTensor [B] (optional quality/depth/puzzle weight)
    """
    policy_logits = outputs["policy_logits"].float()
    best_move = batch["best_move"]
    best_wp = batch["best_wp"].float()
    sw = batch.get("sample_weight", None)
    if sw is not None:
        sw = sw.float()
        sw_mean = sw.mean().clamp_min(1e-6)
    else:
        sw_mean = None

    def _reduce(per_sample: torch.Tensor) -> torch.Tensor:
        if sw is None:
            return per_sample.mean()
        return (per_sample * sw).mean() / sw_mean

    # 1. Primary policy cross-entropy against Stockfish best move
    pol_ce_vec = F.cross_entropy(
        policy_logits,
        best_move,
        reduction="none",
        label_smoothing=weights.label_smoothing,
    )
    loss_policy = _reduce(pol_ce_vec)
    total_loss = weights.policy_ce * loss_policy

    metrics: Dict[str, float] = {
        "loss_policy": float(loss_policy.detach().item()),
        "top1_acc": float((policy_logits.argmax(dim=-1) == best_move).float().mean().item()),
    }

    # 2. MultiPV soft-policy KL loss (over top-K evaluated candidate moves when num_multipv >= 2)
    alt_moves = batch["alt_moves"]  # [B, 5]
    alt_wps = batch["alt_wps"].float()  # [B, 5]
    num_multipv = batch["num_multipv"]  # [B]
    valid_alt = alt_moves < 1880  # [B, 5]

    if weights.multipv_soft_kl > 0.0:
        has_multi = num_multipv >= 2
        if has_multi.any():
            safe_alt = alt_moves.clamp(0, 1879)
            cand_logits = policy_logits.gather(1, safe_alt)  # [B, 5]
            cand_logits = cand_logits.masked_fill(~valid_alt, -1e9)
            log_p_pred = F.log_softmax(cand_logits, dim=-1)

            # Target Boltzmann distribution over Stockfish MultiPV win probabilities
            wp_scores = (alt_wps / max(weights.multipv_soft_temp, 1e-4)).masked_fill(~valid_alt, -1e9)
            p_target = F.softmax(wp_scores, dim=-1)
            # KL(p_target || p_pred) = sum p_target * (log p_target - log p_pred)
            kl_vec = (p_target * (p_target.clamp_min(1e-9).log() - log_p_pred)).masked_fill(~valid_alt, 0.0).sum(dim=-1)
            loss_soft = kl_vec[has_multi].mean()
            total_loss = total_loss + weights.multipv_soft_kl * loss_soft
            metrics["loss_soft_kl"] = float(loss_soft.detach().item())
        else:
            metrics["loss_soft_kl"] = 0.0

    # Optional exact-value mask (0 for tactical puzzles whose exact CP/WDL isn't given, 1 for Stockfish evals)
    has_val = batch.get("has_exact_val", None)
    if has_val is not None:
        has_val = has_val.float()
        has_val_denom = has_val.sum().clamp_min(1.0)
    else:
        has_val_denom = None

    def _reduce_val(per_sample: torch.Tensor) -> torch.Tensor:
        if has_val is None:
            return _reduce(per_sample)
        if sw is None:
            return (per_sample * has_val).sum() / has_val_denom
        w_eff = sw * has_val
        return (per_sample * w_eff).sum() / w_eff.sum().clamp_min(1e-6)

    # 3. HL-Gauss categorical state-value loss
    value_bins = outputs["value_bins"].float()
    num_bins = value_bins.shape[-1]
    hl_tgt = hl_gauss_targets(best_wp, num_bins=num_bins)
    val_ce_vec = -(hl_tgt * F.log_softmax(value_bins, dim=-1)).sum(dim=-1)
    loss_val = _reduce_val(val_ce_vec)
    total_loss = total_loss + weights.value_hl_gauss * loss_val
    metrics["loss_val_hl"] = float(loss_val.detach().item())
    if has_val is not None and has_val.sum() > 0:
        val_mae = ((outputs["win_prob"].float() - best_wp).abs() * has_val).sum() / has_val_denom
    else:
        val_mae = (outputs["win_prob"].float() - best_wp).abs().mean()
    metrics["val_mae"] = float(val_mae.item())

    # 4. WDL auxiliary loss (soft cross-entropy against Stockfish WDL distribution)
    if weights.value_wdl > 0.0 and "wdl_target" in batch:
        wdl_logits = outputs["wdl_logits"].float()
        wdl_tgt = batch["wdl_target"].float()
        wdl_ce_vec = -(wdl_tgt * F.log_softmax(wdl_logits, dim=-1)).sum(dim=-1)
        loss_wdl = _reduce_val(wdl_ce_vec)
        total_loss = total_loss + weights.value_wdl * loss_wdl
        metrics["loss_wdl"] = float(loss_wdl.detach().item())

    # 5. MultiPV Action-Value Q-head BCE loss (predicts win probability of every evaluated candidate move)
    if weights.q_bce > 0.0 and "q_logits" in outputs:
        q_logits = outputs["q_logits"].float()
        safe_alt = alt_moves.clamp(0, 1879)
        pred_q_logits = q_logits.gather(1, safe_alt)  # [B, 5]
        bce_all = F.binary_cross_entropy_with_logits(
            pred_q_logits,
            alt_wps.clamp(0.0, 1.0),
            reduction="none",
        )
        valid_f = valid_alt.float()
        if has_val is not None:
            valid_f = valid_f * has_val.unsqueeze(-1)
        denom_q = valid_f.sum().clamp_min(1.0)
        loss_q = (bce_all * valid_f).sum() / denom_q
        total_loss = total_loss + weights.q_bce * loss_q
        metrics["loss_q"] = float(loss_q.detach().item())
        with torch.no_grad():
            q_mae = ((torch.sigmoid(pred_q_logits) - alt_wps).abs() * valid_f).sum() / denom_q
            metrics["q_mae"] = float(q_mae.item())

    # 6. Training-only 2-ply & 3-ply PV Lookahead auxiliary losses
    if weights.pv2_ce > 0.0 and "pv2_logits" in outputs and "pv_move2" in batch:
        pv2 = batch["pv_move2"]
        m2 = pv2 < 1880
        if m2.any():
            loss_pv2 = F.cross_entropy(outputs["pv2_logits"].float()[m2], pv2[m2])
            total_loss = total_loss + weights.pv2_ce * loss_pv2
            metrics["loss_pv2"] = float(loss_pv2.detach().item())
        else:
            metrics["loss_pv2"] = 0.0

    if weights.pv3_ce > 0.0 and "pv3_logits" in outputs and "pv_move3" in batch:
        pv3 = batch["pv_move3"]
        m3 = pv3 < 1880
        if m3.any():
            loss_pv3 = F.cross_entropy(outputs["pv3_logits"].float()[m3], pv3[m3])
            total_loss = total_loss + weights.pv3_ce * loss_pv3
            metrics["loss_pv3"] = float(loss_pv3.detach().item())
        else:
            metrics["loss_pv3"] = 0.0

    metrics["loss_total"] = float(total_loss.detach().item())
    return total_loss, metrics
