"""Muon (MomentUm Orthogonalized by Newton-Schulz) + AdamW hybrid optimizer for Salmon.

Applies Muon with 5-step bfloat16 Newton-Schulz orthogonalization and Moonlight RMS scaling
to 2D hidden weight matrices (attention QKV/out, SwiGLU, Smolgen, Value MLP), while using
decoupled AdamW for embeddings, normalizations, biases, LayerScale, and output heads.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def _zeropower_ns5_impl(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal polar factor of 2D matrix G via 5-step Newton-Schulz."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


_compiled_ns5 = None


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    global _compiled_ns5
    if G.is_cuda:
        if _compiled_ns5 is None:
            _compiled_ns5 = torch.compile(_zeropower_ns5_impl)
        return _compiled_ns5(G, steps)
    return _zeropower_ns5_impl(G, steps)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (2D hidden matrices) + AdamW (embeddings, heads, 1D/norm/bias) optimizer."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.015,
        lr_adam: float = 1.2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        weight_decay_muon: float = 0.01,
        weight_decay_adam: float = 0.02,
    ):
        muon_params: List[nn.Parameter] = []
        adam_decay_params: List[nn.Parameter] = []
        adam_nodecay_params: List[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            is_embed_or_head = (
                "embedding." in lname
                or "policy_head." in lname
                or "q_head." in lname
                or "pv2_head." in lname
                or "pv3_head." in lname
                or "bin_head." in lname
                or "wdl_head." in lname
                or "smolgen_shared" in lname
                or "rel_pos_table" in lname
            )
            if p.ndim == 2 and not is_embed_or_head and min(p.shape) >= 32:
                muon_params.append(p)
            elif p.ndim >= 2 and "norm" not in lname:
                adam_decay_params.append(p)
            else:
                adam_nodecay_params.append(p)

        param_groups = [
            {
                "params": muon_params,
                "kind": "muon",
                "lr": lr_muon,
                "base_lr": lr_muon,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "weight_decay": weight_decay_muon,
            },
            {
                "params": adam_decay_params,
                "kind": "adamw",
                "lr": lr_adam,
                "base_lr": lr_adam,
                "betas": adam_betas,
                "eps": adam_eps,
                "weight_decay": weight_decay_adam,
            },
            {
                "params": adam_nodecay_params,
                "kind": "adamw",
                "lr": lr_adam,
                "base_lr": lr_adam,
                "betas": adam_betas,
                "eps": adam_eps,
                "weight_decay": 0.0,
            },
        ]
        super().__init__(param_groups, {})
        self.muon_param_count = sum(p.numel() for p in muon_params)
        self.adam_param_count = sum(p.numel() for p in adam_decay_params) + sum(
            p.numel() for p in adam_nodecay_params
        )

    def set_lr_scale(self, scale: float) -> None:
        """Scale all parameter groups proportionally to their base LR."""
        for pg in self.param_groups:
            pg["lr"] = pg["base_lr"] * scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind == "muon":
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - beta)
                    update = g.lerp(buf, beta) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Moonlight RMS-matched scaling: 0.2 * sqrt(max(rows, cols)) keeps update RMS ~0.2*lr
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
