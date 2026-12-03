"""Stochastic Weight Averaging (SWA) across multiple Salmon checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.checkpoint import load_checkpoint, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint directories to average")
    parser.add_argument("--weights", type=float, nargs="*", default=None, help="Optional weights per ckpt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--version", default="v1.0-swa")
    parser.add_argument("--description", default="Stochastic Weight Averaged flagship Salmon checkpoint")
    args = parser.parse_args()

    n = len(args.ckpts)
    ws = args.weights if args.weights else [1.0 / n] * n
    assert len(ws) == n
    w_sum = sum(ws)
    ws = [w / w_sum for w in ws]

    print(f"Averaging {n} checkpoints with weights {[round(w, 4) for w in ws]}:")
    base_model = load_checkpoint(args.ckpts[0], device="cpu", dtype=torch.float32)
    avg_sd = {k: v.clone() * ws[0] for k, v in base_model.state_dict().items()}

    for ckpt, w in zip(args.ckpts[1:], ws[1:]):
        m = load_checkpoint(ckpt, device="cpu", dtype=torch.float32)
        sd = m.state_dict()
        for k in avg_sd:
            if avg_sd[k].is_floating_point():
                avg_sd[k].add_(sd[k], alpha=w)
        print(f"  + merged {ckpt} (w={w:.4f})")

    base_model.load_state_dict(avg_sd)
    base_model.cfg.version = args.version
    base_model.cfg.description = args.description
    info = save_checkpoint(base_model, args.out_dir, dtype=torch.bfloat16)
    print("Saved SWA checkpoint:", json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
