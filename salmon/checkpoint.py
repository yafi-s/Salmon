"""GitHub-friendly sharded safetensors checkpoint saving and loading for Salmon."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from safetensors.torch import load_file, save_file

from .model import SalmonConfig, SalmonModel


def _unwrap_state_dict(model: SalmonModel) -> Dict[str, torch.Tensor]:
    """Strip torch.compile '_orig_mod.' or DDP 'module.' prefixes cleanly."""
    raw = model.state_dict()
    clean: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.startswith("module."):
            k = k[len("module."):]
        clean[k] = v.detach().cpu().contiguous()
    return clean


def save_checkpoint(
    model: SalmonModel,
    save_dir: Union[str, Path],
    metrics: Optional[Dict[str, Any]] = None,
    dtype: torch.dtype = torch.bfloat16,
    max_shard_mb: float = 75.0,
) -> Dict[str, Any]:
    """Save Salmon model config, metrics, and sharded safetensors (every shard < max_shard_mb)."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale shard files if overwriting a checkpoint directory
    for old in out_dir.glob("*.safetensors"):
        old.unlink()
    old_idx = out_dir / "model.safetensors.index.json"
    if old_idx.exists():
        old_idx.unlink()

    sd_raw = _unwrap_state_dict(model)
    sd: Dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        if v.is_floating_point():
            sd[k] = v.to(dtype=dtype).contiguous()
        else:
            sd[k] = v.contiguous()

    max_bytes = int(max_shard_mb * 1024 * 1024)
    shards: List[Dict[str, torch.Tensor]] = []
    cur_shard: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0

    for k, v in sd.items():
        nbytes = v.numel() * v.element_size()
        total_bytes += nbytes
        if cur_shard and (cur_bytes + nbytes > max_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = v
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    saved_files: List[str] = []
    if len(shards) == 1:
        fname = "model.safetensors"
        save_file(shards[0], str(out_dir / fname))
        saved_files.append(fname)
    else:
        weight_map: Dict[str, str] = {}
        n_shards = len(shards)
        for i, shard in enumerate(shards, start=1):
            fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            save_file(shard, str(out_dir / fname))
            saved_files.append(fname)
            for k in shard:
                weight_map[k] = fname
        index_obj = {
            "metadata": {
                "total_size": total_bytes,
                "dtype": str(dtype).replace("torch.", ""),
                "num_shards": n_shards,
            },
            "weight_map": weight_map,
        }
        with open(out_dir / "model.safetensors.index.json", "w") as f:
            json.dump(index_obj, f, indent=2)

    cfg_dict = model.cfg.to_dict()
    cfg_dict["num_parameters"] = model.num_parameters(trainable_only=False)
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2)

    if metrics is not None:
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    return {
        "save_dir": str(out_dir),
        "files": saved_files,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "num_parameters": model.num_parameters(trainable_only=False),
    }


def load_checkpoint(
    ckpt_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> SalmonModel:
    """Load a SalmonModel from a single or sharded safetensors checkpoint directory."""
    cdir = Path(ckpt_dir)
    with open(cdir / "config.json") as f:
        cfg = SalmonConfig.from_dict(json.load(f))

    model = SalmonModel(cfg)
    index_path = cdir / "model.safetensors.index.json"
    state_dict: Dict[str, torch.Tensor] = {}

    if index_path.exists():
        with open(index_path) as f:
            index_obj = json.load(f)
        shard_files = sorted(set(index_obj["weight_map"].values()))
        for sf in shard_files:
            state_dict.update(load_file(str(cdir / sf), device="cpu"))
    else:
        state_dict = load_file(str(cdir / "model.safetensors"), device="cpu")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # Only non-persistent buffers should ever be missing; parameter keys must match
    param_keys = {k for k, _ in model.named_parameters()}
    missing_params = [k for k in missing if k in param_keys]
    if missing_params:
        raise RuntimeError(f"Missing model parameters when loading {cdir}: {missing_params}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading {cdir}: {unexpected}")

    if dtype is not None:
        model = model.to(dtype=dtype)
    model = model.to(device=device)
    model.eval()
    return model
