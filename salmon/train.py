"""High-throughput BF16 training engine for Salmon Chessformer with EMA/SWA,
threaded batch prefetching, live Qualia table logging, and automated eval/checkpointing.
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from .checkpoint import load_checkpoint, save_checkpoint
from .data import PackedShardPool
from .engine import SalmonEngine
from .eval import eval_chessbench_av, eval_puzzles
from .losses import LossWeights, compute_salmon_loss
from .model import SalmonConfig, SalmonModel
from .muon import MuonAdamW


@dataclass
class TrainConfig:
    run_name: str = "salmon_v0.1"
    output_dir: str = "runs/salmon_v0.1"
    export_ckpt_dir: Optional[str] = None
    total_steps: int = 2000
    batch_size: int = 2048
    grad_accum: int = 1
    optimizer: str = "adamw"  # "adamw" or "muon"
    lr: float = 1.5e-3
    lr_muon: float = 0.015
    min_lr: float = 1.0e-4
    warmup_steps: int = 200
    weight_decay: float = 0.02
    beta1: float = 0.9
    beta2: float = 0.96
    grad_clip: float = 2.0
    use_bf16: bool = True
    use_compile: bool = True
    ema_decay: float = 0.998
    ema_start_step: int = 500
    puzzle_mix_ratio: float = 0.12
    log_every: int = 50
    eval_every: int = 1000
    save_every: int = 2000
    seed: int = 42
    init_from: Optional[str] = None
    qualia_table_name: Optional[str] = None
    qualia_table_title: Optional[str] = None
    eval_av_path: Optional[str] = None
    eval_puzzles_path: Optional[str] = None
    eval_av_max: int = 2000
    eval_puzzles_max: int = 2000
    milestone_steps: Optional[List[int]] = None
    milestone_callback: Optional[str] = None


class _PrefetchPool:
    """Background thread prefetcher that keeps GPU-pinned batches ready with zero idle time."""

    def __init__(self, pool: PackedShardPool, batch_size: int, device: torch.device, maxsize: int = 4):
        self.pool = pool
        self.batch_size = batch_size
        self.device = device
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.err: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self) -> None:
        try:
            while not self.stop_event.is_set():
                batch = self.pool.next_batch(self.batch_size, self.device)
                while not self.stop_event.is_set():
                    try:
                        self.q.put(batch, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self.err = e

    def next_batch(self) -> Dict[str, torch.Tensor]:
        while True:
            if self.err is not None:
                raise self.err
            try:
                return self.q.get(timeout=0.5)
            except queue.Empty:
                continue

    def close(self) -> None:
        self.stop_event.set()
        # Drain queue so worker exits promptly
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=2.0)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_optimizer(model: SalmonModel, cfg: TrainConfig, device: torch.device) -> torch.optim.Optimizer:
    if cfg.optimizer == "muon":
        opt = MuonAdamW(
            model,
            lr_muon=cfg.lr_muon,
            lr_adam=cfg.lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            adam_betas=(cfg.beta1, cfg.beta2),
            weight_decay_muon=0.01,
            weight_decay_adam=cfg.weight_decay,
        )
        print(f"  [MuonAdamW] muon_params={opt.muon_param_count:,} (lr={cfg.lr_muon}) | adam_params={opt.adam_param_count:,} (lr={cfg.lr})")
        return opt

    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "norm" not in name.lower():
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        groups,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
        fused=use_fused,
    )


@torch.no_grad()
def _update_ema(ema_model: SalmonModel, live_model: SalmonModel, decay: float) -> None:
    src = live_model._orig_mod if hasattr(live_model, "_orig_mod") else live_model
    for p_ema, p_live in zip(ema_model.parameters(), src.parameters()):
        p_ema.data.lerp_(p_live.data.to(p_ema.dtype), 1.0 - decay)


def train_salmon(
    model_cfg: SalmonConfig,
    train_cfg: TrainConfig,
    loss_weights: LossWeights,
    eval_shard_paths: Sequence[str],
    puzzle_shard_paths: Sequence[str] = (),
    on_milestone: Optional[Callable[[int, SalmonModel, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run full training loop with live telemetry, EMA, eval checkpoints, and NaN safety."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    if train_cfg.init_from is not None:
        base_model = load_checkpoint(train_cfg.init_from, device=device, dtype=torch.float32)
        base_model.cfg.version = model_cfg.version
        base_model.cfg.description = model_cfg.description
        model_cfg = base_model.cfg
    else:
        base_model = SalmonModel(model_cfg).to(device=device)

    n_params = base_model.num_parameters()
    print(f"[{train_cfg.run_name}] Model params: {n_params:,} | device={device} | bf16={train_cfg.use_bf16}")

    # EMA shadow copy in float32 on device
    ema_model = copy.deepcopy(base_model).to(device=device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = _build_optimizer(base_model, train_cfg, device)

    if train_cfg.use_compile and device.type == "cuda":
        print(f"[{train_cfg.run_name}] Compiling model with torch.compile...")
        train_model = torch.compile(base_model, mode="default")
    else:
        train_model = base_model

    pool = PackedShardPool(
        eval_shard_paths=eval_shard_paths,
        puzzle_shard_paths=puzzle_shard_paths,
        puzzle_mix_ratio=train_cfg.puzzle_mix_ratio,
        seed=train_cfg.seed,
    )
    print(
        f"[{train_cfg.run_name}] ShardPool: {pool.total_eval:,} eval pos + "
        f"{pool.total_puzzle:,} puzzle pos (mix={pool.puzzle_mix_ratio:.2f})"
    )

    # Optional Qualia live table handles (separate fixed-schema tables for train steps & eval curves)
    q_table = None
    q_eval_table = None
    if train_cfg.qualia_table_name:
        try:
            import qualia
            q_table = qualia.table(
                train_cfg.qualia_table_name,
                title=train_cfg.qualia_table_title or "Training loss and throughput curves",
            )
            q_eval_table = qualia.table(
                f"{train_cfg.qualia_table_name}-eval",
                title="Periodic ChessBench and puzzle evaluation curves",
            )
        except Exception as e:
            print(f"[warn] Could not initialize qualia.table: {e}")

    async def _write_qualia_rows(tbl, rows: List[Dict[str, Any]]) -> None:
        if tbl is not None and rows:
            try:
                await tbl.write(rows)
                await tbl.flush()
            except Exception as e:
                print(f"[warn] qualia.table write failed: {e}")

    prefetcher = _PrefetchPool(pool, batch_size=train_cfg.batch_size, device=device, maxsize=4)
    use_amp = train_cfg.use_bf16 and (device.type == "cuda")

    best_eval_metric = -1.0
    eval_history: List[Dict[str, Any]] = []
    positions_seen = 0
    nan_streak = 0
    t_start = time.time()
    t_window = t_start
    pos_window = 0
    accum_metrics: Dict[str, float] = {}
    accum_count = 0
    milestone_set = set(train_cfg.milestone_steps or [])

    def run_eval(step_num: int, use_ema_weights: bool) -> Dict[str, Any]:
        eval_mod = ema_model if use_ema_weights else base_model
        eval_mod.eval()
        eng = SalmonEngine(eval_mod, device=device, use_bf16=use_amp)
        res: Dict[str, Any] = {
            "step": step_num,
            "positions_seen": positions_seen,
            "used_ema": use_ema_weights,
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        if train_cfg.eval_av_path:
            res["chessbench_av"] = eval_chessbench_av(
                eng,
                train_cfg.eval_av_path,
                batch_size=256,
                max_positions=train_cfg.eval_av_max,
            )
        if train_cfg.eval_puzzles_path:
            res["puzzles"] = eval_puzzles(
                eng,
                train_cfg.eval_puzzles_path,
                batch_size=256,
                search_nodes=1,
                max_puzzles=train_cfg.eval_puzzles_max,
            )
        return res

    pbar = tqdm(range(1, train_cfg.total_steps + 1), desc=train_cfg.run_name, dynamic_ncols=True)
    try:
        for step in pbar:
            train_model.train()
            lr = _cosine_lr(
                step - 1,
                train_cfg.total_steps,
                train_cfg.warmup_steps,
                train_cfg.lr,
                train_cfg.min_lr,
            )
            if isinstance(optimizer, MuonAdamW):
                optimizer.set_lr_scale(lr / max(train_cfg.lr, 1e-12))
            else:
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_metrics: Dict[str, float] = {}

            for micro in range(train_cfg.grad_accum):
                batch = prefetcher.next_batch()
                positions_seen += int(batch["squares"].shape[0])
                pos_window += int(batch["squares"].shape[0])

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    outputs = train_model(
                        batch["squares"],
                        batch["meta"],
                        batch["ep_sq"],
                        return_aux=model_cfg.use_pv_heads,
                    )
                    loss, m = compute_salmon_loss(outputs, batch, loss_weights)
                    loss = loss / float(train_cfg.grad_accum)

                if not torch.isfinite(loss):
                    nan_streak += 1
                    print(f"[WARN] Non-finite loss at step {step} (streak={nan_streak}): {m}")
                    break

                loss.backward()
                for k, v in m.items():
                    step_metrics[k] = step_metrics.get(k, 0.0) + v / float(train_cfg.grad_accum)

            if nan_streak >= 5:
                print(f"[ERROR] Persistent non-finite losses at step {step}; stopping cleanly.")
                break
            if not step_metrics or not math.isfinite(step_metrics.get("loss_total", float("nan"))):
                optimizer.zero_grad(set_to_none=True)
                continue
            nan_streak = 0

            grad_norm = float(torch.nn.utils.clip_grad_norm_(base_model.parameters(), train_cfg.grad_clip).item())
            optimizer.step()

            # EMA update
            if step == train_cfg.ema_start_step:
                ema_model.load_state_dict(base_model.state_dict())
            elif step > train_cfg.ema_start_step:
                _update_ema(ema_model, base_model, train_cfg.ema_decay)

            step_metrics["grad_norm"] = grad_norm
            for k, v in step_metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v
            accum_count += 1

            # Logging
            if step % train_cfg.log_every == 0 or step == 1 or step == train_cfg.total_steps:
                now = time.time()
                dt = max(now - t_window, 1e-3)
                pos_per_sec = pos_window / dt
                avg_m = {k: round(v / max(1, accum_count), 5) for k, v in accum_metrics.items()}
                row = {
                    "run": str(train_cfg.run_name),
                    "step": int(step),
                    "positions_m": float(round(positions_seen / 1e6, 4)),
                    "lr": float(lr),
                    "pos_per_sec": float(round(pos_per_sec, 1)),
                    "elapsed_min": float(round((now - t_start) / 60.0, 2)),
                    "loss_total": float(avg_m.get("loss_total", 0.0)),
                    "loss_policy": float(avg_m.get("loss_policy", 0.0)),
                    "loss_soft_kl": float(avg_m.get("loss_soft_kl", 0.0)),
                    "loss_val_hl": float(avg_m.get("loss_val_hl", 0.0)),
                    "loss_wdl": float(avg_m.get("loss_wdl", 0.0)),
                    "loss_q": float(avg_m.get("loss_q", 0.0)),
                    "loss_pv2": float(avg_m.get("loss_pv2", 0.0)),
                    "loss_pv3": float(avg_m.get("loss_pv3", 0.0)),
                    "top1_acc": float(avg_m.get("top1_acc", 0.0)),
                    "val_mae": float(avg_m.get("val_mae", 0.0)),
                    "q_mae": float(avg_m.get("q_mae", 0.0)),
                    "grad_norm": float(avg_m.get("grad_norm", 0.0)),
                }
                with open(log_path, "a") as lf:
                    lf.write(json.dumps(row) + "\n")
                if q_table is not None:
                    asyncio.run(_write_qualia_rows(q_table, [row]))
                pbar.set_postfix(
                    loss=f"{avg_m.get('loss_total', 0):.3f}",
                    pol=f"{avg_m.get('loss_policy', 0):.3f}",
                    top1=f"{avg_m.get('top1_acc', 0)*100:.1f}%",
                    vmae=f"{avg_m.get('val_mae', 0):.3f}",
                    sps=f"{pos_per_sec:.0f}",
                )
                accum_metrics = {}
                accum_count = 0
                t_window = now
                pos_window = 0

            # Periodic Evaluation & Checkpoint
            is_eval_step = (step % train_cfg.eval_every == 0) or (step == train_cfg.total_steps) or (step in milestone_set)
            if is_eval_step:
                use_ema_now = step > train_cfg.ema_start_step
                ev = run_eval(step, use_ema_weights=use_ema_now)
                eval_history.append(ev)

                # Print crisp summary
                av = ev.get("chessbench_av", {})
                pz = ev.get("puzzles", {})
                print(
                    f"\n[EVAL {train_cfg.run_name} @ step {step} | {positions_seen/1e6:.2f}M pos | ema={use_ema_now}] "
                    f"AV top1={av.get('top1_acc', 0)*100:.2f}% top3={av.get('top3_acc', 0)*100:.2f}% "
                    f"regret={av.get('mean_wp_regret', 0):.4f} tau={av.get('kendall_tau', 0):.4f} "
                    f"vMAE={av.get('value_mae', 0):.4f} | "
                    f"Puzzles solve={pz.get('solve_rate', 0)*100:.2f}% Elo={pz.get('puzzle_elo', 0):.0f}"
                )

                with open(out_dir / "eval_history.json", "w") as ef:
                    json.dump(eval_history, ef, indent=2)

                if q_eval_table is not None:
                    eval_row = {
                        "run": str(train_cfg.run_name),
                        "step": int(step),
                        "positions_m": float(round(positions_seen / 1e6, 4)),
                        "eval_top1": float(av.get("top1_acc", 0.0)),
                        "eval_top3": float(av.get("top3_acc", 0.0)),
                        "eval_wp_regret": float(av.get("mean_wp_regret", 0.0)),
                        "eval_kendall_tau": float(av.get("kendall_tau", 0.0)),
                        "eval_value_mae": float(av.get("value_mae", 0.0)),
                        "eval_illegal_mass": float(av.get("illegal_prob_mass", 0.0)),
                        "eval_puzzle_solve": float(pz.get("solve_rate", 0.0)),
                        "eval_puzzle_elo": float(pz.get("puzzle_elo", 0.0)),
                    }
                    asyncio.run(_write_qualia_rows(q_eval_table, [eval_row]))

                # Track best checkpoint by puzzle Elo + AV top1 composite
                score_metric = float(pz.get("puzzle_elo", 0.0)) + 1000.0 * float(av.get("top1_acc", 0.0))
                save_mod = ema_model if use_ema_now else base_model
                if score_metric >= best_eval_metric:
                    best_eval_metric = score_metric
                    save_checkpoint(save_mod, out_dir / "best_ckpt", metrics=ev, dtype=torch.bfloat16)

                if step in milestone_set and on_milestone is not None:
                    on_milestone(step, save_mod, ev)

            if step % train_cfg.save_every == 0 or step == train_cfg.total_steps:
                # Save resumable full-precision training state locally (in gitignored runs/)
                torch.save(
                    {
                        "step": step,
                        "positions_seen": positions_seen,
                        "model": base_model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_cfg": model_cfg.to_dict(),
                        "train_cfg": asdict(train_cfg),
                    },
                    out_dir / "resume_state.pt",
                )
    finally:
        prefetcher.close()

    # Export final model (preferring EMA if warmed up)
    final_mod = ema_model if train_cfg.total_steps > train_cfg.ema_start_step else base_model
    final_eval = eval_history[-1] if eval_history else {}
    export_dir = Path(train_cfg.export_ckpt_dir) if train_cfg.export_ckpt_dir else (out_dir / "final_ckpt")
    ckpt_info = save_checkpoint(final_mod, export_dir, metrics=final_eval, dtype=torch.bfloat16)

    summary = {
        "run_name": train_cfg.run_name,
        "num_parameters": n_params,
        "positions_seen": positions_seen,
        "elapsed_sec": round(time.time() - t_start, 2),
        "final_eval": final_eval,
        "checkpoint": ckpt_info,
    }
    with open(out_dir / "summary.json", "w") as sf:
        json.dump(summary, sf, indent=2)
    return summary
