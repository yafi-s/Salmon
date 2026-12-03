"""CLI training runner for Salmon Chessformer experiments, ablations, and flagship scaling."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmon.checkpoint import save_checkpoint
from salmon.losses import LossWeights
from salmon.model import SalmonConfig
from salmon.train import TrainConfig, train_salmon


PRESETS = {
    "small": dict(
        d_model=256,
        n_layers=8,
        n_heads=8,
        d_ff=768,
        d_policy=64,
        d_q=64,
        d_pv_aux=32,
        global_embed_channels=32,
        smolgen_compress=24,
        smolgen_hidden=192,
        smolgen_gen=192,
    ),
    "medium": dict(
        d_model=384,
        n_layers=12,
        n_heads=12,
        d_ff=1152,
        d_policy=96,
        d_q=96,
        d_pv_aux=48,
        global_embed_channels=32,
        smolgen_compress=32,
        smolgen_hidden=256,
        smolgen_gen=256,
    ),
    "flagship": dict(
        d_model=512,
        n_layers=16,
        n_heads=16,
        d_ff=1536,
        d_policy=128,
        d_q=128,
        d_pv_aux=64,
        global_embed_channels=32,
        smolgen_compress=32,
        smolgen_hidden=256,
        smolgen_gen=256,
    ),
    "large": dict(
        d_model=640,
        n_layers=16,
        n_heads=20,
        d_ff=1792,
        d_policy=128,
        d_q=128,
        d_pv_aux=64,
        global_embed_channels=32,
        smolgen_compress=32,
        smolgen_hidden=256,
        smolgen_gen=256,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="small")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--data-dir", default="data/packed")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr", type=float, default=1.0e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--ema-start", type=int, default=500)
    parser.add_argument("--puzzle-mix", type=float, default=0.12)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--no-compile", action="store_true")

    # Architecture & loss ablation switches
    parser.add_argument("--no-smolgen", action="store_true")
    parser.add_argument("--no-ma-gating", action="store_true")
    parser.add_argument("--no-rel-pos", action="store_true")
    parser.add_argument("--no-q-head", action="store_true")
    parser.add_argument("--no-pv-heads", action="store_true")
    parser.add_argument("--no-soft-kl", action="store_true")
    parser.add_argument("--soft-kl-weight", type=float, default=0.5)
    parser.add_argument("--q-weight", type=float, default=0.6)
    parser.add_argument("--pv2-weight", type=float, default=0.15)
    parser.add_argument("--pv3-weight", type=float, default=0.08)
    parser.add_argument("--val-weight", type=float, default=1.0)
    parser.add_argument("--wdl-weight", type=float, default=0.25)

    # Telemetry & milestone checkpoints
    parser.add_argument("--qualia-table", default=None)
    parser.add_argument("--qualia-title", default=None)
    parser.add_argument("--eval-av", default="benchmarks/eval_sets/chessbench_av_2k.jsonl")
    parser.add_argument("--eval-puzzles", default="benchmarks/eval_sets/chessbench_puzzles_2k.json")
    parser.add_argument("--milestones", type=int, nargs="*", default=[])
    parser.add_argument("--milestone-prefix", default=None)

    args = parser.parse_args()

    eval_shards = sorted(glob.glob(str(Path(args.data_dir) / "lichess_eval_*.bin")))
    if not eval_shards:
        raise FileNotFoundError(f"No lichess_eval_*.bin shards found in {args.data_dir}")
    puz_shards = sorted(glob.glob(str(Path(args.data_dir) / "lichess_puzzles*.bin")))

    m_kwargs = dict(PRESETS[args.preset])
    m_kwargs.update(
        use_smolgen=not args.no_smolgen,
        use_ma_gating=not args.no_ma_gating,
        use_rel_pos_2d=not args.no_rel_pos,
        use_q_head=not args.no_q_head,
        use_pv_heads=not args.no_pv_heads,
        version=args.version,
        description=args.description,
    )
    model_cfg = SalmonConfig(**m_kwargs)

    loss_weights = LossWeights(
        policy_ce=1.0,
        multipv_soft_kl=0.0 if args.no_soft_kl else args.soft_kl_weight,
        value_hl_gauss=args.val_weight,
        value_wdl=args.wdl_weight,
        q_bce=0.0 if args.no_q_head else args.q_weight,
        pv2_ce=0.0 if args.no_pv_heads else args.pv2_weight,
        pv3_ce=0.0 if args.no_pv_heads else args.pv3_weight,
    )

    train_cfg = TrainConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        export_ckpt_dir=args.export_dir,
        total_steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        use_compile=not args.no_compile,
        ema_decay=args.ema_decay,
        ema_start_step=args.ema_start,
        puzzle_mix_ratio=args.puzzle_mix if puz_shards else 0.0,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
        init_from=args.init_from,
        qualia_table_name=args.qualia_table,
        qualia_table_title=args.qualia_title,
        eval_av_path=args.eval_av,
        eval_puzzles_path=args.eval_puzzles,
        milestone_steps=args.milestones,
    )

    def _on_milestone(step: int, model, ev: dict) -> None:
        if args.milestone_prefix:
            mdir = Path(f"{args.milestone_prefix}_step{step}")
            save_checkpoint(model, mdir, metrics=ev)
            print(f"[MILESTONE] Saved {mdir}")

    summary = train_salmon(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        loss_weights=loss_weights,
        eval_shard_paths=eval_shards,
        puzzle_shard_paths=puz_shards,
        on_milestone=_on_milestone if args.milestone_prefix else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
