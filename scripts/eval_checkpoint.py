"""Full standardized evaluation CLI for any Salmon checkpoint directory."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmon.engine import SalmonEngine
from salmon.eval import eval_chessbench_av, eval_puzzles, eval_stockfish_match


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to checkpoint directory")
    parser.add_argument("--label", required=True, help="Checkpoint label (e.g. v0.1-baseline)")
    parser.add_argument("--av-path", default="benchmarks/eval_sets/chessbench_av_2k.jsonl")
    parser.add_argument("--puzzles-path", default="benchmarks/eval_sets/chessbench_puzzles_2k.json")
    parser.add_argument("--openings-path", default="benchmarks/eval_sets/match_openings_60.json")
    parser.add_argument("--sf-path", default="benchmarks/stockfish/stockfish/stockfish-linux-x86-64-universal")
    parser.add_argument("--q-alpha", type=float, default=0.0)
    parser.add_argument("--sweep-q-alpha", action="store_true")
    parser.add_argument("--sf-elos", type=int, nargs="*", default=[])
    parser.add_argument("--sf-nodes", type=int, nargs="*", default=[])
    parser.add_argument("--n-openings", type=int, default=15)
    parser.add_argument("--puct-nodes", type=int, nargs="*", default=[])
    parser.add_argument("--puct-puzzles", type=int, default=0, help="Run PUCT puzzle eval on N puzzles")
    parser.add_argument("--compute-acpl", action="store_true")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--qualia-table", default=None)
    parser.add_argument("--row-id", default=None)
    args = parser.parse_args()

    engine = SalmonEngine.from_pretrained(args.ckpt, q_fusion_alpha=args.q_alpha)
    n_params = engine.model.num_parameters(trainable_only=False)

    results = {
        "label": args.label,
        "ckpt": args.ckpt,
        "num_parameters": n_params,
        "q_fusion_alpha": args.q_alpha,
    }

    # Optional Policy+Q fusion alpha sweep on ChessBench AV
    if args.sweep_q_alpha and engine.model.q_head is not None:
        sweep = {}
        best_alpha = 0.0
        best_regret = 1e9
        for a in (0.0, 0.10, 0.20, 0.35, 0.50, 0.75):
            r = eval_chessbench_av(engine, args.av_path, q_fusion_alpha=a, max_positions=1000)
            sweep[str(a)] = r
            if r["mean_wp_regret"] < best_regret:
                best_regret = r["mean_wp_regret"]
                best_alpha = a
        results["q_alpha_sweep"] = sweep
        results["best_q_alpha"] = best_alpha
        engine.q_fusion_alpha = best_alpha
        results["q_fusion_alpha"] = best_alpha
        print(f"[SWEEP] Best q_fusion_alpha={best_alpha} (regret={best_regret:.5f})")

    # 1. ChessBench Action-Value
    av = eval_chessbench_av(engine, args.av_path, q_fusion_alpha=engine.q_fusion_alpha)
    results["chessbench_av"] = av
    print(f"[AV] {args.label}: top1={av['top1_acc']*100:.2f}% top3={av['top3_acc']*100:.2f}% regret={av['mean_wp_regret']:.5f} tau={av['kendall_tau']:.4f} vMAE={av['value_mae']:.4f} illegal={av['illegal_prob_mass']*100:.3f}%")

    # 2. Puzzles (1-pass)
    pz = eval_puzzles(engine, args.puzzles_path, q_fusion_alpha=engine.q_fusion_alpha, search_nodes=1)
    results["puzzles_1pass"] = pz
    print(f"[PUZZLES 1-pass] {args.label}: solve={pz['solve_rate']*100:.2f}% Elo={pz['puzzle_elo']:.1f} CI={pz['puzzle_elo_ci95']}")

    # Optional PUCT puzzle evaluation
    if args.puct_puzzles > 0 and args.puct_nodes:
        results["puzzles_puct"] = {}
        for nodes in args.puct_nodes:
            pz_s = eval_puzzles(
                engine,
                args.puzzles_path,
                q_fusion_alpha=engine.q_fusion_alpha,
                search_nodes=nodes,
                max_puzzles=args.puct_puzzles,
            )
            results["puzzles_puct"][str(nodes)] = pz_s
            print(f"[PUZZLES PUCT-{nodes}] {args.label}: solve={pz_s['solve_rate']*100:.2f}% Elo={pz_s['puzzle_elo']:.1f}")

    # 3. Stockfish 19 Matches (1-pass + optional PUCT)
    matches = []
    for sf_elo in args.sf_elos:
        m = eval_stockfish_match(
            engine,
            args.sf_path,
            args.openings_path,
            sf_elo=sf_elo,
            n_openings=args.n_openings,
            search_nodes=1,
            q_fusion_alpha=engine.q_fusion_alpha,
            compute_acpl=args.compute_acpl,
        )
        matches.append(m)
        print(f"[MATCH 1-pass vs SF19 Elo {sf_elo}] {m['wins']}W-{m['draws']}D-{m['losses']}L score={m['score']*100:.1f}% est_elo={m['estimated_elo']} acpl={m.get('acpl')}")

    for sf_n in args.sf_nodes:
        m = eval_stockfish_match(
            engine,
            args.sf_path,
            args.openings_path,
            sf_elo=None,
            sf_nodes=sf_n,
            n_openings=args.n_openings,
            search_nodes=1,
            q_fusion_alpha=engine.q_fusion_alpha,
            compute_acpl=False,
        )
        matches.append(m)
        print(f"[MATCH 1-pass vs SF19 nodes={sf_n}] {m['wins']}W-{m['draws']}D-{m['losses']}L score={m['score']*100:.1f}%")

    for nodes in args.puct_nodes:
        for sf_elo in args.sf_elos:
            m = eval_stockfish_match(
                engine,
                args.sf_path,
                args.openings_path,
                sf_elo=sf_elo,
                n_openings=args.n_openings,
                search_nodes=nodes,
                q_fusion_alpha=engine.q_fusion_alpha,
                compute_acpl=args.compute_acpl,
            )
            matches.append(m)
            print(f"[MATCH PUCT-{nodes} vs SF19 Elo {sf_elo}] {m['wins']}W-{m['draws']}D-{m['losses']}L score={m['score']*100:.1f}% est_elo={m['estimated_elo']} acpl={m.get('acpl')}")

    results["stockfish_matches"] = matches

    out_path = Path(args.out_json) if args.out_json else (Path(args.ckpt) / "eval_full.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {out_path}")

    # Optional Qualia canonical comparison table write
    if args.qualia_table:
        import qualia

        async def _record():
            tbl = qualia.table(
                args.qualia_table,
                title="Checkpoint evaluation across ChessBench, puzzles, and Stockfish 19",
            )
            sf_1pass = [m for m in matches if m["search_nodes"] == 1 and m["estimated_elo"] is not None]
            sf_puct = [m for m in matches if m["search_nodes"] > 1 and m["estimated_elo"] is not None]
            rec = {
                "checkpoint": args.label,
                "num_parameters": int(n_params),
                "q_fusion_alpha": float(engine.q_fusion_alpha),
                "av_top1_acc": float(av["top1_acc"]),
                "av_top3_acc": float(av["top3_acc"]),
                "av_mean_wp_regret": float(av["mean_wp_regret"]),
                "av_kendall_tau": float(av["kendall_tau"]),
                "av_value_mae": float(av["value_mae"]),
                "illegal_prob_mass": float(av["illegal_prob_mass"]),
                "puzzle_solve_rate": float(pz["solve_rate"]),
                "puzzle_elo": float(pz["puzzle_elo"]),
                "sf19_elo_1pass": float(sf_1pass[-1]["estimated_elo"]) if sf_1pass else 0.0,
                "sf19_elo_puct": float(sf_puct[-1]["estimated_elo"]) if sf_puct else 0.0,
                "acpl_1pass": float(sf_1pass[-1].get("acpl", 0.0)) if sf_1pass else 0.0,
            }
            rid = args.row_id or args.label
            receipt = await tbl.write([rec], row_ids=[rid])
            await tbl.flush()
            print("Qualia table receipt:", receipt)

        asyncio.run(_record())


if __name__ == "__main__":
    main()
