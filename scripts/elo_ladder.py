"""Multi-opponent Stockfish 19 Elo ladder with joint MLE Elo estimation and 95% CI."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmon.engine import SalmonEngine
from salmon.eval import eval_stockfish_match


def joint_mle_elo(matches: list[dict]) -> tuple[float, float, float]:
    """Solve joint logistic MLE Elo across all opponent Elo buckets with Fisher 95% CI."""
    elos = []
    games = []
    scores = []
    for m in matches:
        opp_str = m["opponent"]
        if not opp_str.startswith("Stockfish19_Elo"):
            continue
        opp_elo = float(opp_str.replace("Stockfish19_Elo", ""))
        g = float(m["games"])
        s = float(m["wins"]) + 0.5 * float(m["draws"])
        elos.append(opp_elo)
        games.append(g)
        scores.append(s)

    if not elos:
        return 0.0, 0.0, 0.0

    r = np.asarray(elos, dtype=np.float64)
    n = np.asarray(games, dtype=np.float64)
    total_s = float(sum(scores))
    total_n = float(sum(games))
    # Regularize extreme 0% or 100% by 0.5 game to avoid +/- infinity
    if total_s <= 0.25:
        total_s = 0.5
    elif total_s >= total_n - 0.25:
        total_s = total_n - 0.5

    lo, hi = 500.0, 4000.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        expected = (n / (1.0 + np.power(10.0, (r - mid) / 400.0))).sum()
        if expected < total_s:
            lo = mid
        else:
            hi = mid
    est = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.power(10.0, (r - est) / 400.0))
    c = math.log(10.0) / 400.0
    info = (c * c) * float((n * p * (1.0 - p)).sum())
    se = 1.0 / math.sqrt(max(info, 1e-12))
    return float(est), float(est - 1.96 * se), float(est + 1.96 * se)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--sf-path", default="benchmarks/stockfish/stockfish/stockfish-linux-x86-64-universal")
    parser.add_argument("--openings-path", default="benchmarks/eval_sets/match_openings_60.json")
    parser.add_argument("--elos", type=int, nargs="+", required=True)
    parser.add_argument("--n-openings", type=int, default=20)
    parser.add_argument("--search-nodes", type=int, default=1)
    parser.add_argument("--rerank-top-k", type=int, default=0)
    parser.add_argument("--q-alpha", type=float, default=0.0)
    parser.add_argument("--compute-acpl", action="store_true")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    engine = SalmonEngine.from_pretrained(args.ckpt, q_fusion_alpha=args.q_alpha)
    matches = []
    for idx, elo in enumerate(args.elos):
        m = eval_stockfish_match(
            engine,
            args.sf_path,
            args.openings_path,
            sf_elo=elo,
            n_openings=args.n_openings,
            search_nodes=args.search_nodes,
            rerank_top_k=args.rerank_top_k,
            q_fusion_alpha=args.q_alpha,
            compute_acpl=(args.compute_acpl and idx == len(args.elos) // 2),
        )
        matches.append(m)
        print(
            f"[LADDER nodes={args.search_nodes} vs SF19 {elo}] "
            f"{m['wins']}W-{m['draws']}D-{m['losses']}L score={m['score']*100:.1f}% "
            f"est={m['estimated_elo']} acpl={m.get('acpl')}"
        )

    joint_elo, lo, hi = joint_mle_elo(matches)
    out = {
        "ckpt": args.ckpt,
        "search_nodes": args.search_nodes,
        "q_fusion_alpha": args.q_alpha,
        "joint_mle_elo": round(joint_elo, 1),
        "joint_mle_elo_ci95": [round(lo, 1), round(hi, 1)],
        "matches": matches,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"JOINT MLE ELO (nodes={args.search_nodes}): {joint_elo:.1f} (95% CI [{lo:.1f}, {hi:.1f}])")


if __name__ == "__main__":
    main()
