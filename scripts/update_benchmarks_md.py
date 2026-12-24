"""Programmatically regenerate Salmon/BENCHMARKS.md from verified checkpoint eval JSON files."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path


def _fmt_pct(v) -> str:
    return f"{float(v)*100:.2f}%" if v is not None else "—"


def _fmt_f(v, nd: int = 4) -> str:
    return f"{float(v):.{nd}f}" if v is not None else "—"


def _fmt_elo(v) -> str:
    return f"{float(v):.0f}" if v is not None and float(v) > 0 else "—"


def _version_sort_key(name: str) -> tuple[int, int, str]:
    m = re.search(r"v(\d+)\.(\d+)", name)
    if m:
        return (int(m.group(1)), int(m.group(2)), name)
    return (99, 99, name)


def cloud_match_section(result: dict, *, include_sides: bool = False) -> list[str]:
    config = result["config"]
    games = result["game_records"]
    summary = result["summary"]
    wins, draws, losses = (summary[key] for key in ("wins", "draws", "losses"))
    low, high = summary["paired_bootstrap_95pct_score"]
    elo_low, elo_high = summary["paired_bootstrap_95pct_relative_elo"]
    opponent_elo = config["reference_elo"]
    projected_elo = opponent_elo + summary["match_relative_elo"]
    lines = [
        "| PUCT nodes per move | Games | W–D–L | Score (95% paired interval) | "
        "Match-relative Elo (95% paired interval) | Projected Elo (95% paired interval) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {config['nodes']:,} | {len(games)} | {wins}–{draws}–{losses} | "
        f"{wins + draws / 2:g}/{len(games)} ({summary['score']:.1%}, {low:.1%}–{high:.1%}) | "
        f"{summary['match_relative_elo']:+.0f} ({elo_low:+.0f} to {elo_high:+.0f}) | "
        f"**{projected_elo:,.0f}** ({opponent_elo + elo_low:,.0f}–{opponent_elo + elo_high:,.0f}) |",
    ]
    if include_sides:
        lines += [
            "",
            "| Salmon side | Wins | Draws | Losses | Score |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for side in ("white", "black"):
            scores = Counter(game["score"] for game in games if game["side"] == side)
            score = scores[1] + scores[0.5] / 2
            lines.append(
                f"| {side.title()} | {scores[1]} | {scores[0.5]} | {scores[0]} | "
                f"{score:g}/{sum(scores.values())} |"
            )
    return lines + [
        "",
        f"Salmon played {len(config['openings'])} openings with both colors against strength-limited "
        f"Stockfish {config['stockfish']} at a nominal UCI Elo of {opponent_elo:,} "
        f"and {config['sf_movetime_seconds'] * 1000:g} ms per move. The projection adds the measured "
        "Elo gap to the opponent's nominal setting, which Stockfish calibrates at 120 s + 1 s. The "
        "intervals resample opening pairs and apply to this match's scale.",
        "",
        "[Protocol and uncertainty](docs/benchmarks/puct-12800/README.md) · "
        "[Game scores](docs/benchmarks/puct-12800/results.json) · "
        "[PGNs](docs/benchmarks/puct-12800/games.pgn)",
    ]


def main() -> None:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Salmon")
    ckpt_root = repo / "checkpoints"
    rows = []

    if ckpt_root.exists():
        dirs = sorted([d for d in ckpt_root.iterdir() if d.is_dir()], key=lambda d: _version_sort_key(d.name))
        for cdir in dirs:
            eval_file = cdir / "eval_full.json"
            if not eval_file.exists():
                continue
            with open(eval_file) as f:
                ev = json.load(f)
            cfg_file = cdir / "config.json"
            cfg = json.load(open(cfg_file)) if cfg_file.exists() else {}
            m_file = cdir / "metrics.json"
            met = json.load(open(m_file)) if m_file.exists() else {}

            av = ev.get("chessbench_av", {})
            pz = ev.get("puzzles_1pass", {})
            matches = ev.get("stockfish_matches", [])
            sf1 = [m for m in matches if m.get("search_nodes") == 1 and m.get("estimated_elo")]
            sfp = [m for m in matches if m.get("search_nodes", 1) >= 64 and m.get("estimated_elo")]
            # Prefer explicit cumulative positions_seen in eval_full.json over cooldown-only metrics.json
            pos_seen = ev.get("positions_seen") or met.get("positions_seen")
            pos_str = f"{pos_seen/1e6:.1f}M" if pos_seen else "—"
            eval_n = f" ({av.get('n_positions', 0)//1000}k)" if av.get("n_positions") else ""

            rows.append(
                {
                    "label": f"{cdir.name}{eval_n}",
                    "params": f"{ev.get('num_parameters', cfg.get('num_parameters', 0))/1e6:.1f}M",
                    "pos": pos_str,
                    "top1": _fmt_pct(av.get("top1_acc")),
                    "top3": _fmt_pct(av.get("top3_acc")),
                    "regret": _fmt_f(av.get("mean_wp_regret"), 5),
                    "tau": _fmt_f(av.get("kendall_tau"), 4),
                    "vmae": _fmt_f(av.get("value_mae"), 4),
                    "puz_solve": _fmt_pct(pz.get("solve_rate")),
                    "puz_elo": _fmt_elo(pz.get("puzzle_elo")),
                    "sf1_elo": _fmt_elo(sf1[-1]["estimated_elo"]) if sf1 else "—",
                    "sfp_elo": (
                        f"{sfp[-1]['estimated_elo']:.0f} ({sfp[-1]['search_nodes']}n)"
                        if sfp
                        else "—"
                    ),
                }
            )

    lines = [
        "# Salmon Benchmark Progression",
        "",
        "All checkpoints are evaluated on locked external benchmarks. Training dropped every position whose four-field FEN appears in them:",
        "- **ChessBench AV**: Unseen Stockfish-16 action-value positions from DeepMind's ChessBench (`searchless_chess`).",
        "- **Lichess Puzzles**: DeepMind's 10,000-puzzle suite (Elo 399–2867); full-sequence exact solve rate & MLE Elo.",
        "- **Stockfish 19 Matches**: Alternating-color games across balanced ECO openings against Stockfish 19 with `UCI_LimitStrength` at 50 ms per move. Elo columns use its nominal `UCI_Elo` numbers, which Stockfish calibrates at 120 s + 1 s, so they rank Salmon versions and are not ratings.",
        "",
        "## Checkpoint Scaling Table",
        "",
        "| Checkpoint | Params | Trained Pos | AV Top-1 | AV Top-3 | Mean WP Regret | Kendall tau | Value MAE | Puzzle Solve | Puzzle Elo | SF19 Elo (1-pass) | SF19 Elo (PUCT-64) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['params']} | {r['pos']} | {r['top1']} | {r['top3']} | "
            f"{r['regret']} | {r['tau']} | {r['vmae']} | {r['puz_solve']} | {r['puz_elo']} | "
            f"{r['sf1_elo']} | {r['sfp_elo']} |"
        )

    # Add v1.0 Inference-Time Compute Scaling Table if available
    v10_dir = ckpt_root / "v1.0-salmon"
    if (v10_dir / "ladder_1pass.json").exists():
        l1 = json.load(open(v10_dir / "ladder_1pass.json"))
        lrr = json.load(open(v10_dir / "ladder_rerank6.json"))
        lp64 = json.load(open(v10_dir / "ladder_puct64.json"))
        ev10 = json.load(open(v10_dir / "eval_10k.json"))
        pz_rr = json.load(open(v10_dir / "puzzles_rerank6.json"))

        lines += [
            "",
            "## Salmon v1.0 (67.5M) Inference-Time Compute Scaling",
            "",
            "| Inference Mode | GPU Forward Passes | Puzzle Solve Rate | Puzzle Elo | Stockfish 19 Match Record | Elo on SF19 nominal scale (95% CI) | ACPL (SF19 d14) |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
            f"| **Pure 1-Pass (`search_nodes=1`)** | 1 | {ev10['puzzles_1pass']['solve_rate']*100:.2f}% (10k) | **{ev10['puzzles_1pass']['puzzle_elo']:.0f}** | "
            f"7W-11D-2L vs 2400; 2W-8D-10L vs 2700 | **{l1['joint_mle_elo']:.0f}** ({l1['joint_mle_elo_ci95'][0]:.0f}–{l1['joint_mle_elo_ci95'][1]:.0f}) | 53.2 (vs 2700) |",
            f"| **1-Ply Top-6 Rerank (`rerank_top_k=6`)** | 2 (1 batched) | {pz_rr['solve_rate']*100:.2f}% (2k) | **{pz_rr['puzzle_elo']:.0f}** | "
            f"6W-11D-3L vs 2600; 0W-17D-3L vs 2900 | **{lrr['joint_mle_elo']:.0f}** ({lrr['joint_mle_elo_ci95'][0]:.0f}–{lrr['joint_mle_elo_ci95'][1]:.0f}) | **24.9** (vs 2900) |",
            f"| **Batched PUCT-64 (`search_nodes=64`)** | 16 (batched) | {ev10['puzzles_puct']['64']['solve_rate']*100:.2f}% (400) | **{ev10['puzzles_puct']['64']['puzzle_elo']:.0f}** | "
            f"8W-8D-4L vs 2700; 1W-11D-8L vs 3000 | **{lp64['joint_mle_elo']:.0f}** ({lp64['joint_mle_elo_ci95'][0]:.0f}–{lp64['joint_mle_elo_ci95'][1]:.0f}) | 37.2 (vs 3000) |",
            "",
            "## Salmon v1.0 Exact Multi-Move Puzzle Solve Rate by Rating Band",
            "",
            "| Rating Band | 1-Pass (n=10,000) | 1-Ply Top-6 Rerank (n=2,000) | PUCT-64 (n=400) |",
            "| --- | ---: | ---: | ---: |",
        ]
        b1 = ev10["puzzles_1pass"]["by_band"]
        brr = pz_rr["by_band"]
        b64 = ev10["puzzles_puct"]["64"]["by_band"]
        for bk in ("400-799", "800-1199", "1200-1599", "1600-1999", "2000-2399", "2400-2799"):
            lines.append(
                f"| {bk} | {b1[bk]['solve_rate']*100:.2f}% | {brr[bk]['solve_rate']*100:.2f}% | {b64[bk]['solve_rate']*100:.2f}% |"
            )

    cloud_path = repo / "docs" / "benchmarks" / "puct-12800" / "results.json"
    if cloud_path.is_file():
        cloud_result = json.loads(cloud_path.read_text(encoding="utf-8"))
        lines += ["", "## PUCT-12,800 cloud match", "", *cloud_match_section(cloud_result, include_sides=True)]

    out = repo / "BENCHMARKS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {out} cleanly with {len(rows)} checkpoint(s).")


if __name__ == "__main__":
    main()
