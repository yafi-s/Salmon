"""Programmatically regenerate Salmon/BENCHMARKS.md from verified checkpoint eval JSON files."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt_pct(v) -> str:
    return f"{float(v)*100:.2f}%" if v is not None else "—"


def _fmt_f(v, nd: int = 4) -> str:
    return f"{float(v):.{nd}f}" if v is not None else "—"


def _fmt_elo(v) -> str:
    return f"{float(v):.0f}" if v is not None and float(v) > 0 else "—"


def main() -> None:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Salmon")
    ckpt_root = repo / "checkpoints"
    rows = []

    if ckpt_root.exists():
        for cdir in sorted(ckpt_root.iterdir()):
            if not cdir.is_dir():
                continue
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
            sfp = [m for m in matches if m.get("search_nodes", 1) > 1 and m.get("estimated_elo")]
            pos_seen = met.get("positions_seen", ev.get("positions_seen"))
            pos_str = f"{pos_seen/1e6:.1f}M" if pos_seen else "—"

            rows.append(
                {
                    "label": ev.get("label", cdir.name),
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
        "All checkpoints are evaluated on locked, zero-leakage external benchmarks:",
        "- **ChessBench AV**: Unseen Stockfish-16 action-value positions from DeepMind's ChessBench (`searchless_chess`).",
        "- **Lichess Puzzles**: DeepMind's 10,000-puzzle suite (Elo 399–2867); full-sequence exact solve rate & MLE Elo.",
        "- **Stockfish 19 Matches**: Alternating-color games across balanced ECO openings against calibrated `UCI_Elo` Stockfish 19.",
        "",
        "| Checkpoint | Params | Trained Pos | AV Top-1 | AV Top-3 | Mean WP Regret | Kendall tau | Value MAE | Puzzle Solve | Puzzle Elo | SF19 Match Elo (1-pass) | SF19 Match Elo (PUCT) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['params']} | {r['pos']} | {r['top1']} | {r['top3']} | "
            f"{r['regret']} | {r['tau']} | {r['vmae']} | {r['puz_solve']} | {r['puz_elo']} | "
            f"{r['sf1_elo']} | {r['sfp_elo']} |"
        )
    if not rows:
        lines.append("| *(pending)* | — | — | — | — | — | — | — | — | — | — | — |")

    out = repo / "BENCHMARKS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Updated {out} with {len(rows)} checkpoint(s).")


if __name__ == "__main__":
    main()
