"""Render the inference ladder and cloud match from the committed benchmark JSON.

Run with python scripts/render_inference_benchmarks.py (requires matplotlib).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
INK = "#17282e"
MUTED = "#455a61"
GRID = "#dce5e6"
MODE_COLORS = ("#3374ac", "#337f5d", "#c16c23")
MATCH_COLORS = ("#28776b", "#c0cdd2")
MODES = ("Single pass", "Top-6 rerank", "PUCT-64")


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def panels(title: str, subtitle: str, footer: str):
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 4.45), dpi=150)
    figure.subplots_adjust(left=0.114, right=0.97, top=0.70, bottom=0.23, wspace=0.35)
    figure.text(0.055, 0.933, title, color=INK, fontsize=21, weight="bold")
    figure.text(0.055, 0.858, subtitle, color=MUTED, fontsize=11)
    figure.text(0.055, 0.053, footer, color=MUTED, fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10, pad=6)
    return figure, axes


def render_ladder() -> None:
    file_stems = ("ladder_1pass", "ladder_rerank6", "ladder_puct64")
    records = [read_json(f"checkpoints/v1.0-salmon/{stem}.json") for stem in file_stems]
    figure, (elo_ax, acpl_ax) = panels(
        "Salmon v1.0 inference benchmarks",
        "67.5M parameters  •  40 games per mode across two Stockfish 19 opponent settings",
        "Whiskers show 95% sampling intervals. Stockfish ran at 50 ms per move; its UCI_Elo scale is calibrated at 120 s + 1 s.",
    )
    elo_ax.set_title("Elo on Stockfish 19's nominal scale", loc="left", color=INK, fontsize=14, pad=12)
    elo_ax.set_xlim(2325, 3050)
    elo_ax.set_xlabel("Estimated Elo", color=MUTED)
    elo_ax.set_yticks(range(3), MODES)
    acpl_ax.set_title("Average centipawn loss", loc="left", color=INK, fontsize=14, pad=12)
    acpl_ax.set_xlim(0, 72)
    acpl_ax.set_xlabel("Centipawns • Stockfish 19 depth 14", color=MUTED)
    acpl_ax.set_yticks(range(3), MODES)
    for ax in (elo_ax, acpl_ax):
        ax.set_ylim(2.54, -0.54)
    for row, (record, color) in enumerate(zip(records, MODE_COLORS)):
        elo = record["joint_mle_elo"]
        low, high = record["joint_mle_elo_ci95"]
        elo_ax.errorbar(elo, row, xerr=[[elo - low], [high - elo]], fmt="o",
                        color=color, markersize=8, capsize=4, linewidth=2.1)
        elo_ax.text(high + 18, row, f"{elo:.0f}", va="center", color=INK,
                    fontsize=11, weight="bold")
        match = next(item for item in reversed(record["matches"]) if "acpl" in item)
        acpl = match["acpl"]
        opponent = match["opponent"].removeprefix("Stockfish19_Elo")
        acpl_ax.barh(row, acpl, height=0.52, color=color)
        acpl_ax.text(acpl + 2, row, f"{acpl:.1f} vs {opponent}", va="center",
                     color=INK, fontsize=10, weight="bold")
    figure.savefig(ROOT / "assets" / "salmon_inference_compute_scaling.png", facecolor="white")
    plt.close(figure)


def render_cloud_match() -> None:
    result = read_json("docs/benchmarks/puct-12800/results.json")
    config = result["config"]
    games = result["game_records"]
    summary = result["summary"]
    game_count = len(games)
    figure, (record_ax, score_ax) = panels(
        f"Salmon PUCT-{config['nodes']:,} cloud match",
        f"Stockfish {config['stockfish']}  •  nominal UCI Elo {config['reference_elo']:,}  •  "
        f"{config['sf_movetime_seconds'] * 1000:g} ms per opponent move",
        f"{game_count} games across {len(config['openings'])} opening pairs. "
        "Draws count as half a point. The interval resamples opening pairs.",
    )
    record_ax.set_title("Game results by color", loc="left", color=INK, fontsize=14, pad=12)
    sides = ("white", "black")
    side_counts = [Counter(game["score"] for game in games if game["side"] == side) for side in sides]
    record_ax.set_yticks(range(2), [side.title() for side in sides])
    record_ax.set_ylim(1.55, -0.55)
    record_ax.set_xlim(0, max(sum(counts.values()) for counts in side_counts))
    record_ax.set_xlabel("Games", color=MUTED)
    wins = [counts[1] for counts in side_counts]
    draws = [counts[0.5] for counts in side_counts]
    losses = [counts[0] for counts in side_counts]
    record_ax.barh(range(2), wins, height=0.50, color=MATCH_COLORS[0])
    record_ax.barh(range(2), draws, left=wins, height=0.50, color=MATCH_COLORS[1])
    if any(losses):
        record_ax.barh(range(2), losses, left=[w + d for w, d in zip(wins, draws)],
                       height=0.50, color="#b84d5a")
    for row, (w, d, loss) in enumerate(zip(wins, draws, losses)):
        for count, start, color, label in (
            (w, 0, "white", "W"), (d, w, INK, "D"), (loss, w + d, "white", "L")
        ):
            if count:
                record_ax.text(start + count / 2, row, f"{count} {label}",
                               color=color, fontsize=11, weight="bold", va="center", ha="center")

    score = summary["score"]
    low, high = summary["paired_bootstrap_95pct_score"]
    score_ax.set_title("Match score and 95% interval", loc="left", color=INK, fontsize=14, pad=12)
    score_ax.set_xlim(0.45, 1)
    score_ax.set_ylim(-0.42, 0.78)
    score_ax.set_yticks([])
    score_ax.xaxis.set_major_formatter(PercentFormatter(1))
    score_ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1])
    score_ax.set_xlabel("Share of possible points", color=MUTED)
    score_ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
    score_ax.text(0.508, 0.64, "Even", color=MUTED, fontsize=9)
    score_ax.errorbar(score, 0.25, xerr=[[score - low], [high - score]], fmt="o",
                      color=MATCH_COLORS[0], markersize=10, capsize=5, linewidth=2.6)
    score_ax.text(score, 0.50, f"{score:.1%}", ha="center", color=INK,
                  fontsize=16, weight="bold")
    for endpoint in (low, high):
        score_ax.text(endpoint, 0.015, f"{endpoint:.1%}", ha="center", color=MUTED, fontsize=10)
    elo_gap = summary["match_relative_elo"]
    projected_elo = config["reference_elo"] + elo_gap
    score_ax.text(score, -0.27, f"{projected_elo:,.0f} projected Elo  •  {elo_gap:+.0f} relative",
                  ha="center", color=INK, fontsize=10)
    figure.savefig(ROOT / "assets" / "salmon_puct_12800_match.png", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    render_ladder()
    render_cloud_match()
