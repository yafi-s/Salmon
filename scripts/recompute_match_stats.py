"""Recompute every published match statistic from the checked-in PGN and JSON files.

Replays all PUCT-12,800 games from the PGN, checks them against results.json, and derives intervals for
that match and the 20-game ladders. Reads files only: no engine, checkpoint or GPU.

    python scripts/recompute_match_stats.py [--out stats.json]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATCH = ROOT / "docs/benchmarks/puct-12800"
LADDERS = {
    "1-pass": "ladder_1pass.json",
    "rerank-6": "ladder_rerank6.json",
    "PUCT-64": "ladder_puct64.json",
}
T_975_DF9 = 2.2621571628  # two-sided 95% Student t quantile for ten opening pairs


def elo(score: float) -> float:
    return 400.0 * math.log10(score / (1.0 - score))


def load_match() -> tuple[list[float], dict]:
    """Return the 20 game scores in opening-pair order after checking PGN and JSON agree."""
    results = json.loads((MATCH / "results.json").read_text())
    records = results["game_records"]
    games = []
    with open(MATCH / "games.pgn") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            games.append(game)
    assert len(games) == len(records) == 20

    scores = []
    for game, rec in zip(games, records):
        assert not game.errors
        salmon_white = game.headers["White"] == "Salmon"
        assert salmon_white == (rec["side"] == "white") and game.headers["Result"] == rec["result"]
        board = game.end().board()
        outcome = board.outcome(claim_draw=True)
        assert outcome is not None and outcome.result() == rec["result"], "the final position must decide the game"
        score = 0.5 if outcome.winner is None else float(outcome.winner == salmon_white)
        assert score == rec["score"]
        scores.append(score)
    for a, b in zip(records[::2], records[1::2]):
        assert a["opening"] == b["opening"] and {a["side"], b["side"]} == {"white", "black"}
    return scores, results


def match_stats() -> dict:
    scores, results = load_match()
    pairs = np.array(scores).reshape(-1, 2).mean(axis=1)
    mean = float(pairs.mean())
    rng = np.random.default_rng(0)
    boot = np.percentile(rng.choice(pairs, size=(100_000, len(pairs))).mean(axis=1), [2.5, 97.5])
    half = T_975_DF9 * float(pairs.std(ddof=1)) / math.sqrt(len(pairs))
    better, worse = int((pairs > 0.5).sum()), int((pairs < 0.5).sum())
    n = better + worse
    sign_p = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2.0**n)
    seconds = [r["median_move_seconds"] for r in results["game_records"]]
    salmon_s, sf_s = statistics.median(seconds), results["config"]["sf_movetime_seconds"]
    nominal = results["config"]["reference_elo"]
    return {
        "wdl": [scores.count(1.0), scores.count(0.5), scores.count(0.0)],
        "score": mean,
        "elo_gap": round(elo(mean), 1),
        "projected_elo": round(nominal + elo(mean)),  # the gap on top of the opponent's nominal setting
        "projected_elo_95": [round(nominal + elo(s)) for s in boot],
        "pair_bootstrap_95": {"score": boot.round(4).tolist(), "elo_gap": [round(elo(s), 1) for s in boot]},
        "pair_t_95": {
            "score": [round(mean - half, 4), round(mean + half, 4)],
            "elo_gap": [round(elo(mean - half), 1), round(elo(mean + half), 1)],
        },
        "opening_pairs_won_tied_lost": [better, len(pairs) - n, worse],
        "sign_test_p_two_sided": round(sign_p, 5),
        "loss_rate_upper_95_one_sided": round(1.0 - 0.05 ** (1 / len(scores)), 4),
        "salmon_median_of_game_median_move_seconds": round(salmon_s, 2),
        "stockfish_move_seconds": sf_s,
        "wall_clock_ratio": round(salmon_s / sf_s),
    }


def wdl_score(m: dict) -> tuple[float, float]:
    """Mean score and its standard error from win/draw/loss counts (treats games as independent)."""
    n = m["games"]
    s = (m["wins"] + 0.5 * m["draws"]) / n
    var = (m["wins"] * (1 - s) ** 2 + m["draws"] * (0.5 - s) ** 2 + m["losses"] * s**2) / (n - 1)
    return s, math.sqrt(var / n)


def ladder_stats() -> dict:
    out: dict = {"modes": {}}
    ladders = {k: json.loads((ROOT / "checkpoints/v1.0-salmon" / f).read_text()) for k, f in LADDERS.items()}
    for name, ladder in ladders.items():
        rungs = []
        for m in ladder["matches"]:
            s, se = wdl_score(m)
            opp = int(m["opponent"].removeprefix("Stockfish19_Elo"))
            rungs.append({
                "nominal_uci_elo": opp,
                "wdl": [m["wins"], m["draws"], m["losses"]],
                "score": s,
                "implied_elo": round(opp + elo(s), 1),
                "elo_se": round(se * 400 / math.log(10) / (s * (1 - s)), 1),
            })
        lo, hi = rungs
        gap = hi["implied_elo"] - lo["implied_elo"]
        gap_se = math.hypot(lo["elo_se"], hi["elo_se"])
        out["modes"][name] = {
            "published_joint_elo": ladder["joint_mle_elo"],
            "published_ci95": ladder["joint_mle_elo_ci95"],
            "rungs": rungs,
            # One rating per engine predicts equal implied Elos at both rungs, so this gap should be near 0.
            "implied_elo_gap_between_rungs": round(gap, 1),
            "gap_z": round(gap / gap_se, 2),
        }
    gaps = [(m["implied_elo_gap_between_rungs"], m["gap_z"]) for m in out["modes"].values()]
    weights = [(z / g) ** 2 for g, z in gaps]
    pooled = sum(w * g for w, (g, _) in zip(weights, gaps)) / sum(weights)
    out["pooled_gap"] = round(pooled, 1)
    out["pooled_gap_z"] = round(pooled * math.sqrt(sum(weights)), 2)

    # The only comparison between modes that does not lean on Stockfish's Elo scale.
    one = next(m for m in ladders["1-pass"]["matches"] if m["opponent"].endswith("2700"))
    puct = next(m for m in ladders["PUCT-64"]["matches"] if m["opponent"].endswith("2700"))
    (s1, e1), (s2, e2) = wdl_score(one), wdl_score(puct)
    diff, se = s2 - s1, math.hypot(e1, e2)
    out["common_opponent_2700"] = {
        "1-pass_score": s1,
        "PUCT-64_score": s2,
        "score_gain": round(diff, 3),
        "score_gain_95": [round(diff - 1.96 * se, 3), round(diff + 1.96 * se, 3)],
        "elo_gain": round(elo(s2) - elo(s1), 1),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps({"puct_12800_match": match_stats(), "ladders": ladder_stats()}, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
