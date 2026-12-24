"""The published match statistics must follow from the checked-in PGN and JSON files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from recompute_match_stats import MATCH, ladder_stats, match_stats  # noqa: E402

from salmon.eval import wilson_interval  # noqa: E402


def test_puct_12800_summary_follows_from_the_games():
    stats = match_stats()  # replays every PGN and checks results against the JSON
    published = json.loads((MATCH / "results.json").read_text())["summary"]
    assert stats["wdl"] == [published["wins"], published["draws"], published["losses"]]
    assert stats["elo_gap"] == pytest.approx(published["match_relative_elo"], abs=0.1)
    assert stats["projected_elo"] == 3459
    assert "**3,459 projected Elo" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert stats["pair_bootstrap_95"]["score"] == pytest.approx(published["paired_bootstrap_95pct_score"], abs=0.013)


def test_ladders():
    stats = ladder_stats()
    assert stats["modes"]["rerank-6"]["gap_z"] > 3  # one rating does not explain both rungs
    assert stats["common_opponent_2700"]["score_gain"] == pytest.approx(0.3)
    low, high = stats["common_opponent_2700"]["score_gain_95"]
    assert 0 < low < 0.3 < high


def test_wilson_interval():
    assert wilson_interval(386, 400) == pytest.approx((0.942, 0.979), abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
