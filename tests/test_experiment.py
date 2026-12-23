import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiment import build_tasks, build_world, run_condition


def _run(name):
    facts = build_world()
    return run_condition(name, facts, build_tasks(facts))


def test_meko_matches_stuffing_accuracy_at_fraction_of_tokens():
    base, meko = _run("stuffing_compact"), _run("meko_shared")
    assert meko["accuracy"] == base["accuracy"] == 1.0
    assert meko["tokens_per_task"] < base["tokens_per_task"] * 0.15


def test_cheap_alternatives_lose_accuracy():
    assert _run("truncation")["accuracy"] < 0.5
    assert _run("per_agent")["accuracy"] < 0.5  # cross-agent facts unreachable


def test_write_cost_counted_and_amortized():
    meko = _run("meko_shared")
    assert meko["write_tokens"] > 0
    assert meko["total_tokens_incl_writes"] > meko["tokens_per_task"] * meko["tasks"]
    # Headline must use the amortized figure, not retrieval-only.
    assert abs(meko["amortized_tokens_per_task"]
               - meko["total_tokens_incl_writes"] / meko["tasks"]) < 0.1
    assert meko["amortized_tokens_per_task"] > meko["tokens_per_task"]
