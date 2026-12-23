import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import run_baseline, run_shared_memory
from src.meko_client import LocalMeko


def test_shared_memory_uses_far_fewer_tokens():
    base = run_baseline()
    shared = run_shared_memory(LocalMeko())
    assert shared["total_tokens"] < base["total_tokens"] * 0.1


def test_retrieval_finds_relevant_fact():
    shared = run_shared_memory(LocalMeko())
    flat = " ".join(t for hits in shared["retrieved"] for t in hits)
    assert "Aurora" in flat  # researcher fact reused by later agents


def test_memory_written_once_reused_across_agents():
    meko = LocalMeko()
    run_shared_memory(meko)
    assert len(meko.memories) == 5
    assert len(meko.conversations) == 4  # decision traces recorded
