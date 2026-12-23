import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.governance import (suite_abstention, suite_conflict,
                            suite_correction, suite_stale)
from src.meko_client import LocalMeko


def test_correction_supersedes_and_propagates():
    m = LocalMeko()
    m.memory_add("user sister loves tea", agent="support",
                 key="pref:sister", value="tea")
    m.memory_correct("pref:sister", "user sister loves coffee", "coffee",
                     agent="support")
    ans = m.answer("what does sister love")
    assert not ans["abstained"] and ans["value"] == "coffee"
    chain = m.history("pref:sister")
    assert [e["status"] for e in chain] == ["superseded", "active"]
    assert chain[-1]["version"] == 2
    # Superseded text never comes back through search.
    assert all("tea" not in h["text"]
               for h in m.context_search("sister love")["memory"])


def test_conflicting_write_is_quarantined_until_resolved():
    m = LocalMeko()
    first = m.memory_add("Aurora set costs $49 and is in stock",
                         agent="researcher", key="stock:Aurora",
                         value="in stock")
    clash = m.memory_add("Aurora set costs $49 and is out of stock",
                         agent="shopper", key="stock:Aurora",
                         value="out of stock")
    assert clash["conflict"] and clash["status"] == "quarantined"
    assert m.answer("stock of Aurora set")["abstained"]
    m.resolve_conflict("stock:Aurora", keep_id=clash["id"])
    ans = m.answer("stock of Aurora set")
    assert not ans["abstained"] and ans["value"] == "out of stock"
    assert first["id"] != ans["memory_id"]


def test_ttl_expiry_forgets_and_abstains():
    m = LocalMeko()
    m.memory_add("Aurora set promo bundle free gift wrap this week",
                 agent="shopper", key="promo:Aurora",
                 value="free gift wrap", ttl_days=5)
    assert not m.answer("Aurora promo bundle gift wrap")["abstained"]
    m.advance_clock(6)
    ans = m.answer("Aurora promo bundle gift wrap")
    assert ans["abstained"] and "expired" in ans["reason"]


def test_unknown_question_abstains_instead_of_fabricating():
    m = LocalMeko()
    m.memory_add("Aurora Pour-Over Coffee Set costs $49 and is in stock",
                 agent="researcher", key="price:Aurora", value=49)
    assert m.answer("price of Quantum Flux Capacitor X9")["abstained"]
    known = m.answer("price of Aurora Pour-Over Coffee Set")
    assert not known["abstained"] and known["value"] == 49


def test_governance_suites_governed_beats_naive():
    stale = suite_stale()
    assert stale["price_accuracy"]["governed"] == 1.0
    assert stale["price_accuracy"]["naive"] < 1.0
    assert stale["expired_promo_governed_abstains"] == 1.0
    assert stale["expired_promo_naive_still_quotes"] == 1.0

    corr = suite_correction()
    assert corr["governed_other_agents_correct"] == 1.0
    assert corr["per_agent_other_agents_correct"] == 0.0

    conflict = suite_conflict()
    assert conflict["governed_conflict_detection"] == 1.0
    assert conflict["governed_answered_while_unresolved"] == 0.0
    assert conflict["naive_answered_while_unresolved"] == 1.0
    assert conflict["governed_accuracy_after_resolution"] == 1.0

    abst = suite_abstention()
    assert abst["governed_known_accuracy"] == 1.0
    assert abst["governed_unknown_abstention"] == 1.0
    assert abst["naive_unknown_fabrication"] == 1.0
