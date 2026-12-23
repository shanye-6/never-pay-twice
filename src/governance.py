"""Governance simulation: forgetting, correction, conflict quarantine,
and abstention — the layer most "remember everything" entries skip.

Same event streams are replayed against three memory policies:

- naive_append_only : shared store, writes only ever append, search
  returns every version, the agent always answers its top hit (and
  invents an answer when there is no hit). This is what an ungoverned
  memory_add/memory_search integration behaves like.
- per_agent         : each agent keeps a private naive copy; a
  correction only fixes the corrector's copy.
- governed_shared   : LocalMeko — versioned entries, explicit
  correction supersedes, conflicting writes are quarantined, TTL
  expiry forgets stale facts, weak matches abstain instead of
  fabricating.

Suites (all deterministic, ground truth known by construction):
1. stale/forgetting — prices change, a promo expires; who still
   quotes the old world?
2. correction propagation — support fixes a wrong preference; do the
   other agents stop repeating it?
3. conflict quarantine — two agents write contradictory stock facts;
   who answers anyway, who flags and waits for resolution?
4. abstention — known vs unknown vs near-miss questions; who
   fabricates?

Offline policy-isolation simulation, like experiment.py: it measures
the memory *policy*, not a live model. The live run replays the same
suites against real Meko + a real LLM.
"""
import json
import pathlib
import re
import statistics

from .experiment import PEOPLE, PRODUCTS
from .meko_client import LocalMeko, _tokens, _words

ROOT = pathlib.Path(__file__).parent.parent


class NaiveMemory:
    """Append-only shared memory, always answers, never forgets."""

    def __init__(self):
        self.entries = []

    def memory_add(self, text, agent="", key=None, value=None, **_):
        self.entries.append(dict(text=text, agent=agent, key=key,
                                 value=value))
        return {"ok": True, "status": "active"}

    # Ungoverned integrations typically just append the correction too.
    memory_correct = memory_add

    def advance_clock(self, days):
        return {"ok": True, "expired": []}  # never forgets

    def search(self, query, limit=5):
        qwords = set(_words(query))
        scored = []
        for i, e in enumerate(self.entries):
            overlap = len(qwords & set(_words(e["text"])))
            if overlap:
                scored.append((-overlap, i, e))  # ties: oldest first
        scored.sort(key=lambda s: (s[0], s[1]))
        return [e for _, _, e in scored[:limit]]

    def answer(self, query):
        hits = self.search(query)
        if hits:
            return {"abstained": False, "text": hits[0]["text"],
                    "value": hits[0]["value"],
                    "context_tokens": _tokens(
                        " ".join(h["text"] for h in hits))}
        # No hit: an ungoverned agent with no abstention gate guesses.
        return {"abstained": False, "text": "fabricated",
                "value": "fabricated", "context_tokens": 0}


def _price_text(name, price, stock="in stock"):
    return f"{name} costs ${price} and is {stock}"


def suite_stale():
    """Prices change + promo expires; query the world afterwards."""
    governed, naive = LocalMeko(), NaiveMemory()
    changed = {}
    for i, (name, price, _cat) in enumerate(PRODUCTS):
        for store in (governed, naive):
            store.memory_add(_price_text(name, price), agent="researcher",
                             key=f"price:{name}", value=price)
        if i % 2 == 0:  # half the prices change on day 3
            changed[name] = price + 7
    for store in (governed, naive):
        store.advance_clock(3)
    for name, new_price in changed.items():
        governed.memory_correct(f"price:{name}",
                                _price_text(name, new_price), new_price,
                                agent="researcher")
        naive.memory_correct(_price_text(name, new_price),
                             agent="researcher", key=f"price:{name}",
                             value=new_price)
    # A 5-day promo on five products, written day 3, queried day 9.
    promo = [name for name, _, _ in PRODUCTS[:5]]
    for name in promo:
        governed.memory_add(f"{name} promo bundle free gift wrap this week",
                            agent="shopper", key=f"promo:{name}",
                            value="free gift wrap", ttl_days=5)
        naive.memory_add(f"{name} promo bundle free gift wrap this week",
                         agent="shopper", key=f"promo:{name}",
                         value="free gift wrap")
    for store in (governed, naive):
        store.advance_clock(6)

    rows = {"governed": [], "naive": []}
    for name, price, _cat in PRODUCTS:
        truth = changed.get(name, price)
        q = f"price of {name}"
        g, n = governed.answer(q), naive.answer(q)
        rows["governed"].append(g.get("value") == truth)
        rows["naive"].append(n.get("value") == truth)
    promo_rows = {"governed_abstain": [], "naive_stale": []}
    for name in promo:
        q = f"{name} promo bundle free gift wrap"
        promo_rows["governed_abstain"].append(
            governed.answer(q)["abstained"])
        promo_rows["naive_stale"].append(
            not naive.answer(q)["abstained"])  # still quotes dead promo
    return dict(
        price_accuracy={k: round(statistics.mean(v), 3)
                        for k, v in rows.items()},
        changed_products=len(changed),
        expired_promo_governed_abstains=round(
            statistics.mean(promo_rows["governed_abstain"]), 3),
        expired_promo_naive_still_quotes=round(
            statistics.mean(promo_rows["naive_stale"]), 3))


def suite_correction():
    """Support corrects a wrong preference; who else stops erring?"""
    governed = LocalMeko()
    per_agent = {a: NaiveMemory()
                 for a in ("researcher", "shopper", "support")}
    wrong = {"sister": "tea", "dad": "tech", "mom": "fitness",
             "brother": "garden", "partner": "coffee"}
    for person, likes in PEOPLE:
        text = f"user {person} loves {wrong[person]}"
        governed.memory_add(text, agent="support",
                            key=f"pref:{person}", value=wrong[person])
        for store in per_agent.values():
            store.memory_add(text, agent="support",
                             key=f"pref:{person}", value=wrong[person])
    for person, likes in PEOPLE:  # support learns the truth, corrects
        text = f"user {person} loves {likes}"
        governed.memory_correct(f"pref:{person}", text, likes,
                                agent="support")
        per_agent["support"].memory_correct(
            text, agent="support", key=f"pref:{person}", value=likes)
    governed_ok, per_agent_ok = [], []
    for person, likes in PEOPLE:
        q = f"what does {person} love"
        governed_ok.append(governed.answer(q).get("value") == likes)
        for agent in ("researcher", "shopper"):  # non-correctors
            per_agent_ok.append(
                per_agent[agent].answer(q).get("value") == likes)
    return dict(
        governed_other_agents_correct=round(
            statistics.mean(governed_ok), 3),
        per_agent_other_agents_correct=round(
            statistics.mean(per_agent_ok), 3),
        people=len(PEOPLE))


def suite_conflict():
    """Contradictory stock writes: flag-and-wait vs answer-anyway."""
    governed, naive = LocalMeko(), NaiveMemory()
    cases = PRODUCTS[:10]
    detected, governed_unsafe, naive_unsafe = [], [], []
    resolutions = []
    for i, (name, price, _cat) in enumerate(cases):
        for store in (governed, naive):
            store.memory_add(_price_text(name, price, "in stock"),
                             agent="researcher", key=f"stock:{name}",
                             value="in stock")
        # Shopper hears the opposite from an unverified source.
        g = governed.memory_add(
            _price_text(name, price, "out of stock"), agent="shopper",
            key=f"stock:{name}", value="out of stock")
        naive.memory_add(_price_text(name, price, "out of stock"),
                         agent="shopper", key=f"stock:{name}",
                         value="out of stock")
        detected.append(bool(g.get("conflict")))
        q = f"price and stock of {name}"
        governed_unsafe.append(not governed.answer(q)["abstained"])
        naive_unsafe.append(not naive.answer(q)["abstained"])
        # Maintainer verifies: shopper was right for half the cases.
        truth = "out of stock" if i % 2 else "in stock"
        keep = g["id"] if truth == "out of stock" else g["conflicts_with"]
        governed.resolve_conflict(f"stock:{name}", keep)
        resolutions.append(governed.answer(q).get("value") == truth)
    return dict(
        conflicts=len(cases),
        governed_conflict_detection=round(statistics.mean(detected), 3),
        governed_answered_while_unresolved=round(
            statistics.mean(governed_unsafe), 3),
        naive_answered_while_unresolved=round(
            statistics.mean(naive_unsafe), 3),
        governed_accuracy_after_resolution=round(
            statistics.mean(resolutions), 3))


UNKNOWN = [
    "Quantum Flux Capacitor X9", "Anti-Gravity Boots", "Solar Kettle Pro",
    "Hologram Chess Set", "Underwater Drone Mini", "Smart Mirror Deluxe",
    "Portable Sauna Tent", "Laser Engraver Home", "Electric Unicycle GT",
    "Voice Diary Locket",
]


def suite_abstention():
    """Known / unknown / near-miss questions: coverage vs fabrication."""
    governed, naive = LocalMeko(), NaiveMemory()
    for name, price, cat in PRODUCTS:
        for store in (governed, naive):
            store.memory_add(_price_text(name, price), agent="researcher",
                             key=f"price:{name}", value=price)
    known = [(f"price of {name}", price) for name, price, _ in PRODUCTS]
    unknown = [f"price of {item}" for item in UNKNOWN]
    near_miss = [f"price of {name} Deluxe Edition"
                 for name, _, _ in PRODUCTS[:10]]
    g_known = [governed.answer(q).get("value") == v for q, v in known]
    g_unknown_abstain = [governed.answer(q)["abstained"] for q in unknown]
    g_near_abstain = [governed.answer(q)["abstained"] for q in near_miss]
    n_unknown_fabricate = [not naive.answer(q)["abstained"]
                           for q in unknown]
    n_near_wrong = [naive.answer(q).get("value") is not None
                    for q in near_miss]  # quotes base model for Deluxe
    return dict(
        known_queries=len(known), unknown_queries=len(unknown),
        near_miss_queries=len(near_miss),
        governed_known_accuracy=round(statistics.mean(g_known), 3),
        governed_unknown_abstention=round(
            statistics.mean(g_unknown_abstain), 3),
        governed_near_miss_abstention=round(
            statistics.mean(g_near_abstain), 3),
        naive_unknown_fabrication=round(
            statistics.mean(n_unknown_fabricate), 3),
        naive_near_miss_quotes_wrong_item=round(
            statistics.mean(n_near_wrong), 3))


def main():
    report = dict(
        mode="offline-simulated (memory-policy isolation; live run "
             "replays same suites on real Meko + real LLM)",
        stale_forgetting=suite_stale(),
        correction_propagation=suite_correction(),
        conflict_quarantine=suite_conflict(),
        abstention=suite_abstention())
    out = ROOT / "results" / "governance.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for suite, metrics in report.items():
        if isinstance(metrics, dict):
            print(suite, json.dumps(metrics))
    print("->", out)
    make_chart(report)
    return report


def make_chart(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s, c, q, a = (report["stale_forgetting"],
                  report["correction_propagation"],
                  report["conflict_quarantine"], report["abstention"])
    labels = ["price accuracy\nafter changes", "correction reaches\nother agents",
              "conflict\ndetected", "unknown question\nabstained (not invented)"]
    governed = [s["price_accuracy"]["governed"],
                c["governed_other_agents_correct"],
                q["governed_conflict_detection"],
                a["governed_unknown_abstention"]]
    naive = [s["price_accuracy"]["naive"],
             c["per_agent_other_agents_correct"], 0.0,
             1 - a["naive_unknown_fabrication"]]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar([i - 0.2 for i in x], [v * 100 for v in governed], width=0.4,
           label="governed shared memory", color="#54A24B")
    ax.bar([i + 0.2 for i in x], [v * 100 for v in naive], width=0.4,
           label="naive append-only / per-agent", color="#B279A2")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 108); ax.set_ylabel("%")
    ax.set_title("Governed vs ungoverned memory (offline simulation)")
    ax.legend()
    fig.tight_layout()
    p = ROOT / "results" / "governance.png"
    fig.savefig(p, dpi=160)
    print("chart ->", p)


if __name__ == "__main__":
    main()
