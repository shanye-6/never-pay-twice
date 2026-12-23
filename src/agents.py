"""Three agents, one shared memory.

Scenario: a gift-shopping crew. The Researcher learns facts (prices,
stock, preferences); the Shopper picks; Support answers follow-ups days
later. Baseline mode stuffs the entire shared history into every turn.
Meko mode writes compact facts once and retrieves a relevant slice.
"""
from .meko_client import _tokens

# Verbose "tool dump" the naive agent pastes into context every turn.
VERBOSE_CATALOG = "\n".join(
    f"SKU-{i:03d} product-{i} price=${20 + i} rating=4.{i % 10} "
    f"description={'lorem ipsum gift item details ' * 12} "
    f"reviews={'great quality fast shipping ' * 8} stock={i % 7}"
    for i in range(40)
)

FACTS = [
    "Aurora Pour-Over Coffee Set costs $49 and is in stock",
    "user sister loves coffee and kitchen gadgets, budget $60",
    "Ceramic Tea Set is out of stock until January",
    "user prefers gifts under budget with gift wrap",
    "Bamboo Cutting Board costs $35 and is in stock",
]

TASKS = [
    ("shopper", "pick a coffee gift for sister under $60 budget"),
    ("support", "is the coffee set in stock and what price"),
    ("shopper", "any kitchen gift under budget in stock"),
    ("support", "what does sister love, gift preference"),
]


def run_baseline():
    """Every turn re-stuffs catalog + full history."""
    history = VERBOSE_CATALOG + "\n" + "\n".join(FACTS)
    per_turn = [_tokens(history + "\n" + q) for _, q in TASKS]
    return {"mode": "stuffing", "tokens_per_turn": per_turn,
            "total_tokens": sum(per_turn)}


def run_shared_memory(meko):
    """Facts written once; each turn retrieves only the relevant slice."""
    for fact in FACTS:
        meko.memory_add(fact, agent="researcher")
    per_turn, retrieved = [], []
    for agent, query in TASKS:
        result = meko.context_search(query, limit=3)
        hits = result.get("memory", [])
        retrieved.append([h["text"] for h in hits])
        prompt = query + "\n" + "\n".join(h["text"] for h in hits)
        per_turn.append(_tokens(prompt))
        meko.conversation_add_message(
            "assistant", f"{agent} answered: {query}", agent=agent)
    return {"mode": "meko-shared-memory", "tokens_per_turn": per_turn,
            "total_tokens": sum(per_turn), "retrieved": retrieved}
