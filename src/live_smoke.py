"""Live Meko smoke + self-learning loop test (run when a datapack exists).

Flow: datapack -> conversation -> weak context_search (shortfall) ->
memory_add fix -> memory_search -> promote -> selflearning_status ->
shortfalls -> verify (improved?). Prints JSON; saves results/live_smoke.json.
Usage: MEKO_API_KEY=... python3 src/live_smoke.py   (or Muse vault)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from meko_client import LiveMeko

FACT = ("The Aurora Pour-Over Coffee Set costs $49 and is in stock "
        "at the central warehouse as of 2026-12-23.")
QUERY = "How much does the Aurora Pour-Over Coffee Set cost and is it in stock?"


def main():
    m = LiveMeko()
    out = {"datapacks_before": m.datapacks()}
    out["ensure_datapack"] = m.ensure_datapack()
    out["datapack_id"] = m.datapack_id
    if not m.datapack_id:
        print(json.dumps(out, indent=2, default=str))
        print("BLOCKED: no datapack (create one in portal Datapacks > "
              "Add Datapack, or use a write-scope API key)", file=sys.stderr)
        return 1
    out["conversation"] = m.start_conversation("never-pay-twice live smoke",
                                               agent_id="researcher")
    out["weak_search"] = m.context_search(QUERY)
    out["memory_add"] = m.memory_add(FACT, agent="researcher",
                                     key="price:Aurora Pour-Over Coffee Set",
                                     value="$49 in stock")
    out["memory_search"] = m.memory_search(QUERY, agent="shopper")
    out["context_search_after"] = m.context_search(QUERY)
    mem_id = None
    if isinstance(out["memory_add"], dict):
        # Live shape (verified 2026-12-25): {"results": [{"id": ...}]}
        results = out["memory_add"].get("results") or []
        mem_id = (out["memory_add"].get("id")
                  or out["memory_add"].get("memory_id")
                  or (results[0].get("id") if results else None))
    out["promote"] = m.memory_promote(mem_id) if mem_id else "no memory id"
    out["selflearning_status"] = m.selflearning_status()
    status = out["selflearning_status"]
    todos = []
    if isinstance(status, dict):
        todos = status.get("open_fixes") or status.get("todos") or []
    out["verify"] = None
    for todo in todos:
        todo_id = todo.get("id") if isinstance(todo, dict) else None
        if not todo_id:
            continue
        shortfalls = m.selflearning_shortfalls(todo_id)
        out.setdefault("shortfalls", {})[todo_id] = shortfalls
        rows = shortfalls if isinstance(shortfalls, list) else \
            (shortfalls.get("shortfalls") or shortfalls.get("items") or []) \
            if isinstance(shortfalls, dict) else []
        for row in rows:
            if isinstance(row, dict) and row.get("log_id"):
                out["verify"] = m.selflearning_verify(log_id=row["log_id"])
                break
        if out["verify"]:
            break
    path = os.path.join(os.path.dirname(__file__), "..", "results",
                        "live_smoke.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
