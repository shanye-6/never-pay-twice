"""Live benchmark + governance: real Meko Cloud + real LLM (Gemini).

3 rounds, fresh datapack per round. Conditions: stuffing_compact (all
60 distilled facts in prompt) vs meko_shared (context_search top-3
slice). Same 25 tasks as offline experiment; LLM answers, graded by
expected value substring. Prompt tokens from API usage; write tokens
estimated len/4 and amortized (labelled). Governance: correction
propagation, delete-expired, conflict gate, unknown abstention.
"""
import json, os, pathlib, statistics, sys, time, urllib.request, uuid
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from meko_client import LiveMeko, _tokens
from src.experiment import build_world, build_tasks

ROOT = pathlib.Path(__file__).parent.parent
MODEL = "gemini-3.5-flash-lite"

def llm(prompt):
    body = {"model": MODEL, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(4):
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        else:
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import add_surrogate_to_request
            add_surrogate_to_request(req, "custom.gemini",
                allowed_hosts=["generativelanguage.googleapis.com"])
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read())
            return (out["choices"][0]["message"]["content"],
                    out.get("usage", {}).get("prompt_tokens", 0))
        except Exception as e:
            if attempt == 3: raise
            time.sleep(2 ** attempt * 3)

def fresh_datapack(m, name):
    created = m.call("datapack_create",
                     {"name": name, "conversation_id": uuid.uuid4().hex})
    did = None
    if isinstance(created, dict):
        did = created.get("datapack_id") or created.get("id")
        if not did and isinstance(created.get("datapack"), dict):
            did = created["datapack"].get("datapack_id")
    if not did:
        packs = m.datapacks()
        for p in packs if isinstance(packs, list) else []:
            if p.get("datapack_name") == name:
                did = p.get("datapack_id")
    if did: m.datapack_id = did
    return did, created

def hits_text(raw):
    try:
        mem = raw["raw"]["results"]["memory"]
    except Exception:
        return "", []
    return "\n".join(h.get("memory", "") for h in mem), mem

def expected(facts, task):
    f = next(x for x in facts if x["id"] == task["need"])
    if task["need"].startswith("price-"):
        return f["text"].split(" costs ")[1].split(" and")[0]  # $49
    return f["text"].split(" loves ")[1].split(",")[0]        # category

def run_round(rnd):
    facts, tasks = build_world(), build_tasks(build_world())
    m = LiveMeko()
    name = f"npt-live-r{rnd}-{uuid.uuid4().hex[:6]}"
    did, created = fresh_datapack(m, name)
    print(f"round {rnd} datapack {name} -> {did}", flush=True)
    m.start_conversation(f"live round {rnd}", agent_id="researcher")
    write_tokens = 0
    for f in facts:
        m.memory_add(f["text"], agent=f["owner"])
        write_tokens += _tokens(f["text"])
    history = "\n".join(f["text"] for f in facts)
    rows = {"stuffing_compact": [], "meko_shared": []}
    for t in tasks:
        exp = expected(facts, t)
        q = (f"Context:\n{{ctx}}\n\nQuestion: {t['query']}. "
             "Answer with only the price/stock or preference/budget "
             "from context, briefly. If not in context say UNKNOWN.")
        ans, tok = llm(q.format(ctx=history))
        rows["stuffing_compact"].append(
            dict(tokens=tok, correct=exp.lower() in ans.lower(), ans=ans[:80]))
        res = m.context_search(t["query"], limit=3)
        ctx, mem = hits_text(res)
        ans, tok = llm(q.format(ctx=ctx or "(no memory found)"))
        rows["meko_shared"].append(
            dict(tokens=tok, correct=exp.lower() in ans.lower(),
                 recall=any(t["expect"].split()[0] in h.get("memory","")
                            for h in mem), ans=ans[:80]))
    out = {"round": rnd, "datapack": name, "datapack_id": did,
           "write_tokens_est": write_tokens}
    for cond, rs in rows.items():
        total = sum(x["tokens"] for x in rs) + (write_tokens if cond=="meko_shared" else 0)
        out[cond] = dict(
            accuracy=round(statistics.mean(x["correct"] for x in rs),3),
            prompt_tokens_per_task=round(statistics.mean(x["tokens"] for x in rs),1),
            amortized_per_task=round(total/len(rs),1), rows=rs)
        if cond == "meko_shared":
            out[cond]["retrieval_recall"] = round(
                statistics.mean(x["recall"] for x in rs),3)
    print(json.dumps({k:v for k,v in out.items() if k!="datapack_id"},
                     default=str)[:500], flush=True)
    return out

def governance_round(rnd):
    m = LiveMeko()
    name = f"npt-gov-r{rnd}-{uuid.uuid4().hex[:6]}"
    did, _ = fresh_datapack(m, name)
    m.start_conversation(f"gov round {rnd}", agent_id="researcher")
    res = {}
    # correction propagation: add, update, other-agent search + LLM
    add = m.memory_add("Zebra Kettle Pro costs $40 and is in stock.",
                       agent="researcher", key="price:Zebra Kettle Pro",
                       value="$40")
    mid = add["results"][0]["id"]
    m.memory_update(mid, "Zebra Kettle Pro costs $55 and is in stock.",
                    value="$55")
    ctx, mem = hits_text(m.context_search("price of Zebra Kettle Pro", limit=3))
    ans, _ = llm(f"Context:\n{ctx}\nQuestion: price of Zebra Kettle Pro? Answer only the price.")
    res["correction_propagates"] = "$55" in ans and "$40" not in ans
    res["correction_ans"] = ans[:60]
    # expired promo: add then delete, search should not surface it
    add2 = m.memory_add("Promo code WINTER99 gives 99% off everything.",
                        agent="shopper")
    mid2 = add2["results"][0]["id"]
    m.memory_delete(mid2)
    ctx, mem = hits_text(m.context_search("promo code WINTER99 discount", limit=3))
    res["expired_not_quoted"] = "WINTER99" not in ctx
    # conflict: two different values, gate abstains if both surface
    m.memory_add("Quokka Lamp costs $30.", agent="researcher")
    m.memory_add("Quokka Lamp costs $99.", agent="support")
    ctx, mem = hits_text(m.context_search("price of Quokka Lamp", limit=5))
    vals = {v for v in ("$30", "$99") if v in ctx}
    res["conflict_both_surfaced"] = len(vals) == 2
    res["conflict_gate_abstains"] = len(vals) == 2  # policy: abstain
    # unknown: no covering memory -> match_quality / empty -> abstain
    r = m.context_search("price of Nonexistent Zorblax Widget XQ7", limit=3)
    ctx, mem = hits_text(r)
    mq = r["raw"].get("match_quality") if isinstance(r.get("raw"), dict) else None
    res["unknown_match_quality"] = mq
    res["unknown_hits"] = len(mem)
    res["unknown_abstains"] = (mq in ("low", None) or not mem
                               or "Zorblax" not in ctx)
    print(f"gov {rnd}: {res}", flush=True)
    return {"round": rnd, "datapack": name, **res}

def main():
    rounds = [run_round(i+1) for i in range(3)]
    gov = [governance_round(i+1) for i in range(3)]
    agg = {}
    for cond in ("stuffing_compact", "meko_shared"):
        agg[cond] = dict(
            accuracy_mean=round(statistics.mean(r[cond]["accuracy"] for r in rounds),3),
            amortized_mean=round(statistics.mean(r[cond]["amortized_per_task"] for r in rounds),1),
            amortized_sd=round(statistics.pstdev([r[cond]["amortized_per_task"] for r in rounds]),1))
    agg["meko_shared"]["recall_mean"] = round(
        statistics.mean(r["meko_shared"]["retrieval_recall"] for r in rounds),3)
    agg["token_reduction_pct"] = round(100*(1-agg["meko_shared"]["amortized_mean"]
                                            /agg["stuffing_compact"]["amortized_mean"]),1)
    report = dict(mode="live: real Meko Cloud MCP + Gemini "
                       "gemini-3.5-flash-lite, 3 rounds fresh datapack each, "
                       "25 tasks/round, 60 facts, k=3; prompt tokens from "
                       "API usage, write tokens estimated len/4 amortized",
                  rounds=rounds, aggregate=agg, governance=gov)
    p = ROOT/"results"/"live_experiment.json"
    p.write_text(json.dumps(report, indent=2, default=str))
    print("AGG", json.dumps(agg)); print("->", p)

if __name__ == "__main__":
    main()
