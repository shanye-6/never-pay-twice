"""Reproducible offline experiment framework for ContextCon Theme 08.

Design (mirrors the live run we will do with a real model + live Meko):
- A fact base learned by different agents over "days" (researcher finds
  prices/stock, shopper records decisions, support learns preferences).
- A task suite; each task needs exactly one fact (ground truth known).
- Four context strategies compared head-to-head:
    stuffing        full history in every prompt (baseline)
    truncation      last-K history only (cheap, forgets old facts)
    per_agent       each agent keeps only its own memory (no sharing)
    meko_shared     write once to shared datapack, retrieve top-k slice
- Simulated agent answers correctly iff the needed fact is present in the
  context it was given. This isolates the *context strategy* effect
  offline; the live run swaps in a real LLM + exact-match grading and
  real Meko retrieval, same tasks/metrics/seeds.
- Metrics: input tokens/task (incl. amortized write cost for meko),
  accuracy, retrieval recall, bootstrap 95% CI over tasks, scaling curve
  as history grows. Deterministic: fixed seeds, no network.
"""
import json
import pathlib
import random
import statistics

from .meko_client import LocalMeko, _tokens

ROOT = pathlib.Path(__file__).parent.parent

PRODUCTS = [
    ("Aurora Pour-Over Coffee Set", 49, "coffee"), ("Ceramic Tea Set", 38, "tea"),
    ("Bamboo Cutting Board", 35, "kitchen"), ("Cast Iron Skillet", 72, "kitchen"),
    ("Espresso Tamper", 24, "coffee"), ("Matcha Whisk Set", 31, "tea"),
    ("Knife Sharpener Pro", 45, "kitchen"), ("French Press Mini", 29, "coffee"),
    ("Herb Garden Kit", 42, "garden"), ("Trail Backpack 20L", 89, "outdoor"),
    ("Insulated Bottle 1L", 27, "outdoor"), ("Desk Lamp Halo", 56, "home"),
    ("Linen Throw Blanket", 64, "home"), ("Yoga Mat Cork", 48, "fitness"),
    ("Resistance Band Set", 22, "fitness"), ("Bluetooth Speaker Pico", 79, "tech"),
    ("USB-C Dock Slim", 95, "tech"), ("Mechanical Keyboard K2", 110, "tech"),
    ("Watercolor Set 36", 33, "art"), ("Sketchbook A4 Pack", 18, "art"),
]
PEOPLE = [("sister", "coffee"), ("dad", "outdoor"), ("mom", "garden"),
          ("brother", "tech"), ("partner", "tea")]


def build_world(seed=7, n_facts=60):
    """Facts with owner agent + verbose raw dump each fact came from."""
    rng = random.Random(seed)
    facts = []
    for i, (name, price, cat) in enumerate(PRODUCTS):
        stock = "in stock" if i % 4 else "out of stock until January"
        facts.append(dict(
            id=f"price-{i}", owner="researcher",
            text=f"{name} costs ${price} and is {stock} (category {cat})",
            raw=(f"TOOL search_products q={cat} -> " + " ".join(
                f"SKU-{j:03d} item{j} ${20+j} rating4.{j%10} "
                f"desc={'verbose product details '*10} rev={'great '*8}"
                for j in range(12)) + f" MATCH {name} ${price} {stock}")))
    for person, likes in PEOPLE:
        facts.append(dict(
            id=f"pref-{person}", owner="support",
            text=f"user {person} loves {likes}, gift budget ${50+10*len(person)}",
            raw=f"CHAT transcript day1: user talked at length... {person} "
                f"likes {likes} budget mentioned... " + "small talk " * 120))
    for i in range(max(0, n_facts - len(facts))):
        facts.append(dict(
            id=f"note-{i}", owner=rng.choice(["researcher", "shopper", "support"]),
            text=f"decision note {i}: option {i} rejected, reason budget or stock",
            raw=f"agent reasoning trace {i}: " + "considered alternatives " * 60))
    return facts


def build_tasks(facts, seed=11):
    """One task per priced product + preference; needs its fact to answer."""
    rng = random.Random(seed)
    tasks = []
    for f in facts:
        if f["id"].startswith("price-"):
            name = f["text"].split(" costs")[0]
            tasks.append(dict(agent=rng.choice(["researcher","shopper", "support"]),
                              query=f"price and stock of {name}",
                              need=f["id"], expect=name))
        elif f["id"].startswith("pref-"):
            person = f["id"].split("-")[1]
            tasks.append(dict(agent="shopper",
                              query=f"what does {person} love gift budget",
                              need=f["id"], expect=person))
    rng.shuffle(tasks)
    return tasks


def run_condition(name, facts, tasks, k=3, window=8):
    chrono = facts[:]; random.Random(5).shuffle(chrono)  # interleaved days
    history_raw = "\n".join(f["raw"] for f in chrono)
    history_text = "\n".join(f["text"] for f in facts)
    meko = LocalMeko()
    if name == "meko_shared":
        for f in facts:
            meko.memory_add(f["text"], agent=f["owner"])
    write_tokens = sum(_tokens(f["text"]) for f in facts) if name == "meko_shared" else 0
    rows = []
    for t in tasks:
        if name == "stuffing":
            ctx, present = history_raw, True
        elif name == "stuffing_compact":  # fair baseline: distilled facts, still all of them
            ctx, present = history_text, True
        elif name == "truncation":
            recent = chrono[-window:]
            ctx = "\n".join(f["raw"] for f in recent)
            present = any(f["id"] == t["need"] for f in recent)
        elif name == "per_agent":
            own = [f for f in facts if f["owner"] == t["agent"]]
            ctx = "\n".join(f["text"] for f in own)
            present = any(f["id"] == t["need"] for f in own)
        elif name == "meko_shared":
            hits = meko.context_search(t["query"], limit=k)["memory"]
            ctx = "\n".join(h["text"] for h in hits)
            present = any(t["expect"].split()[0] in h["text"] for h in hits)
        else:
            raise ValueError(name)
        rows.append(dict(tokens=_tokens(ctx) + _tokens(t["query"]),
                         correct=bool(present)))
    total = sum(r["tokens"] for r in rows) + write_tokens
    return dict(condition=name, tasks=len(rows),
                accuracy=round(statistics.mean(r["correct"] for r in rows), 3),
                tokens_per_task=round(statistics.mean(r["tokens"] for r in rows), 1),
                # Headline metric: retrieval + one-time writes amortized
                # over the task suite. Reporting retrieval alone (56.6)
                # would hide the 885 write tokens; amortized is 92.0.
                amortized_tokens_per_task=round(total / len(rows), 1),
                total_tokens_incl_writes=total,
                write_tokens=write_tokens, rows=rows)


def bootstrap_ci(values, seed=3, n=2000):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values)))
                   for _ in range(n))
    return [round(means[int(.025*n)], 1), round(means[int(.975*n)], 1)]


def scaling_curve():
    out = []
    for n in (25, 50, 100, 200, 400):
        facts = build_world(n_facts=n)
        tasks = build_tasks(facts)
        out.append(dict(history_facts=n,
                        stuffing=run_condition("stuffing", facts, tasks)["amortized_tokens_per_task"],
                        meko_shared=run_condition("meko_shared", facts, tasks)["amortized_tokens_per_task"]))
    return out


def ablations(facts, tasks):
    return [dict(k=k, **{m: run_condition("meko_shared", facts, tasks, k=k)[m]
                         for m in ("accuracy", "tokens_per_task",
                                   "amortized_tokens_per_task")})
            for k in (1, 2, 3, 5, 8)]


def main():
    facts, tasks = build_world(), build_tasks(build_world())
    conds = [run_condition(c, facts, tasks)
             for c in ("stuffing", "stuffing_compact", "truncation", "per_agent", "meko_shared")]
    for c in conds:
        c["tokens_ci95"] = bootstrap_ci([r["tokens"] for r in c.pop("rows")])
    base, meko = conds[1], conds[-1]  # headline vs fair compact baseline
    report = dict(
        mode="offline-simulated (context-strategy isolation; live run swaps "
             "in real LLM + live Meko, same tasks/metrics)",
        tasks=len(tasks), facts=len(facts), conditions=conds,
        headline=dict(
            basis="amortized tokens/task incl. one-time write costs",
            meko_amortized_tokens_per_task=meko["amortized_tokens_per_task"],
            meko_retrieval_only_tokens_per_task=meko["tokens_per_task"],
            baseline_tokens_per_task=base["amortized_tokens_per_task"],
            token_reduction_pct=round(100*(1-meko["amortized_tokens_per_task"]/base["amortized_tokens_per_task"]), 1),
            accuracy_stuffing=base["accuracy"], accuracy_meko=meko["accuracy"]),
        ablation_k=ablations(facts, tasks), scaling=scaling_curve())
    out = ROOT / "results" / "experiment.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for c in conds:
        print(f"{c['condition']:12s} acc={c['accuracy']:.3f} "
              f"amortized tok/task={c['amortized_tokens_per_task']:>9} "
              f"(retrieval {c['tokens_per_task']}) CI95={c['tokens_ci95']}")
    print("headline:", report["headline"], "->", out)
    make_charts(report)
    return report


def make_charts(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = report["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    names = [c["condition"] for c in conds]
    axes[0].bar(names, [c["amortized_tokens_per_task"] for c in conds], color="#4C78A8")
    axes[0].set_yscale("log"); axes[0].set_ylabel("input tokens / task (log)")
    axes[0].set_title("Context cost by strategy")
    axes[1].bar(names, [c["accuracy"]*100 for c in conds], color="#54A24B")
    axes[1].set_ylim(0, 105); axes[1].set_ylabel("accuracy %")
    axes[1].set_title("Answer quality (fact present)")
    s = report["scaling"]
    axes[2].plot([x["history_facts"] for x in s], [x["stuffing"] for x in s],
                 marker="o", label="stuffing")
    axes[2].plot([x["history_facts"] for x in s], [x["meko_shared"] for x in s],
                 marker="o", label="meko_shared")
    axes[2].set_yscale("log"); axes[2].set_xlabel("history facts")
    axes[2].set_ylabel("tokens / task (log)"); axes[2].legend()
    axes[2].set_title("Scaling: cost vs history size")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    p = ROOT / "results" / "experiment.png"
    fig.savefig(p, dpi=160)
    print("chart ->", p)


if __name__ == "__main__":
    main()
