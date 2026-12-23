"""Baseline vs shared-memory token benchmark (Theme 08 deliverable)."""
import argparse
import json
import pathlib

from .agents import run_baseline, run_shared_memory
from .meko_client import make_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true",
                    help="use real Meko Cloud (needs MEKO_API_KEY)")
    args = ap.parse_args()

    base = run_baseline()
    shared = run_shared_memory(make_client(live=args.live))
    saved = 1 - shared["total_tokens"] / base["total_tokens"]
    report = {"baseline": base, "shared_memory": shared,
              "token_reduction_pct": round(saved * 100, 1),
              "live_meko": args.live}
    out = pathlib.Path(__file__).parent.parent / "results" / "benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"stuffing:      {base['total_tokens']:>7} tokens "
          f"{base['tokens_per_turn']}")
    print(f"shared memory: {shared['total_tokens']:>7} tokens "
          f"{shared['tokens_per_turn']}")
    print(f"reduction: {report['token_reduction_pct']}%  -> {out}")


if __name__ == "__main__":
    main()
