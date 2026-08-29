#!/usr/bin/env python
"""photo-lessons runner.

  .venv/bin/python run.py --episode etl
  .venv/bin/python run.py --episode etl --shots s01_hook,s05_transform_grind
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from graph import build_graph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--shots", help="comma-separated shot ids (subset run)")
    args = ap.parse_args()

    graph = build_graph()
    state = {"episode": args.episode,
             "only_shots": args.shots.split(",") if args.shots else None}
    final = graph.invoke(state, {"recursion_limit": 50})
    print("\nfinal:", final.get("final"))
    for d in final.get("degraded", []):
        print("DEGRADED:", d)


if __name__ == "__main__":
    main()
