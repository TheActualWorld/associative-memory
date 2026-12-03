"""CLI tool for querying hybrid vector-graph associative memory."""

import argparse
import sys

from .ambient_memory import ambient_recall


def main() -> None:
    parser = argparse.ArgumentParser(description="Query associative-memory knowledge graph")
    parser.add_argument("query", nargs="+", help="Search query")
    parser.add_argument("--nodes", type=int, default=6, help="Max nodes")
    parser.add_argument("--episodes", type=int, default=4, help="Max episodes")
    parser.add_argument("--messages", type=int, default=5, help="Max verbatim messages")
    args = parser.parse_args()

    q = " ".join(args.query).strip()
    out = ambient_recall(
        q,
        top_nodes=args.nodes,
        top_episodes=args.episodes,
        top_messages=args.messages,
    )
    if out:
        print(out)
    else:
        print("No matching memories found.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
