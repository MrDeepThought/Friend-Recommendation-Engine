"""Measure the latency of POST /predict_friends on a running server (spec 08, section 6).

Usage::

    uv run python scripts/bench_api.py --url http://localhost:8000 --n 200

Every request is for a different warm node, so each one misses the cache, provided the
server hasn't answered it before: restart the server, or change ``--seed``, to measure
again. The time is the client's, including HTTP; the server's own time is shown too.
"""

import argparse
import sys
import time

import httpx
import numpy as np


def sample_nodes(client: httpx.Client, n: int, seed: int) -> list[int]:
    """Return ``n`` distinct random warm nodes."""
    nodes: dict[int, None] = {}
    for attempt in range(20 * n):
        reply = client.get("/nodes/random", params={"bucket": "warm", "seed": seed + attempt})
        reply.raise_for_status()
        nodes.setdefault(reply.json()["node_id"])
        if len(nodes) == n:
            return list(nodes)
    raise SystemExit(f"Found only {len(nodes)} distinct warm nodes")


def summarise(name: str, values: list[float]) -> str:
    p50, p95 = np.percentile(values, [50, 95])
    return f"{name:<8} p50 {p50:7.1f} ms   p95 {p95:7.1f} ms   max {max(values):7.1f} ms"


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark. The exit code is 1 if a latency target given is missed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=200, help="requests, one node each")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p50-target", type=float, default=100.0, help="milliseconds")
    parser.add_argument("--p95-target", type=float, default=300.0, help="milliseconds")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.url, timeout=60) as client:
        health = client.get("/health")
        health.raise_for_status()
        info = health.json()
        print(
            f"{info['model']} ({info['run_id']}): {info['n_nodes']:,} nodes, "
            f"{info['n_edges']:,} edges"
        )
        nodes = sample_nodes(client, args.n, args.seed)
        total, server, strategies = [], [], {}
        for node in nodes:
            began = time.perf_counter()
            reply = client.post("/predict_friends", json={"node_id": node, "k": args.k})
            total.append(1000 * (time.perf_counter() - began))
            reply.raise_for_status()
            body = reply.json()
            server.append(body["latency_ms"])
            strategies[body["strategy"]] = strategies.get(body["strategy"], 0) + 1

    print(f"{len(nodes)} requests, k={args.k}, strategies {strategies}")
    print(summarise("client", total))
    print(summarise("server", server))
    p50, p95 = np.percentile(total, [50, 95])
    met = p50 < args.p50_target and p95 < args.p95_target
    print(
        f"target p50 < {args.p50_target:.0f} ms and p95 < {args.p95_target:.0f} ms: "
        f"{'met' if met else 'MISSED'}"
    )
    return 0 if met else 1


if __name__ == "__main__":
    sys.exit(main())
