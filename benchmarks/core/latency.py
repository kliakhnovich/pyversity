from __future__ import annotations

import platform
import time
from collections.abc import Callable

import numpy as np

import pyversity


def run_latency_benchmark(
    candidate_sizes: list[int] | None = None,
    k: int = 10,
    embedding_dim: int = 256,
    n_runs: int = 10,
    seed: int = 42,
    strategies: list[pyversity.Strategy] | None = None,
) -> list[dict]:
    """
    Run synthetic latency benchmark with random embeddings.

    Measures how latency scales with number of candidates for each strategy.
    Uses 256d embeddings by default (common for modern embedding models).
    """
    if candidate_sizes is None:
        candidate_sizes = [100, 250, 500, 1000, 2000, 5000]

    rng = np.random.default_rng(seed)
    if strategies is None:
        strategies = [
            pyversity.Strategy.MMR,
            pyversity.Strategy.MSD,
            pyversity.Strategy.DPP,
            pyversity.Strategy.SSD,
            pyversity.Strategy.SMMR,
        ]

    results = []
    for num_candidates in candidate_sizes:
        embeddings = rng.standard_normal((num_candidates, embedding_dim)).astype(np.float32)
        scores = rng.uniform(0, 1, num_candidates).astype(np.float32)

        for strategy in strategies:
            latencies = []
            for _ in range(n_runs):
                start = time.perf_counter()
                pyversity.diversify(
                    embeddings=embeddings,
                    scores=scores,
                    k=k,
                    strategy=strategy,
                    diversity=0.5,
                    **(
                        {"seed": seed, "temperature": 0.01, "scale_factor": 1.5}
                        if strategy == pyversity.Strategy.SMMR
                        else {}
                    ),
                )
                latencies.append((time.perf_counter() - start) * 1000)

            results.append(
                {
                    "n_candidates": num_candidates,
                    "strategy": strategy.value,
                    "latency_ms": float(np.median(latencies)),
                    "latency_std": float(np.std(latencies)),
                }
            )

    return results


def measure_long_shortlists(
    *,
    shortlist_sizes: tuple[int, ...] = (10, 100, 1000),
    embedding_dim: int = 64,
    temperature: float = 0.1,
    scale_factor: float = 4,
) -> dict:
    """Time both rerankers on identical candidate pools while varying the output size."""
    rng = np.random.default_rng(42)
    rows = []
    for n in (10_000, 20_000):
        x = rng.normal(size=(n, embedding_dim)).astype(np.float32)
        relevance = rng.random(n).astype(np.float32)
        for k in shortlist_sizes:
            samples: dict[str, list[float]] = {"MMR": [], "SMMR": []}
            methods: list[tuple[Callable[..., pyversity.DiversificationResult], dict]] = [
                (pyversity.mmr, {}),
                (pyversity.smmr, {"temperature": temperature, "scale_factor": scale_factor, "seed": 42}),
            ]
            for run in range(24):
                for method, kwargs in methods if run % 2 == 0 else methods[::-1]:
                    start = time.perf_counter_ns()
                    result = method(x, relevance, k=k, diversity=0.5, **kwargs)
                    ms = (time.perf_counter_ns() - start) / 1e6
                    assert len(np.unique(result.indices)) == k
                    if run >= 4:
                        samples[method.__name__.upper()].append(ms)
            rows.append(
                {
                    "candidates": n,
                    "k": k,
                    "median_ms": {method: float(np.median(values)) for method, values in samples.items()},
                    "samples_ms": samples,
                }
            )
    return {
        "platform": platform.platform(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "seed": 42,
        "embedding_dim": embedding_dim,
        "warmups": 4,
        "measured_calls_per_method": 20,
        "diversity": 0.5,
        "temperature": temperature,
        "scale_factor": scale_factor,
        "blas_threads": 1,
        "rows": rows,
    }
