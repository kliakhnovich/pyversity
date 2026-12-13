from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import numpy as np
from filelock import FileLock
from threadpoolctl import threadpool_info
from tqdm import tqdm

import pyversity
from benchmarks.core.config import BenchmarkConfig
from benchmarks.core.data import DATASET_REGISTRY, DatasetInfo, InteractionData, load_dataset
from benchmarks.core.embeddings import compute_similarity_matrix, generate_embeddings, get_candidates
from benchmarks.core.metrics import ilad, ilmd, mrr, ndcg

logger = logging.getLogger(__name__)
METRICS = ("mrr", "ndcg@10", "ilad", "ilmd")
Point = tuple[str, float, Optional[float], Optional[float]]


def _key(row: dict) -> Point:
    return (
        row["strategy"],
        row["diversity"],
        row.get("temperature"),
        row.get("scale_factor", 4.0 if row["strategy"] == "smmr" else None),
    )


def _settings(point: Point) -> dict:
    strategy, diversity, temperature, scale_factor = point
    row = {"strategy": strategy, "diversity": diversity}
    if temperature is not None:
        row.update(temperature=temperature, scale_factor=scale_factor)
    return row


def _points(config: BenchmarkConfig) -> list[Point]:
    points: list[Point] = []
    for strategy in config.strategies:
        if strategy == pyversity.Strategy.SMMR:
            diversities = sorted(set(config.diversity_values).union(config.extra_smmr_diversities))
            points.extend(
                (strategy.value, d, t, f)
                for d in diversities
                for t in config.temperatures
                for f in config.scale_factors
            )
        else:
            points.extend((strategy.value, d, None, None) for d in config.diversity_values)
    return points


def _aggregate(rows: list[dict], *, std: bool = False) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[_key(row)].append([row[m] for m in METRICS])
    output = []
    for key in sorted(groups):
        values = np.asarray(groups[key])
        row = _settings(key)
        row.update(zip(METRICS, values.mean(axis=0).tolist()))
        if std:
            row.update(zip((f"{m}_std" for m in METRICS), values.std(axis=0).tolist()))
        output.append(row)
    return output


def _create_training_data(data: InteractionData, holdout_map: dict[int, int]) -> InteractionData:
    """Remove the sampled user/item edges before fitting embeddings or retrieving candidates."""
    targets = np.full(data.n_users, -1, dtype=data.item_ids.dtype)
    for user, item in holdout_map.items():
        targets[user] = item
    keep = targets[data.user_ids] != data.item_ids
    return InteractionData(data.user_ids[keep], data.item_ids[keep], data.n_users, data.n_items)


def _evaluate_run(
    config: BenchmarkConfig,
    data: InteractionData,
    profiles: list[np.ndarray],
    eligible: np.ndarray,
    run_idx: int,
    points: list[Point],
) -> tuple[list[dict], int]:
    seed = config.seed + run_idx
    rng = np.random.default_rng(seed)
    users = rng.choice(eligible, min(len(eligible), config.sample_users), replace=False)
    targets = {u: profiles[u][rng.integers(len(profiles[u]))] for u in users}
    train = _create_training_data(data, targets)
    embeddings = generate_embeddings(train, dim=config.embedding_dim, seed=seed)
    similarity = compute_similarity_matrix(embeddings, top_k=100)
    rows = []
    n_evaluated = 0
    for user in tqdm(users, desc=f"Split {run_idx + 1}", disable=None):
        target = targets[user]
        profile = profiles[user][profiles[user] != target]
        ids, scores = get_candidates(profile, similarity, config.topk_similar_per_item, config.max_candidates)
        if not len(profile) or len(ids) < config.k:
            continue
        n_evaluated += 1
        features = embeddings[ids]
        # Independent of the holdout RNG and iteration order; pair draws across the grid.
        sample_seed = int(np.random.SeedSequence([seed, int(user)]).generate_state(1, dtype=np.uint64)[0])
        for point in points:
            strategy, diversity, temperature, scale_factor = point
            options = (
                {}
                if temperature is None
                else {"temperature": temperature, "scale_factor": scale_factor, "seed": sample_seed}
            )
            result = pyversity.diversify(features, scores, config.k, strategy, diversity, **options)
            selected = ids[result.indices]
            relevant = np.array([target])
            rows.append(
                dict(
                    _settings(point),
                    mrr=mrr(selected, relevant),
                    **{
                        "ndcg@10": ndcg(selected, relevant, k=10),
                        "ilad": ilad(selected, embeddings),
                        "ilmd": ilmd(selected, embeddings),
                    },
                )
            )
    if not n_evaluated:
        raise ValueError(f"No eligible users with at least {config.k} candidates")
    return _aggregate(rows), n_evaluated


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _matches_control(historical: list[dict], measured: dict[Point, dict]) -> bool:
    for point in historical:
        key = _key(point)
        if key not in measured or not np.allclose(
            [point[m] for m in METRICS], [measured[key][m] for m in METRICS], rtol=1e-4, atol=1e-6
        ):
            return False
    return True


def run_benchmark(config: BenchmarkConfig, *, overwrite: bool = False) -> dict:
    """Complete missing grid points and publish a dataset only after all requested runs finish."""
    if config.dataset is None or config.n_runs < 1:
        raise ValueError("A dataset and a positive number of runs are required")
    info = DATASET_REGISTRY[config.dataset] if isinstance(config.dataset, str) else config.dataset
    config.output_dir.mkdir(parents=True, exist_ok=True)
    state_dir = config.output_dir / ".work" / info.name
    state_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(state_dir / "run.lock")):
        return _run_locked(config, info, state_dir, overwrite)


def _complete(rows: list[dict], expected: set[Point]) -> bool:
    keys = {_key(row) for row in rows}
    return len(keys) == len(rows) and expected <= keys


def _read_result(path: Path) -> dict:
    """Load split measurements and the matched, separately stored SMMR sweep."""
    raw = path.read_bytes()
    result = json.loads(raw)
    supplement = path.parent / "smmr" / path.name
    if supplement.is_file():
        extra = json.loads(supplement.read_text())
        if hashlib.sha256(raw).hexdigest() == extra["base_sha256"]:
            if not all(result.get("protocol", {}).get(k) == v for k, v in extra["input_protocol"].items()):
                raise ValueError(f"{path.stem}: inputs differ from the published comparison")
            result["published_baselines"] = extra["published_baselines"]
            for index, rows in result["per_run_results"].items():
                result["per_run_results"][index] = [r for r in rows if r["strategy"] != "smmr"] + extra[
                    "per_run_results"
                ][index]
            result["results"] = _aggregate([r for rows in result["per_run_results"].values() for r in rows], std=True)
    return result


def has_complete_grid(config: BenchmarkConfig, info: DatasetInfo) -> bool:
    """Check a published grid before a CLI run that might otherwise download data."""
    path = config.output_dir / f"{info.name}.json"
    if not path.is_file():
        return False
    saved = _read_result(path)
    protocol = saved.get("protocol", {})
    requested = ("seed", "sample_users", "k", "embedding_dim", "topk_similar_per_item", "max_candidates")
    if not all(protocol.get(field) == getattr(config, field) for field in requested):
        return False
    filters = {"min_interactions": config.min_interactions, "rating_threshold": config.rating_threshold}
    if saved.get("dataset") != info.name or saved.get("filters") != filters or protocol.get("version") != 1:
        return False
    expected = set(_points(config))
    runs = saved.get("per_run_results", {})
    return all(_complete(runs.get(str(i), []), expected) for i in range(config.n_runs))


def _profiles(data: InteractionData) -> tuple[list[np.ndarray], np.ndarray]:
    counts = np.bincount(data.user_ids, minlength=data.n_users)
    eligible = np.flatnonzero(counts >= 2)
    order = np.argsort(data.user_ids, kind="stable")
    profiles = np.split(data.item_ids[order], counts.cumsum()[:-1])
    del order
    return profiles, eligible


def _protocol(config: BenchmarkConfig, data: InteractionData) -> dict:
    digest = hashlib.sha256()
    for array in (data.user_ids, data.item_ids):
        digest.update(np.ascontiguousarray(array).data)
    return dict(
        seed=config.seed,
        sample_users=config.sample_users,
        k=config.k,
        embedding_dim=config.embedding_dim,
        topk_similar_per_item=config.topk_similar_per_item,
        max_candidates=config.max_candidates,
        input_sha256=digest.hexdigest(),
        version=1,
        environment={
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pyversity")},
            "blas": [
                {k: pool.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
                for pool in threadpool_info()
                if pool["user_api"] == "blas"
            ],
            "thread_limits": {
                k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
            },
        },
    )


def _migration_modes(legacy: bool, failure: Path, failure_key: dict) -> list[str]:
    if not legacy:
        return ["current"]
    if failure.exists() and json.loads(failure.read_text()) == failure_key:
        return ["rebuild"]
    return ["backfill", "rebuild"]


def _run_locked(config: BenchmarkConfig, info: DatasetInfo, state_dir: Path, overwrite: bool) -> dict:
    output = config.output_dir / f"{info.name}.json"
    previous = _read_result(output) if output.exists() and not overwrite else {}
    config = replace(config, n_runs=max(config.n_runs, previous.get("config", {}).get("n_runs", 0)))
    data = load_dataset(info, config.min_interactions, config.rating_threshold)
    protocol = _protocol(config, data)
    expected = set(_points(config))
    old_protocol = previous.get("protocol")
    compatible = old_protocol == protocol
    legacy = bool(previous) and old_protocol is None
    old_config = previous.get("config", {})
    if legacy and any(old_config.get(k) != protocol[k] for k in ("seed", "sample_users", "k", "embedding_dim")):
        legacy = False
    history = previous.get("per_run_results", {}) if compatible or legacy else {}
    filters = {"min_interactions": config.min_interactions, "rating_threshold": config.rating_threshold}
    if (
        compatible
        and old_config.get("n_runs") == config.n_runs
        and all(_complete(history.get(str(i), []), expected) for i in range(config.n_runs))
    ):
        if previous.get("filters") != filters:
            previous["filters"] = filters
            _write(output, previous)
        return previous

    legacy_digest = hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest() if legacy else None
    profiles, eligible = _profiles(data)
    # Stage checkpoints separately from the published legacy JSON. A failed control
    # invalidates all its rows, including earlier splits that happened to agree.
    failure = state_dir / "failed-control.json"
    failure_key = dict(source=legacy_digest, protocol=protocol)
    modes = _migration_modes(legacy, failure, failure_key)
    for mode in modes:
        stage = state_dir / mode
        stage.mkdir(exist_ok=True)
        use_history = mode == "backfill" or (mode == "current" and compatible)
        runs, evaluated = {}, {}
        for i in range(config.n_runs):
            run = str(i)
            checkpoint = stage / f"{i}.json"
            cached = json.loads(checkpoint.read_text()) if checkpoint.exists() and not overwrite else {}
            cached_ok = cached.get("protocol") == protocol and (
                mode != "backfill" or cached.get("source") == legacy_digest
            )
            saved = {_key(row): row for row in (history.get(run, []) if use_history else [])}
            if cached_ok:
                saved.update({_key(row): row for row in cached["rows"]})
            missing = expected - saved.keys()
            check_legacy = mode == "backfill" and run in history and not (cached_ok and cached.get("verified_legacy"))
            controls = [r for r in history.get(run, []) if r["strategy"] == "mmr"] if check_legacy else []
            if check_legacy and {r["diversity"] for r in controls} != {i / 10 for i in range(11)}:
                logger.warning("Incomplete legacy MMR control for %s, rebuilding", info.name)
                _write(failure, failure_key)
                break
            requested = sorted(missing | {_key(row) for row in controls})
            count = cached.get("evaluated_users") if cached_ok else previous.get("evaluated_users", {}).get(run)
            if requested:
                logger.info(
                    "%s split %d/%d: %d configurations (%s)", info.name, i + 1, config.n_runs, len(requested), mode
                )
                new, count = _evaluate_run(config, data, profiles, eligible, i, requested)
                measured = {_key(row): row for row in new}
                if not _matches_control(controls, measured):
                    logger.warning("%s split %d: MMR control differs; rebuilding all splits", info.name, i + 1)
                    _write(failure, failure_key)
                    break
                saved.update({key: measured[key] for key in missing})
            runs[run] = [saved[key] for key in sorted(saved)]
            evaluated[run] = count
            _write(
                checkpoint,
                dict(
                    protocol=protocol,
                    source=legacy_digest,
                    rows=runs[run],
                    evaluated_users=count,
                    verified_legacy=mode == "backfill",
                ),
            )
        else:
            output_data = dict(
                dataset=info.name,
                timestamp=datetime.now(timezone.utc).isoformat(),
                config=dict(
                    old_config,
                    n_users=data.n_users,
                    n_items=data.n_items,
                    n_interactions=len(data.user_ids),
                    sample_users=config.sample_users,
                    n_runs=config.n_runs,
                    k=config.k,
                    seed=config.seed,
                    embedding_dim=config.embedding_dim,
                    total_evaluations=sum(n or 0 for n in evaluated.values()),
                ),
                protocol=protocol,
                filters=filters,
                evaluated_users=evaluated,
                per_run_results=runs,
                results=_aggregate([row for split in runs.values() for row in split], std=True),
            )
            _write(output, output_data)
            return output_data
    raise RuntimeError("Dataset reconstruction failed")
