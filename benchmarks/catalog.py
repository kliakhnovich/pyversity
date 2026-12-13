"""Full-catalog shortlist quality and membership on HetRec Last.fm."""

import hashlib
import logging
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.core.data import DatasetInfo, DatasetType, load_dataset
from benchmarks.core.embeddings import generate_embeddings
from benchmarks.core.runner import _create_training_data
from pyversity import mmr, smmr

CUTOFFS = (10, 100, 1000)
METRICS = (
    "recall",
    "ndcg",
    "intra_list_distance",
    "new_vs_mmr",
    "new_vs_retrieval",
    "new_vs_another_draw",
)


def _new_count(a: np.ndarray, b: np.ndarray) -> int:
    return len(a) - np.intersect1d(a, b, assume_unique=True).size


def _per_user(
    draws: list[np.ndarray], greedy: np.ndarray, retrieval: np.ndarray, target: int, features: np.ndarray
) -> list[list[float]]:
    output = []
    for k in CUTOFFS:
        lists = [draw[:k] for draw in draws]
        recall, ndcg, distance = [], [], []
        for ids in lists:
            hit_at = np.flatnonzero(ids == target)
            recall.append(bool(len(hit_at)))
            ndcg.append(1 / np.log2(hit_at[0] + 2) if len(hit_at) else 0)
            vecs = features[ids].astype(np.float64)
            total = vecs.sum(axis=0)
            mean_cosine = (total @ total - np.einsum("ij,ij->", vecs, vecs)) / (k * (k - 1))
            distance.append(1 - mean_cosine)
        pairs = [_new_count(a, b) for a, b in combinations(lists, 2)]
        output.append(
            [
                np.mean(recall),
                np.mean(ndcg),
                np.mean(distance),
                np.mean([_new_count(ids, greedy[:k]) for ids in lists]),
                np.mean([_new_count(ids, retrieval[:k]) for ids in lists]),
                np.mean(pairs) if pairs else 0,
            ]
        )
    return output


def compare_catalog(folder: Path) -> dict:
    """Rank the full catalog, scoring cold held-out targets as misses."""
    rng = np.random.default_rng(42)
    data = load_dataset(DatasetInfo("lastfm", str(folder), DatasetType.LASTFM, 1), min_interactions=1)
    eligible = np.flatnonzero(np.bincount(data.user_ids) >= 2)
    users = rng.choice(eligible, 1000, replace=False)
    targets = {u: rng.choice(data.item_ids[data.user_ids == u]) for u in users}
    train = _create_training_data(data, targets)
    vectors = generate_embeddings(train, dim=64, seed=42)
    available = np.bincount(train.item_ids, minlength=data.n_items) > 0
    available &= np.linalg.norm(vectors, axis=1) > 0
    observations: dict[str, list[list[list[float]]]] = {
        name: [] for name in ("retrieval", "mmr", "smmr_0.001", "smmr_0.1")
    }
    pool_sizes, missing = [], 0
    for index, u in enumerate(users):
        history = train.item_ids[train.user_ids == u]
        mask = available.copy()
        mask[history] = False
        ids = np.flatnonzero(mask)
        assert len(ids) >= max(CUTOFFS) and targets[u] not in history
        pool_sizes.append(len(ids))
        target = np.flatnonzero(ids == targets[u])
        target_pos = int(target[0]) if len(target) else -1
        missing += target_pos == -1
        features = vectors[ids]
        scores = features @ vectors[history].sum(axis=0)
        retrieval = np.argsort(-scores, kind="stable")[: max(CUTOFFS)]
        greedy = mmr(features, scores, max(CUTOFFS), diversity=0.5).indices
        rankings = {"retrieval": [retrieval], "mmr": [greedy]}
        for temperature in (0.001, 0.1):
            rankings[f"smmr_{temperature}"] = [
                smmr(
                    features,
                    scores,
                    max(CUTOFFS),
                    diversity=0.5,
                    temperature=temperature,
                    scale_factor=4,
                    seed=5 * int(u) + refresh,
                ).indices
                for refresh in range(5)
            ]
        for name, draws in rankings.items():
            assert all(len(np.unique(draw)) == max(CUTOFFS) for draw in draws)
            observations[name].append(_per_user(draws, greedy, retrieval, target_pos, features))
        if (index + 1) % 250 == 0:
            logging.getLogger(__name__).info("%d/%d users", index + 1, len(users))
    resamples = rng.integers(len(users), size=(2000, len(users)))
    output = {}
    for name, results in observations.items():
        array = np.asarray(results)
        rows = {}
        for j, k in enumerate(CUTOFFS):
            rows[k] = dict(zip(METRICS, array[:, j].mean(axis=0).tolist()))
            for col in (0, 1):
                delta = array[:, j, col] - np.asarray(observations["mmr"])[:, j, col]
                rows[k][f"{METRICS[col]}_delta_vs_mmr_95pct"] = np.quantile(
                    delta[resamples].mean(axis=1), [0.025, 0.975]
                ).tolist()
        output[name] = rows
    return {
        "dataset": "HetRec 2011 Last.fm, unfiltered catalog",
        "data_sha256": hashlib.sha256((folder / "user_artists.dat").read_bytes()).hexdigest(),
        "users": len(users),
        "items": data.n_items,
        "cold_targets_scored_as_misses": missing,
        "candidates_min_median_max": [
            min(pool_sizes),
            float(np.median(pool_sizes)),
            max(pool_sizes),
        ],
        "split_seed": 42,
        "refreshes": 5,
        "embedding_dim": 64,
        "scale_factor": 4,
        "diversity": 0.5,
        "metrics": output,
    }
