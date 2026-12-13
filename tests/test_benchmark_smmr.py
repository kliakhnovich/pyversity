"""Regression cases for grid resumption and per-table temperature selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.core import report, runner
from benchmarks.core.config import BenchmarkConfig
from benchmarks.core.data import InteractionData
from pyversity import Strategy


def _toy() -> InteractionData:
    rng = np.random.default_rng(42)
    return InteractionData(
        np.repeat(np.arange(20), 8), np.concatenate([rng.choice(30, 8, replace=False) for _ in range(20)]), 20, 30
    )


def test_sampling_is_independent_of_grid_order() -> None:
    """Changing grid order and evaluating a single point reproduce the same means."""
    data = _toy()
    cfg = BenchmarkConfig(strategies=[Strategy.SMMR], diversity_values=[0.5], k=4, sample_users=7)
    profiles, eligible = runner._profiles(data)
    points = runner._points(cfg)

    def run(points_to_test: list, split: int = 0) -> list:
        return runner._evaluate_run(cfg, data, profiles, eligible, split, points_to_test)[0]

    values = run(points)
    assert values == run(points[::-1])
    assert run(points[:1]) == values[:1]
    assert values != run(points, 1)


def _row(
    strategy: str,
    d: float,
    ndcg: float,
    diversity: float,
    temperature: float | None = None,
    factor: float | None = None,
) -> dict:
    return {
        **runner._settings((strategy, d, temperature, 4.0 if temperature is not None and factor is None else factor)),
        "mrr": ndcg,
        "ndcg@10": ndcg,
        "ilad": diversity,
        "ilmd": diversity,
    }


@pytest.mark.parametrize("mismatch", [True, False])
def test_legacy_controls_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: bool) -> None:
    """After interruption, only verified configurations survive and no key appears twice."""
    cfg = BenchmarkConfig(dataset="lastfm", output_dir=tmp_path, n_runs=2, strategies=[Strategy.MMR, Strategy.SMMR])
    old = [_row("mmr", d, 0.1, 0.2) for d in cfg.diversity_values]
    history = {"0": old, "1": [dict(row) for row in old]}
    if mismatch:
        history["1"][-1]["ilmd"] += 0.01
    path = tmp_path / "lastfm.json"
    old_text = json.dumps(
        {
            "config": {k: getattr(cfg, k) for k in ("seed", "k", "n_runs", "sample_users", "embedding_dim")},
            "per_run_results": history,
        }
    )
    path.write_text(old_text)
    calls = []

    def evaluate(
        config: BenchmarkConfig, data: InteractionData, profiles: list, eligible: np.ndarray, run_idx: int, points: list
    ) -> tuple[list, int]:
        calls.append((run_idx, points))
        if len(calls) == 2:
            raise InterruptedError
        return [_row(s, d, 0.1, 0.2, t, f) for s, d, t, f in points], 20

    monkeypatch.setattr(runner, "load_dataset", lambda *args: _toy())
    monkeypatch.setattr(runner, "_evaluate_run", evaluate)
    with pytest.raises(InterruptedError):
        runner.run_benchmark(cfg)
    assert path.read_text() == old_text
    result = runner.run_benchmark(cfg)
    assert [i for i, _ in calls] == ([0, 1, 1, 0, 1] if mismatch else [0, 1, 1])
    assert all(
        len(split) == len({runner._key(p) for p in split}) == 110 for split in result["per_run_results"].values()
    )
    assert runner.run_benchmark(cfg) == result
    # Remove one cell from a published run and discard the private stage, as on a fresh checkout.
    split = result["per_run_results"]["0"]
    missing = runner._key(split.pop())
    path.write_text(json.dumps(result))
    runner.run_benchmark(cfg)
    assert calls[-1] == (0, [missing])


def test_table_selection_and_coverage() -> None:
    """Each floor has its own winner, shared bounds, a temperature tie-break and explicit missing coverage."""
    points = [
        _row("mmr", 0, 1, 0.1),
        _row("smmr", 0.5, 1, 0.2, 0.001),
        _row("smmr", 0.5, 1, 0.2, 0.01),
        _row("smmr", 0.7, 0.995, 0.4, 0.01),
        _row("smmr", 0.9, 0.96, 0.6, 0.1),
    ]
    assert [report._select(points, f)[0]["smmr"]["temperature"] for f in (None, 0.99, 0.95)] == [0.001, 0.01, 0.1]
    result = report._select([points[0], points[-1]], 0.99)
    assert "smmr" not in result[0]
    assert "SMMR (0/4)" in report._summary({"lastfm": result}, 0.99)
    assert "Below floor" in report._smmr_details(
        {"lastfm": result}, {"lastfm": [points[0], _row("smmr", 0.5, 0.9, 0.3, 0.001)]}, 0.99
    )


def test_report_requires_each_configuration_on_each_split() -> None:
    """A missing or duplicated cell cannot count as a full ten-split temperature grid."""
    grid = [_row(s, d, 0.1, 0.2, t, f) for s, d, t, f in runner._points(report.CONFIG)]
    runs = {str(i): list(grid) for i in range(10)}
    assert len(report._dataset_points({"per_run_results": runs})) == 161
    for split in runs.values():
        split.insert(0, _row("smmr", 0.5, 0.1, 0.2, 1.0))
    assert len(report._dataset_points({"per_run_results": runs})) == 161
    runs["9"][-1] = runs["9"][-2]
    selected = report._dataset_points({"per_run_results": runs})
    assert len(selected) == 44 and not any(p["strategy"] == "smmr" for p in selected)


def test_published_curves_do_not_replace_paired_measurements(tmp_path: Path) -> None:
    """Keep archived curve values out of the leaderboards and ignore archives for different runs."""
    split = [_row("mmr", d, 0.25, 0.2) for d in report.CONFIG.diversity_values]
    runs = {str(i): split for i in range(10)}
    data = {"config": {"k": 10, "seed": 42}, "per_run_results": runs}
    path = tmp_path / "lastfm.json"
    path.write_text(json.dumps(data))
    archive = tmp_path / "smmr" / path.name
    archive.parent.mkdir()
    published = [_row("mmr", 0, 0.20, 0.2)]
    archive.write_text(
        json.dumps(
            {
                "base_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "input_protocol": {},
                "per_run_results": {i: [] for i in runs},
                "published_baselines": published,
            }
        )
    )
    paired, curves = report._report_points(path)
    assert len(paired) == len(split) and all(row["ndcg@10"] == 0.25 for row in paired)
    assert curves == published
    runs["0"] = [_row("mmr", d, 0.5, 0.2) for d in report.CONFIG.diversity_values]
    path.write_text(json.dumps(data))
    paired, curves = report._report_points(path)
    assert curves == paired and all(row["ndcg@10"] == 0.275 for row in paired)


def test_blocked_neighbors_match_dense_retrieval() -> None:
    """A block boundary preserves neighbor weights and CSR tie ordering."""
    from benchmarks.core.embeddings import compute_similarity_matrix

    embeddings = np.random.default_rng(42).standard_normal((300, 64)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    full = embeddings @ embeddings.T
    np.fill_diagonal(full, -np.inf)
    actual = compute_similarity_matrix(embeddings, top_k=10)
    for i, row in enumerate(full):
        expected = np.sort(np.argpartition(row, -10)[-10:])
        np.testing.assert_array_equal(actual.getrow(i).indices, expected)
        np.testing.assert_allclose(actual.getrow(i).data, row[expected], atol=1e-6)


def test_download_finds_required_file_in_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A flat Last.fm archive can populate a directory left over from an interrupted download."""
    import io
    import zipfile
    from unittest.mock import MagicMock

    from benchmarks import __main__ as cli
    from benchmarks.core.data import DatasetInfo, DatasetType

    target = tmp_path / "lastfm"
    target.mkdir()
    (target / "unrelated").touch()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("user_artists.dat", "test data")
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [buffer.getvalue()]
    get = MagicMock(return_value=response)
    data = DatasetInfo("lastfm", str(target), DatasetType.LASTFM, 1, "https://example.test/lastfm.zip")
    monkeypatch.setattr(cli, "DATASET_REGISTRY", {"lastfm": data})
    monkeypatch.setattr(cli.requests, "get", get)
    cli.cmd_download()
    cli.cmd_download()
    assert (target / "user_artists.dat").read_text() == "test data"
    get.assert_called_once()


def test_cli_skips_only_complete_grids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete published grid needs no raw data, while one absent cell invokes the runner."""
    from unittest.mock import Mock

    from benchmarks import __main__ as cli

    cfg = BenchmarkConfig(
        dataset="lastfm", n_runs=1, rating_threshold=1.0, output_dir=tmp_path, extra_smmr_diversities=(0.95, 0.99)
    )
    grid = [_row(s, d, 0.1, 0.2, t, f) for s, d, t, f in runner._points(cfg)]
    saved = {
        "dataset": "lastfm",
        "protocol": runner._protocol(cfg, _toy()),
        "filters": {"min_interactions": 5, "rating_threshold": 1.0},
        "per_run_results": {"0": grid},
    }
    path = tmp_path / "lastfm.json"
    path.write_text(json.dumps(saved))
    launch = Mock()
    monkeypatch.setattr(cli, "run_benchmark", launch)
    cli.cmd_run(1, datasets=["lastfm"], output_dir=tmp_path)
    launch.assert_not_called()
    grid.pop()
    path.write_text(json.dumps(saved))
    cli.cmd_run(1, datasets=["lastfm"], output_dir=tmp_path)
    launch.assert_called_once()


def test_pareto_adds_only_one_smmr_series(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain all native curves and show the fixed SMMR sweep exactly once."""
    from matplotlib.figure import Figure

    rows = [dict(_row(s, d, 1 - d / 10, d), dataset="lastfm") for s in ("mmr", "msd", "dpp", "ssd") for d in (0, 1)]
    for factor, temperature, diversity in [(1.5, 0.01, 0), (1.5, 0.01, 1), (2, 0.01, 0.5), (1.5, 0.1, 0.5)]:
        rows.append(dict(_row("smmr", diversity, 0.99, diversity, temperature, factor), dataset="lastfm"))
    plotted = {}

    def capture(figure: Figure, *args: object, **kwargs: object) -> None:
        for line in figure.axes[0].lines:
            plotted[line.get_label()] = (np.asarray(line.get_xdata()).tolist(), np.asarray(line.get_ydata()).tolist())

    monkeypatch.setattr(Figure, "savefig", capture)
    report.generate_pareto_plot(rows, tmp_path / "pareto_ilad.png")
    assert list(plotted) == ["MMR", "MSD", "DPP", "SSD", "SMMR"]
    for name in ("MMR", "MSD", "DPP", "SSD"):
        assert plotted[name] == ([0, 1], [1, 0.9])
    assert plotted["SMMR"] == ([0, 1], [0.99, 0.99])
