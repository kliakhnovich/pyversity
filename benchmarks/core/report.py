from __future__ import annotations

import json
import logging
from pathlib import Path
from statistics import mean

from benchmarks.core.config import BenchmarkConfig
from benchmarks.core.data import DATASET_REGISTRY
from benchmarks.core.latency import run_latency_benchmark
from benchmarks.core.runner import _aggregate, _key, _points, _read_result

logger = logging.getLogger(__name__)
CONFIG = BenchmarkConfig(extra_smmr_diversities=(0.95, 0.99))
STRATEGIES = [strategy.value for strategy in CONFIG.strategies]
NAMES = {
    "ml-32m": "MovieLens-32M",
    "lastfm": "Last.fm",
    "amazon-video-games": "Amazon Video Games",
    "goodreads": "Goodreads",
}
OBJECTIVES = {"Accuracy": None, "Diversity at ≥99% relevance": 0.99, "Diversity at ≥95% relevance": 0.95}


def _score(row: dict, baseline: dict, maxima: dict) -> float:
    gains = []
    for metric in ("ilad", "ilmd"):
        span = maxima[metric] - baseline[metric]
        if span <= 0:
            return 0.0
        gains.append(min(1.0, max(0.0, (row[metric] - baseline[metric]) / span)))
    return (gains[0] * gains[1]) ** 0.5


def _select(points: list[dict], floor: float | None, *, published: bool = False) -> tuple[dict, dict, dict]:
    """Select one averaged configuration per strategy, using common feasible maxima."""
    baseline = next(p for p in points if _key(p) == ("mmr", 0.0, None, None))
    feasible = [p for p in points if floor is None or p["ndcg@10"] >= floor * baseline["ndcg@10"]]
    reference = [p for p in feasible if p["strategy"] != "smmr"] if published else feasible
    maxima = {m: max(p[m] for p in reference) for m in ("ilad", "ilmd")}
    winners = {}
    for strategy in STRATEGIES:
        candidates = [p for p in feasible if p["strategy"] == strategy]
        if candidates:
            best = max(
                candidates,
                key=lambda p: (
                    _score(p, baseline, maxima) if floor else 0,
                    p["ndcg@10"],
                    -p["diversity"],
                    -p.get("temperature", 0),
                    -p.get("scale_factor", 0),
                ),
            )
            winners[strategy] = dict(best, score=_score(best, baseline, maxima))
    return winners, baseline, maxima


def _dataset_points(data: dict) -> list[dict]:
    """Average only complete per-strategy grids, with equal weight for each split."""
    runs = data["per_run_results"]
    expected = _points(CONFIG)
    complete: list[dict] = []
    for strategy in STRATEGIES:
        grid = {p for p in expected if p[0] == strategy}
        splits = [[row for row in runs.get(str(i), []) if _key(row) in grid] for i in range(CONFIG.n_runs)]
        if all(len(split) == len(grid) and {_key(row) for row in split} == grid for split in splits):
            complete.extend(row for split in splits for row in split)
    return _aggregate(complete)


def _gain(value: float, base: float) -> float:
    return 100 * (value / base - 1)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _summary(winners: dict, floor: float | None) -> str:
    ranked, missing = [], []
    for strategy in STRATEGIES:
        selected = [(w[strategy], b) for w, b, _ in winners.values() if strategy in w]
        if len(selected) != len(DATASET_REGISTRY):
            missing.append(f"{strategy.upper()} ({len(selected)}/4)")
            continue
        score = mean(row["score"] for row, _ in selected)
        changes = [mean(_gain(row[m], base[m]) for row, base in selected) for m in ("ndcg@10", "ilad", "ilmd")]
        cells = [strategy.upper(), *([f"{score:.3f}"] if floor else []), *[f"{v:+.2f}%" for v in changes]]
        ranked.append((score if floor else changes[0], cells))
    headers = ["Strategy", *(["Diversity Score"] if floor else []), "nDCG@10 Δ", "ILAD Δ", "ILMD Δ"]
    result = _table(headers, [cells for _, cells in sorted(ranked, reverse=True)])
    if missing:
        result += "\n\nOutside the four-dataset ranking: " + ", ".join(missing) + "."
    return result


def _smmr_details(winners: dict, datasets: dict, floor: float | None) -> str:
    rows = []
    for name in DATASET_REGISTRY:
        if name not in winners:
            rows.append([NAMES[name], "Incomplete", "—", "—", "—", "—", "—"])
            continue
        selected, base, maxima = winners[name]
        fixed = next((p for p in datasets[name] if _key(p) == ("smmr", 0.5, 0.001, 4.0)), None)
        best = selected.get("smmr")
        label = (
            f"{best.get('scale_factor', 4):g} / {best['temperature']:g} / {best['diversity']:g}"
            if best
            else ("Below floor" if fixed else "Incomplete")
        )

        def metrics(point: dict | None) -> list[str]:
            if point is None:
                return ["—", "—"]
            return [f"{point['ndcg@10']:.5f}", f"{_score(point, base, maxima):.3f}"]

        passes = (
            "—" if fixed is None or floor is None else ("yes" if fixed["ndcg@10"] >= floor * base["ndcg@10"] else "no")
        )
        rows.append([NAMES[name], label, *metrics(best), *metrics(fixed), passes])
    return _table(
        [
            "Dataset",
            "Selected factor / T / diversity",
            "nDCG@10",
            "Score",
            "Default nDCG@10",
            "Default score",
            "Default meets floor",
        ],
        rows,
    )


COLORS = {"mmr": "#e74c3c", "msd": "#2ecc71", "dpp": "#3498db", "ssd": "#9b59b6", "smmr": "#b45c00"}
MARKERS = {"mmr": "o", "msd": "s", "dpp": "^", "ssd": "D", "smmr": "P"}


def generate_pareto_plot(all_data: list[dict], output_path: Path, diversity_metric: str = "ilad") -> None:
    """Generate Pareto frontier plot showing relevance vs diversity tradeoff."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    datasets = sorted(set(point["dataset"] for point in all_data))
    strategies = STRATEGIES

    name_map = {
        "ml-32m": "MovieLens-32M",
        "lastfm": "Last.FM",
        "amazon-video-games": "Amazon Video Games",
        "goodreads": "Goodreads",
    }

    metric_label = "ILAD (Avg Diversity)" if diversity_metric == "ilad" else "ILMD (Min Diversity)"

    for ax, dataset in zip(axes, datasets):
        points = [
            p
            for p in all_data
            if p["dataset"] == dataset
            and (p["strategy"] != "smmr" or (p.get("scale_factor") == 1.5 and p.get("temperature") == 0.01))
        ]
        for strategy in strategies:
            strategy_points = [p for p in points if p["strategy"] == strategy]
            strategy_points = sorted(strategy_points, key=lambda x: x["diversity"])

            if strategy_points:
                x_vals = [p[diversity_metric] for p in strategy_points]
                y_vals = [p["ndcg@10"] for p in strategy_points]
                ax.plot(
                    x_vals,
                    y_vals,
                    color=COLORS[strategy],
                    marker=MARKERS[strategy],
                    linestyle="--" if strategy == "smmr" else "-",
                    label=strategy.upper(),
                    markersize=7,
                    linewidth=2.5,
                    alpha=0.8,
                )

        baseline = next((p for p in points if p["strategy"] == "mmr" and p["diversity"] == 0), None)
        if baseline:
            for floor, marker, size in ((0.95, "*", 200), (0.99, "D", 100)):
                feasible = [p for p in points if p["ndcg@10"] >= floor * baseline["ndcg@10"]]
                best = max(feasible, key=lambda p: (p[diversity_metric], p["ndcg@10"], -p["diversity"]))
                ax.scatter(
                    best[diversity_metric],
                    best["ndcg@10"],
                    marker=marker,
                    s=size,
                    c=COLORS[best["strategy"]],
                    edgecolors="black",
                    linewidths=1,
                    zorder=10,
                )

        ax.set_xlabel(f"{metric_label} →", fontsize=10)
        ax.set_ylabel("nDCG@10 (Relevance) →", fontsize=10)
        ax.set_title(name_map.get(dataset, dataset), fontsize=12, fontweight="bold")
        # ILAD data is mostly on the right, ILMD data more spread out
        legend_loc = "upper left" if diversity_metric == "ilad" else "upper right"
        ax.legend(loc=legend_loc, fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim(0.0, 1.05)

    if diversity_metric == "ilad":
        title = "Relevance vs Average Pairwise Diversity (nDCG@10 vs ILAD)"
    else:
        title = "Relevance vs Minimum Pairwise Diversity (nDCG@10 vs ILMD)"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_latency_plot(output_path: Path) -> None:
    """Generate latency scaling plot using synthetic benchmark."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette="muted")
    logger.info("Running synthetic latency benchmark...")
    results = run_latency_benchmark()
    output_path.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(10, 6))

    strategies = STRATEGIES

    for strategy in strategies:
        points = [r for r in results if r["strategy"] == strategy]
        points = sorted(points, key=lambda x: x["n_candidates"])

        x_vals = [p["n_candidates"] for p in points]
        y_vals = [p["latency_ms"] for p in points]

        ax.plot(
            x_vals,
            y_vals,
            color=COLORS[strategy],
            marker=MARKERS[strategy],
            linestyle="--" if strategy == "smmr" else "-",
            label=strategy.upper(),
            markersize=8,
            linewidth=2.5,
            alpha=0.8,
        )

    ax.set_xlabel("Number of Candidates (n)", fontsize=11)
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title("Latency Scaling by Strategy (k=10, d=256)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_shortlist_latency(measurements: dict, output: Path) -> None:
    """Plot paired MMR/SMMR medians and their ratio for each measured shortlist size."""
    import matplotlib.pyplot as plt

    rows = measurements["rows"]
    sizes = sorted({row["candidates"] for row in rows})
    maxima = max(max(row["median_ms"].values()) for row in rows)
    with plt.style.context("default"):
        fig, axes = plt.subplots(1, len(sizes), figsize=(11, 4.8), sharey=True, squeeze=False)
        for ax, size in zip(axes[0], sizes):
            group = sorted((row for row in rows if row["candidates"] == size), key=lambda row: row["k"])
            for method, offset, color in (("MMR", -0.18, "#3D5385"), ("SMMR", 0.18, "#33A28D")):
                times = [row["median_ms"][method] for row in group]
                bars = ax.bar([i + offset for i in range(len(group))], times, 0.34, color=color, label=method)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            ratios = [row["median_ms"]["MMR"] / row["median_ms"]["SMMR"] for row in group]
            ax.set_xticks(range(len(group)), [f"k = {row['k']:,}\n{ratio:.2f}×" for row, ratio in zip(group, ratios)])
            ax.set_title(f"{size:,} candidates", loc="left")
            ax.set_ylim(0, maxima * 1.17)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel("Median reranking time (ms)")
        fig.suptitle(
            f"MMR and SMMR latency by shortlist size (scale factor {measurements['scale_factor']:g})",
            x=0.075,
            ha="left",
            fontweight="bold",
        )
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
        fig.text(0.075, 0.035, "Speedup below each k = MMR time / SMMR time. Values above 1× favor SMMR.", fontsize=9)
        fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.18, wspace=0.12)
        fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def update_shortlist_timing_table(readme: Path, measurements: dict) -> None:
    """Keep the numeric table below the shortlist plot in sync with its measurements."""
    header = "| Candidates | Items selected | MMR (ms) | SMMR (ms) | MMR / SMMR |"
    lines = [header, "| ---: | ---: | ---: | ---: | ---: |"]
    for row in measurements["rows"]:
        mmr, smmr = row["median_ms"]["MMR"], row["median_ms"]["SMMR"]
        lines.append(f"| {row['candidates']:,} | {row['k']:,} | {mmr:.2f} | {smmr:.2f} | {mmr / smmr:.2f}× |")
    start, end = "<!-- shortlist-timings -->", "<!-- /shortlist-timings -->"
    before, table = readme.read_text().split(start, 1)
    _, after = table.split(end, 1)
    readme.write_text(before + start + "\n" + "\n".join(lines) + "\n" + end + after)


def overlay_published_latency(raw: bytes, measurements: dict, output: Path) -> None:
    """Add the SMMR series to the archived figure, whose underlying timings were never published."""
    import hashlib
    from io import BytesIO

    import matplotlib.pyplot as plt
    from PIL import Image

    if hashlib.sha256(raw).hexdigest() != measurements["reference_png_sha256"]:
        raise ValueError("Expected the original Pyversity latency.png from commit a7013e1")
    original = Image.open(BytesIO(raw)).convert("RGBA")
    width, height = original.size
    points = [p for p in measurements["results"] if p["n_candidates"] <= 5000]
    # The labeled ticks in this specific raster span x=0..5000 and y=0..5 ms.
    xs = [112.5 + (1395.5 - 112.5) * p["n_candidates"] / 5000 for p in points]
    ys = [764.5 - (764.5 - 161.5) * p["latency_ms"] / 5 for p in points]
    if not all(46 < y < 789 for y in ys):
        raise ValueError(
            "SMMR measurements exceed the archived latency axis. Use a fresh --output-dir for a rescaled figure."
        )
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}):
        fig = plt.figure(figsize=(width / 150, height / 150), dpi=150, frameon=False)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()
        (line,) = ax.plot(
            xs, ys, color=COLORS["smmr"], linestyle="--", marker=MARKERS["smmr"], markersize=8, linewidth=2.5, alpha=0.8
        )
        # A separate fifth legend entry leaves all four archived labels intact.
        ax.legend(
            [line],
            ["SMMR (separate run)"],
            loc="upper left",
            bbox_to_anchor=(84 / width, 1 - 192 / height),
            borderaxespad=0,
            fontsize=10,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
        )
        overlay = BytesIO()
        fig.savefig(overlay, format="png", dpi=150, transparent=True)
        plt.close(fig)
    composite = Image.alpha_composite(original, Image.open(overlay).convert("RGBA"))
    composite.save(output)


def _report_points(path: Path) -> tuple[list[dict], list[dict]]:
    """Use paired splits for the tables and retain archived baseline curves on the published plots."""
    if not path.is_file():
        return [], []
    data = _read_result(path)
    if data["config"]["seed"] != CONFIG.seed or data["config"]["k"] != CONFIG.k:
        raise ValueError(f"{path.stem}: expected split seeds 42–51 and k=10")
    points = _dataset_points(data)
    if not any(_key(p) == ("mmr", 0.0, None, None) for p in points):
        return [], []
    if "published_baselines" in data:
        return points, data["published_baselines"] + [p for p in points if p["strategy"] == "smmr"]
    return points, points


def generate_report(results_dir: Path, *, latency_reference: Path | None = None) -> None:
    """Write all three leaderboards and both trade-off plots from split-level measurements."""
    shortlist_path = results_dir / "shortlist-latency.json"
    if shortlist_path.is_file():
        plot_shortlist_latency(json.loads(shortlist_path.read_text()), shortlist_path.with_suffix(".png"))
    datasets = {}
    plot_points: list[dict] = []
    for name in DATASET_REGISTRY:
        points, curves = _report_points(results_dir / f"{name}.json")
        if points:
            datasets[name] = points
            plot_points.extend(dict(row, dataset=name) for row in curves)
    if not datasets:
        logger.warning("No complete benchmark baseline found in %s", results_dir)
        return
    sections = [
        "# Recommendation benchmarks",
        "We used the same 10 splits (seeds 42–51) for tuning and evaluation. "
        "For each dataset we averaged each setting over the 10 splits before picking the best "
        "of 117 settings for SMMR and 11 for each other method. Each dataset counts equally.",
        "Gains are relative to MMR at `diversity=0`. We normalize ILAD and ILMD gains using the best "
        "values from MMR, MSD, DPP and SSD at each relevance floor. "
        "The SMMR defaults are `temperature=0.001`, `scale_factor=4` and `diversity=0.5`.",
    ]
    for name, floor in OBJECTIVES.items():
        winners = {dataset: _select(points, floor, published=True) for dataset, points in datasets.items()}
        sections.extend(
            [f"## {name}", _summary(winners, floor), "### SMMR by dataset", _smmr_details(winners, datasets, floor)]
        )
    sections.append(
        "The plots keep Pyversity's four original curves. "
        "For SMMR, only `diversity` varies (`temperature=0.01`, `scale_factor=1.5`)."
    )
    for metric in ("ilad", "ilmd"):
        file = f"pareto_{metric}.png"
        generate_pareto_plot(plot_points, results_dir / file, metric)
        sections.append(f"![nDCG@10 vs {metric.upper()}]({file})")
    sections.append("## Full configuration grid")
    for dataset, points in datasets.items():
        rows = [
            [
                p["strategy"].upper(),
                f"{p['temperature']:g}" if "temperature" in p else "—",
                f"{p['scale_factor']:g}" if "scale_factor" in p else "—",
                f"{p['diversity']:g}",
                *[f"{p[m]:.5f}" for m in ("mrr", "ndcg@10", "ilad", "ilmd")],
            ]
            for p in points
        ]
        sweep = _table(["Strategy", "T", "Factor", "Diversity", "MRR", "nDCG@10", "ILAD", "ILMD"], rows)
        sections.append(f"<details><summary>{NAMES[dataset]}</summary>\n\n{sweep}\n\n</details>")
    (results_dir / "REPORT.md").write_text("\n\n".join(sections) + "\n")
    if results_dir.resolve() == (Path(__file__).resolve().parents[1] / "results"):
        readme = results_dir.parent / "README.md"
        _update_published_tables(readme, datasets)
    if latency_reference is not None:
        measurements = json.loads((results_dir / "smmr" / "latency.json").read_text())
        overlay_published_latency(latency_reference.read_bytes(), measurements, results_dir / "latency.png")
    logger.info("Wrote %s", results_dir / "REPORT.md")


def _update_published_tables(readme: Path, datasets: dict) -> None:
    """Insert just the SMMR row in each of the three original, ranked Markdown tables."""
    import re

    document = readme.read_text()
    for number, floor in enumerate(OBJECTIVES.values(), 1):
        chosen = []
        for points in datasets.values():
            winners, base, _ = _select(points, floor, published=True)
            if "smmr" in winners:
                chosen.append((winners["smmr"], base))
        pattern = rf"(### Table {number}:.*?\n\n)(\|[^\n]*\n(?:\|[^\n]*\n)+)"

        def add_row(match: re.Match[str]) -> str:
            lines = [line for line in match[2].splitlines() if not line.startswith("| SMMR ")]
            if len(chosen) == len(DATASET_REGISTRY):
                changes = [mean(_gain(row[m], base[m]) for row, base in chosen) for m in ("ndcg@10", "ilad", "ilmd")]
                score = mean(row["score"] for row, _ in chosen)
                diversity = mean(row["diversity"] for row, _ in chosen)
                cells = [
                    "SMMR",
                    *([f"{score:.3f}"] if floor else []),
                    f"{changes[0]:+.1f}%",
                    f"{changes[1]:+.0f}%",
                    f"{changes[2]:+.0f}%",
                    f"{diversity:.1f}",
                ]
                value = score if floor else changes[0]
                pos = next(
                    (i for i in range(2, len(lines)) if float(lines[i].split("|")[2].strip(" *%")) < value), len(lines)
                )
            else:
                cells = ["SMMR", f"— ({len(chosen)}/{len(DATASET_REGISTRY)})", *(["—"] * (4 if floor else 3))]
                pos = len(lines)
            lines.insert(pos, "| " + " | ".join(cells) + " |")
            return match[1] + "\n".join(lines) + "\n"

        document, count = re.subn(pattern, add_row, document, count=1, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Could not locate published table {number} in {readme}")
    readme.write_text(document)


def update_published_latency_row(readme: Path, measurements: dict) -> None:
    """Refresh the SMMR cells in the original latency table."""
    import re

    timings = {r["n_candidates"]: r["latency_ms"] for r in measurements["results"]}
    row = "| SMMR | " + " | ".join(f"~{timings[n]:.2f}ms" for n in (100, 1000, 10000)) + " |"
    document, count = re.subn(r"(?m)^[|] SMMR [|] ~[^\n]*ms [|]$", row, readme.read_text(), count=1)
    if count != 1:
        raise ValueError(f"Missing original latency table SMMR row in {readme}")
    readme.write_text(document)
