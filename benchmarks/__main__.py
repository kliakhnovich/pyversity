from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from benchmarks.core import (
    DATASET_REGISTRY,
    BenchmarkConfig,
    generate_latency_plot,
    generate_report,
    run_benchmark,
)
from benchmarks.core.latency import measure_long_shortlists, run_latency_benchmark
from benchmarks.core.report import (
    overlay_published_latency,
    plot_shortlist_latency,
    update_published_latency_row,
    update_shortlist_timing_table,
)
from benchmarks.core.runner import has_complete_grid
from pyversity import Strategy

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("benchmarks/results")
DATA_DIR = Path("benchmarks/data")


def cmd_download() -> None:
    """Download datasets from original sources."""
    logger.info("Downloading benchmark datasets...")

    for name, info in DATASET_REGISTRY.items():
        if info.download_url is None:
            continue  # HuggingFace datasets auto-download

        dest_dir = Path(info.path)

        required = "ratings.csv" if name == "ml-32m" else "user_artists.dat"
        if (dest_dir / required).is_file():
            continue

        logger.info("Downloading %s...", name)
        dest_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest_dir) as work:
            folder = Path(work)
            archive = folder / "data.zip"
            with requests.get(info.download_url, stream=True, timeout=30) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                with archive.open("wb") as stream, tqdm(total=total, unit="B", unit_scale=True) as progress:
                    for chunk in response.iter_content(chunk_size=65536):
                        stream.write(chunk)
                        progress.update(len(chunk))
            with zipfile.ZipFile(archive) as dataset_zip:
                dataset_zip.extractall(folder / "extracted")
            matches = list((folder / "extracted").rglob(required))
            if len(matches) != 1:
                raise ValueError(f"{name}: expected one {required} in the download")
            # Move the required file last so a failed extraction is retried.
            for member in sorted(matches[0].parent.iterdir(), key=lambda path: path.name == required):
                shutil.move(str(member), str(dest_dir / member.name))

    logger.info("Download complete")


def cmd_run(
    n_runs: int = 10, overwrite: bool = False, datasets: list[str] | None = None, output_dir: Path = RESULTS_DIR
) -> None:
    """Run the requested datasets and surface failures to the caller."""
    if n_runs < 1:
        raise ValueError("n_runs must be positive")
    for name in datasets or DATASET_REGISTRY:
        info = DATASET_REGISTRY[name]
        config = BenchmarkConfig(
            dataset=name,
            rating_threshold=info.rating_threshold,
            n_runs=n_runs,
            output_dir=output_dir,
            extra_smmr_diversities=(0.95, 0.99),
        )
        if not overwrite and has_complete_grid(config, info):
            logger.info("%s: complete grid", name)
            continue
        run_benchmark(config, overwrite=overwrite)


def cmd_report(output_dir: Path = RESULTS_DIR, *, latency_reference: Path | None = None) -> None:
    """Generate markdown report and plots."""
    generate_report(output_dir, latency_reference=latency_reference)


def _refresh_published_latency(output_dir: Path, reference: Path | None) -> None:
    path = output_dir / "smmr" / "latency.json"
    source = path if path.is_file() else Path(__file__).parent / "results/smmr/latency.json"
    measurements = json.loads(source.read_text())
    if reference is not None:
        raw = reference.read_bytes()
    else:
        try:
            raw = subprocess.check_output(["git", "show", "a7013e1:benchmarks/results/latency.png"], cwd=output_dir)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "Supply the archived PNG with --latency-reference, or use a fresh --output-dir for same-machine timings."
            ) from error
    sizes = [r["n_candidates"] for r in measurements["results"]]
    measurements.update(
        platform=platform.platform(),
        architecture=platform.machine(),
        results=run_latency_benchmark(sizes, strategies=[Strategy.SMMR]),
    )
    overlay_published_latency(raw, measurements, output_dir / "latency.png")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(measurements, indent=2) + "\n")
    if output_dir.resolve() == (Path(__file__).parent / "results").resolve():
        update_published_latency_row(output_dir.parent / "README.md", measurements)


def cmd_latency(output_dir: Path = RESULTS_DIR, *, latency_reference: Path | None = None) -> None:
    """Run latency benchmark and generate plot."""
    # Accelerate reads its thread limit when NumPy first loads in a fresh process.
    if sys.platform == "darwin" and os.environ.get("VECLIB_MAXIMUM_THREADS") != "1":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks",
                "latency",
                "--output-dir",
                str(output_dir),
                *(["--latency-reference", str(latency_reference)] if latency_reference else []),
            ],
            env={**os.environ, "VECLIB_MAXIMUM_THREADS": "1"},
            check=True,
        )
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if latency_reference is not None or output_dir.resolve() == (Path(__file__).parent / "results").resolve():
            _refresh_published_latency(output_dir, latency_reference)
        else:
            generate_latency_plot(output_dir / "latency.png")
        timing = measure_long_shortlists()
        shortlist = measure_long_shortlists(
            shortlist_sizes=(10, 100, 200, 1_000), embedding_dim=256, temperature=0.01, scale_factor=2
        )
    shortlist_path = output_dir / "shortlist-latency.json"
    shortlist_path.write_text(json.dumps(shortlist, indent=2, allow_nan=False) + "\n")
    plot_shortlist_latency(shortlist, shortlist_path.with_suffix(".png"))
    if output_dir.resolve() == (Path(__file__).parent / "results").resolve():
        update_shortlist_timing_table(output_dir.parent / "README.md", shortlist)
    (output_dir / "long-shortlists.json").write_text(json.dumps(timing, indent=2) + "\n")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Pyversity Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["download", "run", "report", "latency"],
        default=None,
        help="Command to run (default: run)",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=10,
        help="Number of runs per dataset for statistical robustness (default: 10)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing results instead of resuming",
    )

    parser.add_argument(
        "--dataset", choices=list(DATASET_REGISTRY), action="append", help="Run only this dataset (repeatable)"
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Benchmark results directory")
    parser.add_argument(
        "--latency-reference",
        type=Path,
        help="Original latency PNG for reproducing the published SMMR overlay with report",
    )
    args = parser.parse_args()
    if args.latency_reference is not None and args.command not in ("report", "latency"):
        parser.error("--latency-reference applies to report or latency")

    if args.command == "download":
        cmd_download()
    elif args.command == "run":
        cmd_run(n_runs=args.n_runs, overwrite=args.overwrite, datasets=args.dataset, output_dir=args.output_dir)
    elif args.command == "report":
        cmd_report(args.output_dir, latency_reference=args.latency_reference)
    elif args.command == "latency":
        cmd_latency(args.output_dir, latency_reference=args.latency_reference)
    else:
        # Default: run
        cmd_run(n_runs=args.n_runs, overwrite=args.overwrite, datasets=args.dataset, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
