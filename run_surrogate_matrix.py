"""Run matched surrogate jobs across layers, labels, seeds, and CUDA devices."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from surrogate_common import LABEL_STAGES, Dataset, discover_datasets, label_path


@dataclass(frozen=True)
class Job:
    dataset: Dataset
    label: str
    seed: int
    device: str
    output: Path


def _short_label(label: str) -> str:
    return label.replace("stage", "s", 1)


def build_jobs(
    datasets: list[Dataset],
    *,
    layers: list[int],
    labels: list[str],
    seeds: list[int],
    devices: list[str],
    output: Path,
) -> list[Job]:
    by_layer = {dataset.layers: dataset for dataset in datasets}
    missing = sorted(set(layers) - set(by_layer))
    if missing:
        raise ValueError(f"datasets not found for layer counts: {missing}")
    jobs: list[Job] = []
    device_index = 0
    for layer in layers:
        dataset = by_layer[layer]
        for label in labels:
            path = label_path(dataset.directory, label)
            if not path.is_file():
                raise FileNotFoundError(
                    f"missing {label} for N={layer}: {path}. Prepare labels first."
                )
            for seed in seeds:
                device = devices[device_index % len(devices)]
                device_index += 1
                destination = output / f"N{layer:02d}_{_short_label(label)}_seed{seed:02d}"
                jobs.append(Job(dataset, label, seed, device, destination))
    return jobs


def _command(job: Job, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("train_surrogate.py")),
        "--dataset",
        str(job.dataset.directory),
        "--label",
        job.label,
        "--output",
        str(job.output),
        "--seed",
        str(job.seed),
        "--subset-seed",
        str(args.subset_seed),
        "--device",
        "cpu" if job.device == "cpu" else "cuda:0",
        "--hidden-layers",
        str(args.hidden_layers),
        "--hidden-width",
        str(args.hidden_width),
        "--batch-size",
        str(args.batch_size),
        "--evaluation-batch-size",
        str(args.evaluation_batch_size),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--permutation-repeats",
        str(args.permutation_repeats),
        "--sensitivity-samples",
        str(args.sensitivity_samples),
        "--max-train-samples",
        str(args.max_train_samples),
        "--max-validation-samples",
        str(args.max_validation_samples),
        "--max-test-samples",
        str(args.max_test_samples),
    ]
    if not args.deterministic:
        command.append("--no-deterministic")
    # Every job has a unique output directory.  A directory without a complete
    # metrics.json is a partial job and must be resumable.  This also repairs
    # v1.2.0 runs whose only file is the prematurely created training.log.
    if job.output.exists() or args.overwrite_jobs:
        command.append("--overwrite")
    return command


def _log_path(matrix_output: Path, job: Job) -> Path:
    """Keep launcher logs outside the training output directory.

    ``train_surrogate.py`` intentionally rejects nonempty output directories.
    Storing the log under the job directory before launch therefore caused all
    v1.2.0 matrix jobs to fail before training began.
    """

    return matrix_output / "_logs" / f"{job.output.name}.log"


def run_matrix(args: argparse.Namespace) -> Path:
    datasets = discover_datasets(args.root, args.datasets, require_random=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(
        datasets,
        layers=list(dict.fromkeys(args.layers)),
        labels=list(dict.fromkeys(args.labels)),
        seeds=list(dict.fromkeys(args.seeds)),
        devices=args.devices,
        output=output,
    )
    job_records: list[dict[str, object]] = []
    runnable: list[Job] = []
    for job in jobs:
        metrics = job.output / "metrics.json"
        if metrics.is_file() and not args.rerun_completed:
            status = "skipped_complete"
        else:
            status = "planned" if args.dry_run else "queued"
            runnable.append(job)
        job_records.append(
            {
                "layers": job.dataset.layers,
                "label": job.label,
                "seed": job.seed,
                "device": job.device,
                "dataset": str(job.dataset.directory),
                "output": str(job.output),
                "log": str(_log_path(output, job)),
                "status": status,
                "command": shlex.join(_command(job, args)),
            }
        )

    if args.dry_run:
        for record in job_records:
            print(f"[{record['status']}] GPU={record['device']} {record['command']}")
    else:
        queue = list(runnable)
        log_directory = output / "_logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        active: dict[str, tuple[subprocess.Popen[bytes], Job, object]] = {}
        failures: list[str] = []
        while queue or active:
            for device in args.devices:
                if device in active or not queue:
                    continue
                next_index = next(
                    (index for index, candidate in enumerate(queue) if candidate.device == device),
                    None,
                )
                if next_index is None:
                    continue
                job = queue.pop(next_index)
                log_path = _log_path(output, job)
                log_stream = log_path.open("wb")
                environment = os.environ.copy()
                if device != "cpu":
                    environment["CUDA_VISIBLE_DEVICES"] = device
                process = subprocess.Popen(
                    _command(job, args),
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
                active[device] = (process, job, log_stream)
                print(
                    f"started N={job.dataset.layers} label={job.label} seed={job.seed} "
                    f"device={device} pid={process.pid}",
                    flush=True,
                )
            time.sleep(1.0)
            for device, (process, job, log_stream) in list(active.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                log_stream.close()
                del active[device]
                status = "complete" if return_code == 0 else f"failed_exit_{return_code}"
                for record in job_records:
                    if record["output"] == str(job.output):
                        record["status"] = status
                        break
                print(
                    f"{status}: N={job.dataset.layers} label={job.label} seed={job.seed} "
                    f"log={_log_path(output, job)}",
                    flush=True,
                )
                if return_code != 0:
                    failures.append(str(job.output))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "root": str(args.root.resolve()),
        "output": str(output),
        "layers": args.layers,
        "labels": args.labels,
        "seeds": args.seeds,
        "devices": args.devices,
        "fixed_split_caps": {
            "train": args.max_train_samples,
            "validation": args.max_validation_samples,
            "test": args.max_test_samples,
            "subset_seed_independent_of_training_seed": args.subset_seed,
        },
        "job_count": len(jobs),
        "jobs": job_records,
    }
    path = output / ("matrix_dry_run_manifest.json" if args.dry_run else "matrix_manifest.json")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not args.dry_run and failures:
        failure_text = "\n".join(failures)
        raise RuntimeError(
            f"{len(failures)} surrogate jobs failed; status was saved to {path}:\n"
            f"{failure_text}"
        )
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        type=Path,
        nargs="+",
        help="explicit dataset directories when --root contains duplicate or unrelated runs",
    )
    parser.add_argument("--output", type=Path, default=Path("surrogate_results"))
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument(
        "--labels",
        choices=LABEL_STAGES,
        nargs="+",
        default=["stage0_legacy_amplitude", "stage5_corrected_dispersive_power"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--subset-seed", type=int, default=20260822)
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["0"],
        help="CUDA device identifiers, for example 0 1 2 3; use cpu for CPU training",
    )
    parser.add_argument("--hidden-layers", type=int, default=5)
    parser.add_argument("--hidden-width", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--evaluation-batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--sensitivity-samples", type=int, default=2000)
    parser.add_argument("--max-train-samples", type=int, default=40000)
    parser.add_argument("--max-validation-samples", type=int, default=5000)
    parser.add_argument("--max-test-samples", type=int, default=5000)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    parser.add_argument("--overwrite-jobs", action="store_true")
    args = parser.parse_args(argv)
    integer_lists = args.layers + args.seeds
    positive_settings = (
        args.hidden_layers,
        args.hidden_width,
        args.batch_size,
        args.evaluation_batch_size,
        args.epochs,
        args.patience,
        args.permutation_repeats,
        args.sensitivity_samples,
    )
    if any(value < 1 for value in integer_lists) or any(value < 1 for value in positive_settings):
        parser.error("layers, seeds, and training-count settings must be positive")
    if min(args.max_train_samples, args.max_validation_samples, args.max_test_samples) < 0:
        parser.error("split caps must be non-negative; use 0 for no cap")
    if "cpu" in args.devices and len(args.devices) != 1:
        parser.error("cpu cannot be combined with CUDA device identifiers")
    return args


def main() -> None:
    print(run_matrix(parse_args()))


if __name__ == "__main__":
    main()
