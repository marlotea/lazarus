"""What a Slurm job runs on Sockeye: train one model bundle or run one analysis bundle, with no
database or network.

    python -m app.arc.job /scratch/<alloc>/lazarus/models/<model_id>
    python -m app.arc.job /scratch/<alloc>/lazarus/analyses/<analysis_id>

Reads `job.json` and `inputs/`, runs the shared DB-free computation (`app.pipeline.fit.fit` or
`app.analysis.run.run_analysis`), and writes `out/` (`result.json`, log, and outputs) which the
dispatcher copies back and records.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger("app.arc.job")

JOB = "job.json"
RESULT = "result.json"

# Leave 15% of the Slurm memory allocation for Python, distance profiles, and allocator overhead
# so cgroups do not OOM-kill the job when several OT transports peak at once.
MEMORY_HEADROOM = 0.85
DEFAULT_MEMORY_BYTES = 8 * 2**30


def write_job(bundle: Path, model: Mapping[str, Any], inputs: list[str]) -> None:
    (bundle / JOB).write_text(
        json.dumps(
            {
                "kind": "model",
                "model_id": str(model["id"]),
                "mode": model["mode"],
                "params": model["params"],
                "dataset": model["dataset_snapshot"],
                "inputs": inputs,
            },
            indent=2,
        )
    )


def write_analysis_job(
    bundle: Path,
    analysis: Mapping[str, Any],
    sides: Mapping[str, Sequence[Mapping[str, Any] | tuple[int, str]]],
) -> None:
    def _entry(item: Mapping[str, Any] | tuple[int, str]) -> dict[str, Any]:
        if isinstance(item, Mapping):
            return dict(item)
        seed, name = item
        return {"seed": seed, "file": name}

    (bundle / JOB).write_text(
        json.dumps(
            {
                "kind": "analysis",
                "analysis_id": str(analysis["id"]),
                "label_a": analysis["label_a"],
                "label_b": analysis["label_b"],
                "metric": analysis["metric"],
                "params": analysis["params"],
                "sides": {
                    side: [_entry(item) for item in entries] for side, entries in sides.items()
                },
            },
            indent=2,
        )
    )


def _positive_int(env_var: str) -> int | None:
    raw = os.environ.get(env_var, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return None


def slurm_resources(default_memory_bytes: int = DEFAULT_MEMORY_BYTES) -> tuple[int, int]:
    """`(memory_bytes, max_workers)` from Slurm's environment variables. Falls back to
    `default_memory_bytes` and `os.cpu_count()` outside Slurm (e.g. local tests)."""
    threads = _positive_int("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1
    mem_node = _positive_int("SLURM_MEM_PER_NODE")
    mem_cpu = _positive_int("SLURM_MEM_PER_CPU")
    if mem_node is not None:
        memory_bytes = int(mem_node * 2**20 * MEMORY_HEADROOM)
    elif mem_cpu is not None:
        memory_bytes = int(mem_cpu * threads * 2**20 * MEMORY_HEADROOM)
    else:
        memory_bytes = default_memory_bytes
    return memory_bytes, threads


@contextmanager
def _log_to(path: Path) -> Iterator[None]:
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


def _run_model(bundle: Path, spec: Mapping[str, Any], out: Path) -> dict[str, Any]:
    from app.data.spec import ResolvedDataset
    from app.pipeline.fit import fit
    from app.schemas.cebra import PARAMS_BY_MODE

    with _log_to(out / "train.log"):
        dataset = ResolvedDataset.model_validate(spec["dataset"])
        params = PARAMS_BY_MODE[spec["mode"]].model_validate(spec["params"])
        paths = [bundle / "inputs" / name for name in spec["inputs"]]
        outputs, final_loss, model_path = fit(
            dataset, spec["mode"], params, paths, out, data_dir=bundle / "cache"
        )
    result = {
        "final_loss": final_loss,
        "model_path": str(model_path.relative_to(out)),
        "outputs": [
            {
                "eid": str(o.eid),
                "region": o.region,
                "n_units": o.n_units,
                "n_samples": o.n_samples,
                "embedding_path": str(o.embedding_path.relative_to(out)),
            }
            for o in outputs
        ],
    }
    (out / RESULT).write_text(json.dumps(result, indent=2))
    return result


def _run_analysis(bundle: Path, spec: Mapping[str, Any], out: Path) -> dict[str, Any]:
    from app.analysis.run import CloudInput, PhaseCut, run_analysis
    from app.schemas.analyses import AnalysisParams

    def _build_input(entry: Mapping[str, Any]) -> CloudInput:
        inputs_dir = bundle / "inputs"
        pc_spec = entry.get("phase_cut")
        phase_cut = (
            PhaseCut(
                phase=pc_spec["phase"],
                labels_path=inputs_dir / pc_spec["labels_file"],
                events_path=inputs_dir / pc_spec["events_file"],
                pre_s=pc_spec["pre_s"],
                post_s=pc_spec["post_s"],
                bin_size_s=pc_spec["bin_size_s"],
            )
            if pc_spec is not None
            else None
        )
        return CloudInput(
            seed=entry["seed"],
            path=inputs_dir / entry["file"],
            model_id=entry.get("model_id"),
            phase_cut=phase_cut,
        )

    with _log_to(out / "analysis.log"):
        params = AnalysisParams.model_validate(spec["params"])
        metric = spec["metric"]
        sides = {
            side: [_build_input(entry) for entry in entries]
            for side, entries in spec["sides"].items()
        }
        memory_bytes, max_workers = slurm_resources()
        log.info(
            "analysis %s: %s (%d models) vs %s (%d models), %s metric "
            "(%.1f GiB budget, %d threads)",
            spec["analysis_id"],
            spec["label_a"],
            len(sides["A"]),
            spec["label_b"],
            len(sides["B"]),
            metric,
            memory_bytes / 2**30,
            max_workers,
        )
        result = run_analysis(
            sides,
            params,
            metric,
            out,
            memory_bytes=memory_bytes,
            max_workers=max_workers,
        )
        log.info("analysis %s succeeded", spec["analysis_id"])
    (out / RESULT).write_text(json.dumps(result, indent=2))
    return result


def run(bundle: Path) -> dict[str, Any]:
    spec = json.loads((bundle / JOB).read_text())
    out = bundle / "out"
    out.mkdir(parents=True, exist_ok=True)
    kind = spec.get("kind", "model")
    if kind == "model":
        return _run_model(bundle, spec, out)
    if kind == "analysis":
        return _run_analysis(bundle, spec, out)
    raise ValueError(f"Unknown ARC job kind: {kind!r}")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
