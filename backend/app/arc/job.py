"""What a Slurm job runs on Sockeye: train one bundle, with no database or network.

    python -m app.arc.job /scratch/<alloc>/lazarus/models/<model_id>

Reads `job.json` and `inputs/`, trains with `app.pipeline.fit.fit`, and writes `out/`: the
embeddings and model, `train.log`, and `result.json` with paths relative to `out/`, which the
dispatcher records once it has copied `out/` back.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from app.data.spec import ResolvedDataset
from app.pipeline.fit import fit
from app.schemas.cebra import PARAMS_BY_MODE

JOB = "job.json"
RESULT = "result.json"


def write_job(bundle: Path, model: dict[str, Any], inputs: list[str]) -> None:
    (bundle / JOB).write_text(
        json.dumps(
            {
                "model_id": str(model["id"]),
                "mode": model["mode"],
                "params": model["params"],
                "dataset": model["dataset_snapshot"],
                "inputs": inputs,
            },
            indent=2,
        )
    )


def run(bundle: Path) -> dict[str, Any]:
    job = json.loads((bundle / JOB).read_text())
    out = bundle / "out"
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "train.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    try:
        dataset = ResolvedDataset.model_validate(job["dataset"])
        params = PARAMS_BY_MODE[job["mode"]].model_validate(job["params"])
        paths = [bundle / "inputs" / name for name in job["inputs"]]
        outputs, final_loss, model_path = fit(
            dataset, job["mode"], params, paths, out, data_dir=bundle / "cache"
        )
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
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


if __name__ == "__main__":
    run(Path(sys.argv[1]))
