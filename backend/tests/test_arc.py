"""ARC dispatcher on fake data, with a fake Sockeye: `FakeRemote` keeps "remote" paths in a
temp dir and runs a submitted job in-process, so nothing uses ssh or Slurm."""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from app import worker
from app.arc import job, slurm
from app.arc.dispatcher import Dispatcher, fail_unsubmitted
from app.arc.slurm import JobPaths, SshRemote
from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import Model, ModelOutput
from app.settings import Settings
from tests.helpers import add_dataset, put_pool

pytestmark = [pytest.mark.usefixtures("fake_catalog")]

S = fake_sessions()[2]  # FAKE02
FAST = {"model_architecture": "offset5-model", "batch_size": 64, "max_iterations": 100}


class FakeRemote:
    def __init__(self, root: Path, state: str = "COMPLETED") -> None:
        self.root, self.state, self.commands = root, state, []

    def _at(self, remote: str) -> Path:
        return self.root / remote.lstrip("/")

    def push(self, local: Path, remote: str) -> None:
        shutil.copytree(local, self._at(remote), dirs_exist_ok=True)

    def pull(self, remote: str, local: Path) -> None:
        shutil.copytree(self._at(remote), local, dirs_exist_ok=True)

    def run(self, command: str) -> str:
        self.commands.append(command)
        if "sbatch" in command:
            script = self._at(command.split()[1].strip("'")) / "submit.sh"
            if self.state == "COMPLETED":
                job.run(script.parent)
            return "4242;sockeye\n"
        if command.startswith("sacct"):
            return f"{self.state}\n"
        return "Traceback: out of memory\n"


def settings(tmp_path: Path, dry_run: bool) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        arc_dry_run=dry_run,
        arc_account="st-test-1",
        arc_remote_dir="/scratch/st-test-1/lazarus",
        arc_gpus=0,
    )


@pytest.fixture
def arc_model(client, new_experiment):
    exp = new_experiment()
    put_pool(client, exp, [(S, "CA1")], bin_size_ms=50)
    [stim] = add_dataset(client, exp, "stim", {"kind": "phase", "phase": "stim"})
    res = client.post(
        f"/api/experiments/{exp}/runs",
        json={
            "name": "arc-01",
            "mode": "time",
            "dataset_ids": [stim["id"]],
            "params": FAST,
            "target": "arc",
        },
    )
    assert res.status_code == 201, res.text
    [m] = client.get(f"/api/experiments/{exp}/runs/{res.json()['id']}").json()["models"]
    assert m["target"] == "arc" and m["slurm_job_id"] is None
    return uuid.UUID(m["id"])


def model(model_id) -> Model:
    with SessionLocal() as db:
        return db.get(Model, model_id)


def test_local_worker_leaves_arc_models_alone(arc_model, tmp_path):
    assert worker.process_next_model(tmp_path) is None
    assert model(arc_model).status == "queued"


def test_dispatcher_submits_polls_and_records(arc_model, tmp_path):
    remote = FakeRemote(tmp_path / "sockeye")
    d = Dispatcher(settings(tmp_path, dry_run=False), remote)
    d.tick()  # submit; the fake job trains right away, then the same tick polls it
    m = model(arc_model)
    assert m.status == "succeeded", m.error
    assert m.slurm_job_id == "4242"
    bundle = f"/scratch/st-test-1/lazarus/models/{m.id}"
    assert remote.commands[0] == f"cd {bundle} && sbatch --parsable submit.sh"
    out = tmp_path / "data" / "models" / str(m.id)
    assert Path(m.model_path).is_relative_to(out) and Path(m.model_path).is_file()
    with SessionLocal() as db:
        [o] = db.query(ModelOutput).filter_by(model_id=m.id).all()
    assert Path(o.embedding_path).is_file() and o.region == "CA1"
    script = (tmp_path / "data" / "arc" / str(m.id) / "submit.sh").read_text()
    assert "#SBATCH --account=st-test-1" in script and "-m app.arc.job" in script


def test_a_failed_job_fails_the_model_with_the_log(arc_model, tmp_path):
    remote = FakeRemote(tmp_path / "sockeye", state="OUT_OF_MEMORY")
    Dispatcher(settings(tmp_path, dry_run=False), remote).tick()
    m = model(arc_model)
    assert m.status == "failed"
    assert m.error.startswith("Slurm job 4242 OUT_OF_MEMORY") and "out of memory" in m.error


def test_dry_run_writes_the_job_and_submits_nothing(arc_model, tmp_path):
    remote = FakeRemote(tmp_path / "sockeye")
    Dispatcher(settings(tmp_path, dry_run=True), remote).tick()
    m = model(arc_model)
    assert m.status == "failed" and m.error.startswith("ARC dry run")
    assert remote.commands == [] and not (tmp_path / "sockeye").exists()
    bundle = tmp_path / "data" / "arc" / str(m.id)
    assert {p.name for p in bundle.iterdir()} == {"job.json", "inputs", "submit.sh", "commands.sh"}
    assert "sbatch --parsable" in (bundle / "commands.sh").read_text()


def test_a_claimed_but_unsubmitted_model_fails_on_restart(arc_model, tmp_path):
    d = Dispatcher(settings(tmp_path, dry_run=False), FakeRemote(tmp_path / "sockeye"))
    assert d.claim()["id"] == arc_model
    assert fail_unsubmitted() == [arc_model]
    assert worker.fail_interrupted_models() == []  # the local worker never touches arc models


def test_batch_script_and_sacct_parsing():
    paths = JobPaths("/scratch/st-x-1/lazarus", "0123456789abcdef")
    script = slurm.batch_script(
        paths, "st-x-1", "--time=01:00:00 --gpus=1", "module load python", "/p/venv/bin/python"
    )
    assert script.splitlines()[:6] == [
        "#!/bin/bash -l",
        "#SBATCH --account=st-x-1",
        "#SBATCH --job-name=lazarus-01234567",
        "#SBATCH --output=/scratch/st-x-1/lazarus/models/0123456789abcdef/slurm.log",
        "#SBATCH --time=01:00:00",
        "#SBATCH --gpus=1",
    ]
    assert "module load python" in script
    assert "export XDG_CACHE_HOME=/scratch/st-x-1/lazarus/cache" in script
    assert script.rstrip().endswith(
        "/p/venv/bin/python -m app.arc.job /scratch/st-x-1/lazarus/models/0123456789abcdef"
    )
    assert slurm.job_state("CANCELLED by 1234\n") == "CANCELLED"
    assert slurm.job_state("") == "PENDING"
    assert slurm.job_id("98765;sockeye\n") == "98765"
    with pytest.raises(RuntimeError):
        slurm.job_id("sbatch: error: invalid account")


def test_gpu_jobs_use_the_gpu_account():
    s = Settings(arc_account="st-x-1")
    assert (s.arc_job_account, s.arc_job_args.split()[-1]) == ("st-x-1-gpu", "--gpus-per-node=1")
    cpu = Settings(arc_account="st-x-1", arc_gpus=0)
    assert cpu.arc_job_account == "st-x-1" and "gpus" not in cpu.arc_job_args


def test_ssh_never_prompts(monkeypatch):
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert SshRemote("sockeye").run("hostname") == "ok"
    assert seen == [["ssh", "-o", "BatchMode=yes", "sockeye", "hostname"]]
