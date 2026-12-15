"""ARC dispatcher on fake data, with a fake Sockeye: `FakeRemote` keeps "remote" paths in a
temp dir and runs a submitted job in-process, so nothing uses ssh or Slurm."""

import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest

from app import worker
from app.arc import job, slurm
from app.arc.dispatcher import Dispatcher, fail_unsubmitted, fail_unsubmitted_analyses
from app.arc.slurm import JobPaths, SshRemote
from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import Analysis, Model, ModelOutput
from app.settings import Settings
from tests.helpers import add_dataset, items, put_pool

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


@pytest.fixture
def arc_analysis(client, new_experiment, tmp_path):
    """Four trained models (two seeds per side) and one queued analysis targeting ARC."""
    exp = new_experiment()
    put_pool(client, exp, [(S, "PO")], bin_size_ms=200)
    [po] = add_dataset(client, exp, "PO", {"kind": "subset", "items": items((S, "PO"))})
    a, b = add_dataset(
        client, exp, "PO halves", {"kind": "split", "by": "trials", "seed": 3}, parent=po["id"]
    )
    res = client.post(
        f"/api/experiments/{exp}/runs",
        json={
            "name": "time-01",
            "mode": "time",
            "dataset_ids": [a["id"], b["id"]],
            "params": FAST | {"output_dimension": 3},
            "n_seeds": 2,
        },
    )
    assert res.status_code == 201, res.text
    while worker.process_next_model(tmp_path / "data") is not None:
        pass
    by_name = {}
    for m in client.get(f"/api/experiments/{exp}/models").json():
        by_name.setdefault(m["uses"][0]["dataset_name"], []).append(m["id"])
    created = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "arc-sgw-01",
            "model_ids_a": by_name["PO halves · A"],
            "model_ids_b": by_name["PO halves · B"],
            "analysis": {"n_quantile": 20},
            "target": "arc",
        },
    )
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["target"] == "arc" and row["slurm_job_id"] is None
    return exp, uuid.UUID(row["id"])


def analysis(analysis_id) -> Analysis:
    with SessionLocal() as db:
        return db.get(Analysis, analysis_id)


def test_local_worker_leaves_arc_analyses_alone(arc_analysis, tmp_path):
    _, analysis_id = arc_analysis
    assert worker.process_next_analysis(tmp_path / "data") is None
    assert analysis(analysis_id).status == "queued"


def test_dispatcher_submits_polls_and_records_analysis(client, arc_analysis, tmp_path):
    exp, analysis_id = arc_analysis
    remote = FakeRemote(tmp_path / "sockeye")
    s = Settings(
        data_dir=tmp_path / "data",
        arc_dry_run=False,
        arc_account="st-test-1",
        arc_remote_dir="/scratch/st-test-1/lazarus",
        arc_gpus=1,  # GPU enabled for models; analyses must still submit as CPU jobs
    )
    Dispatcher(s, remote).tick()

    row = analysis(analysis_id)
    assert row.status == "succeeded", row.error
    assert row.slurm_job_id == "4242"
    bundle = f"/scratch/st-test-1/lazarus/analyses/{analysis_id}"
    assert remote.commands[0] == f"cd {bundle} && sbatch --parsable submit.sh"

    out = tmp_path / "data" / "analyses" / str(analysis_id)
    assert row.output_dir == str(out)
    assert (out / "result.npz").is_file()
    assert (out / "result.json").is_file()
    assert "succeeded" in (out / "analysis.log").read_text()

    detail = client.get(f"/api/experiments/{exp}/analyses/{analysis_id}").json()
    assert detail["status"] == "succeeded"
    assert detail["target"] == "arc" and detail["slurm_job_id"] == "4242"
    r = detail["result"]
    assert r["metric"] == "Geodesic"
    assert (r["sides"], r["seeds"]) == (["A", "A", "B", "B"], [0, 1, 0, 1])
    assert r["ratio"] is not None and r["p_value"] is not None
    with np.load(out / "result.npz") as saved:
        assert np.allclose(saved["distances"], r["distances"])
        assert list(saved["seeds"]) == [0, 1, 0, 1]

    script = (tmp_path / "data" / "arc" / "analyses" / str(analysis_id) / "submit.sh").read_text()
    assert "#SBATCH --account=st-test-1\n" in script
    assert "st-test-1-gpu" not in script and "--gpus" not in script
    assert "#SBATCH --cpus-per-task=16" in script and "#SBATCH --mem=64G" in script
    assert "export OMP_NUM_THREADS=1" in script
    assert f"-m app.arc.job {bundle}" in script


def test_a_failed_analysis_job_fails_with_the_log(arc_analysis, tmp_path):
    _, analysis_id = arc_analysis
    remote = FakeRemote(tmp_path / "sockeye", state="OUT_OF_MEMORY")
    Dispatcher(settings(tmp_path, dry_run=False), remote).tick()
    row = analysis(analysis_id)
    assert row.status == "failed"
    assert row.error.startswith("Slurm job 4242 OUT_OF_MEMORY") and "out of memory" in row.error


def test_analysis_dry_run_writes_the_job_and_submits_nothing(arc_analysis, tmp_path):
    _, analysis_id = arc_analysis
    remote = FakeRemote(tmp_path / "sockeye")
    Dispatcher(settings(tmp_path, dry_run=True), remote).tick()
    row = analysis(analysis_id)
    assert row.status == "failed" and row.error.startswith("ARC dry run")
    assert remote.commands == [] and not (tmp_path / "sockeye").exists()
    bundle = tmp_path / "data" / "arc" / "analyses" / str(analysis_id)
    assert {p.name for p in bundle.iterdir()} == {"job.json", "inputs", "submit.sh", "commands.sh"}
    assert len(list((bundle / "inputs").iterdir())) == 4
    cmds = (bundle / "commands.sh").read_text()
    assert "sbatch --parsable" in cmds
    assert f"/analyses/{analysis_id}" in cmds


def test_a_claimed_but_unsubmitted_analysis_fails_on_restart(arc_analysis, tmp_path):
    _, analysis_id = arc_analysis
    d = Dispatcher(settings(tmp_path, dry_run=False), FakeRemote(tmp_path / "sockeye"))
    assert d.claim_analysis()["id"] == analysis_id
    # Local worker leaves running ARC analyses alone; dispatcher fails unsubmitted ones.
    assert worker.fail_interrupted_analyses() == []
    assert fail_unsubmitted_analyses() == [analysis_id]


def test_slurm_resources_reads_slurm_env(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "65536")
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    mem, threads = job.slurm_resources()
    assert threads == 16
    assert mem == int(65536 * 2**20 * job.MEMORY_HEADROOM)

    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "4096")
    mem_cpu, threads_cpu = job.slurm_resources()
    assert threads_cpu == 16
    assert mem_cpu == int(4096 * 16 * 2**20 * job.MEMORY_HEADROOM)

    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    mem_default, _ = job.slurm_resources(default_memory_bytes=12345)
    assert mem_default == 12345

