"""Slurm on Sockeye: the batch script, job states, and the ssh/rsync remote. Holds no state;
`app.arc.dispatcher` decides what to run."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

BACKEND_DIR = Path(__file__).resolve().parents[2]

# sacct states after which a job never runs again. Anything else (PENDING, RUNNING,
# REQUEUED, SUSPENDED, ...) is still in progress.
SUCCEEDED = {"COMPLETED"}
FAILED = {
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}


@dataclass(frozen=True)
class JobPaths:
    """Where one model or analysis job lives on Sockeye."""

    root: str  # ARC_REMOTE_DIR
    item_id: str
    kind: str = "models"  # "models" | "analyses"

    @property
    def code(self) -> str:
        return f"{self.root}/code"

    @property
    def bundle(self) -> str:
        return f"{self.root}/{self.kind}/{self.item_id}"

    @property
    def script(self) -> str:
        return f"{self.bundle}/submit.sh"

    @property
    def out(self) -> str:
        return f"{self.bundle}/out"

    @property
    def log(self) -> str:
        return f"{self.bundle}/slurm.log"

    @property
    def job_name(self) -> str:
        prefix = "lazarus-gw" if self.kind == "analyses" else "lazarus"
        return f"{prefix}-{self.item_id[:8]}"


def batch_script(
    paths: JobPaths,
    account: str,
    sbatch_args: str,
    setup: str,
    python: str,
    *,
    single_threaded_blas: bool = False,
) -> str:
    """The `submit.sh` for one bundle: run it with `app.arc.job`."""
    blas = (
        [
            # Avoid nested BLAS/OpenMP threads when compare.py runs transports in a thread pool.
            "export OMP_NUM_THREADS=1",
            "export OPENBLAS_NUM_THREADS=1",
            "export MKL_NUM_THREADS=1",
            "export NUMEXPR_NUM_THREADS=1",
        ]
        if single_threaded_blas
        else []
    )
    lines = [
        "#!/bin/bash -l",  # login shell: defines `module` for ARC_SETUP
        f"#SBATCH --account={account}",
        f"#SBATCH --job-name={paths.job_name}",
        f"#SBATCH --output={paths.log}",
        *(f"#SBATCH {arg}" for arg in shlex.split(sbatch_args)),
        "set -eo pipefail",  # not -u: Lmod reads unset variables
        *([setup] if setup.strip() else []),
        # /arc/home is read-only on compute nodes: keep every cache on scratch.
        f"export XDG_CACHE_HOME={shlex.quote(paths.root)}/cache",
        'export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"',
        'export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"',
        'export TORCH_HOME="$XDG_CACHE_HOME/torch"',
        *blas,
        f"cd {shlex.quote(paths.code)}",
        f"{python} -m app.arc.job {shlex.quote(paths.bundle)}",
        "",
    ]
    return "\n".join(lines)


def submit_command(paths: JobPaths) -> str:
    """sbatch from the bundle: Sockeye refuses jobs submitted from /arc/home."""
    return f"cd {shlex.quote(paths.bundle)} && sbatch --parsable submit.sh"


def job_state(sacct_output: str) -> str:
    """The job's state from `sacct -n -X -P -o State`, e.g. `CANCELLED by 123` -> CANCELLED.
    Empty output (sacct has not seen the job yet) reads as PENDING."""
    line = next((ln.strip() for ln in sacct_output.splitlines() if ln.strip()), "")
    return line.split()[0].rstrip("+") if line else "PENDING"


def job_id(sbatch_output: str) -> str:
    """The job id from `sbatch --parsable` (`12345` or `12345;cluster`)."""
    jid = sbatch_output.strip().split(";")[0]
    if not jid.isdigit():
        raise RuntimeError(f"sbatch did not return a job id: {sbatch_output!r}")
    return jid


class Remote(Protocol):
    """What the dispatcher needs from Sockeye."""

    def push(self, local: Path, remote: str) -> None:
        """Copy the contents of the local directory `local` into `remote`."""

    def pull(self, remote: str, local: Path) -> None:
        """Copy the contents of the remote directory `remote` into `local`."""

    def run(self, command: str) -> str:
        """Run a shell command on the login node and return its stdout."""


class SshRemote:
    """Sockeye over the system ssh and rsync. `host` is an alias from ~/.ssh/config, so the
    user, key and a ControlMaster (one Duo/MFA login shared by every call) live there."""

    def __init__(self, host: str) -> None:
        self.host = host

    def commands_push(self, local: Path, remote: str) -> list[list[str]]:
        return [
            ["ssh", self.host, f"mkdir -p {shlex.quote(remote)}"],
            [
                "rsync",
                "-az",
                "--exclude",
                "__pycache__",
                f"{local}/",
                f"{self.host}:{remote}/",
            ],
        ]

    def commands_pull(self, remote: str, local: Path) -> list[list[str]]:
        return [["rsync", "-az", f"{self.host}:{remote}/", f"{local}/"]]

    def command_run(self, command: str) -> list[str]:
        return ["ssh", self.host, command]

    def push(self, local: Path, remote: str) -> None:
        for cmd in self.commands_push(local, remote):
            _check(cmd)

    def pull(self, remote: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        for cmd in self.commands_pull(remote, local):
            _check(cmd)

    def run(self, command: str) -> str:
        return _check(self.command_run(command))


def _check(cmd: list[str]) -> str:
    # BatchMode: never hang on a password or Duo prompt; open the ControlMaster first.
    if cmd[0] == "ssh":
        cmd = [cmd[0], "-o", "BatchMode=yes", *cmd[1:]]
    if cmd[0] == "rsync":
        cmd = [cmd[0], "-e", "ssh -o BatchMode=yes", *cmd[1:]]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"{shlex.join(cmd)} exited {res.returncode}: {res.stderr.strip()}")
    return res.stdout
