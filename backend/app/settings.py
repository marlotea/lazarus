"""App settings, read from environment variables and `backend/.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = "postgresql+psycopg://postgres:postgres@127.0.0.1:54322/postgres"
    data_dir: Path = Path("~/448-data")
    one_base_url: str = "https://openalyx.internationalbrainlab.org"
    one_cache_dir: Path = Path("~/448-data/ONE")
    ibl_fake: bool = False
    # Analyses: memory the worker may use for transports at once, and threads (0: every core).
    analysis_memory_gb: float = 8.0
    analysis_threads: int = 0
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]
    # UBC ARC Sockeye (app.arc). Nothing is submitted while arc_dry_run is true.
    arc_dry_run: bool = True
    arc_host: str = "sockeye"  # an ssh alias from ~/.ssh/config (user, key, ControlMaster)
    arc_account: str = ""  # Slurm allocation, e.g. st-<pi>-1
    arc_remote_dir: str = ""  # default: /scratch/<arc_account>/lazarus
    # Run before the job's Python, e.g. "module load gcc python/3.11"
    arc_setup: str = ""
    arc_python: str = ""  # default: /arc/project/<arc_account>/lazarus/venv/bin/python
    arc_sbatch_args: str = "--nodes=1 --ntasks=1 --time=02:00:00 --cpus-per-task=4 --mem=16G"
    # Analyses run on CPU under arc_account (never the GPU account or --gpus).
    arc_analysis_sbatch_args: str = (
        "--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G --time=04:00:00"
    )
    # GPUs per job; with any, jobs charge the allocation's GPU account (<arc_account>-gpu).
    arc_gpus: int = 1
    arc_gpu_account: str = ""
    arc_poll_s: float = 30.0

    @field_validator("data_dir", "one_cache_dir", mode="after")
    @classmethod
    def _expand_home(cls, v: Path) -> Path:
        return v.expanduser()

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @property
    def arc_dir(self) -> str:
        return self.arc_remote_dir or f"/scratch/{self.arc_account}/lazarus"

    @property
    def arc_job_account(self) -> str:
        if self.arc_gpus > 0:
            return self.arc_gpu_account or f"{self.arc_account}-gpu"
        return self.arc_account

    @property
    def arc_job_args(self) -> str:
        gpus = f" --gpus-per-node={self.arc_gpus}" if self.arc_gpus > 0 else ""
        return self.arc_sbatch_args + gpus

    @property
    def arc_python_cmd(self) -> str:
        # The venv lives in project storage: scratch is purged.
        return self.arc_python or f"/arc/project/{self.arc_account}/lazarus/venv/bin/python"


@lru_cache
def get_settings() -> Settings:
    return Settings()
