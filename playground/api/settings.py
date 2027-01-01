from pathlib import Path

import torch

from pydantic_settings import BaseSettings, SettingsConfigDict

from .. import ROOT


class Settings(BaseSettings):
    """Read from the environment, for example RLP_DATABASE_URL."""
    model_config = SettingsConfigDict(env_prefix="RLP_")

    data: Path = ROOT / "runs"
    database_url: str | None = None       # default: SQLite in the data folder
    device: str = "cuda" if torch.cuda.is_available() else "cpu"   # for planning
    training_device: str | None = None    # default: the GPU if there is one
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]
    poll_seconds: float = 0.5             # how often live pages look for new progress

    @property
    def database(self):
        return self.database_url or f"sqlite:///{self.data / 'playground.db'}"
