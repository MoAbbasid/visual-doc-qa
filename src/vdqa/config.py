"""Settings from environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


@dataclass
class Settings:
    api_key: str | None = None
    ui_password: str | None = None
    model_url: str = "http://127.0.0.1:8001"
    data_dir: Path = Path("./vdqa-data")
    builtin_dir: Path | None = None
    snapshot_dir: Path | None = None
    rebuild_builtins: bool = False
    queue_limit: int = 10
    model_timeout_s: float = 300
    model_wait_s: float = 900
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    model_host: str = "127.0.0.1"
    model_port: int = 8001
    fake_models: bool = False
    fake_delay_s: float = 0.0

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        builtin = e.get("VDQA_BUILTIN_DIR")
        snapshot = e.get("VDQA_SNAPSHOT_DIR")
        return cls(
            api_key=e.get("VDQA_API_KEY") or None,
            ui_password=e.get("VDQA_UI_PASSWORD") or None,
            model_url=e.get("VDQA_MODEL_URL", cls.model_url),
            data_dir=Path(e.get("VDQA_DATA_DIR", str(cls.data_dir))),
            builtin_dir=Path(builtin) if builtin else None,
            snapshot_dir=Path(snapshot) if snapshot else None,
            rebuild_builtins=_flag("VDQA_REBUILD_BUILTINS"),
            queue_limit=int(e.get("VDQA_QUEUE_LIMIT", cls.queue_limit)),
            model_timeout_s=float(e.get("VDQA_MODEL_TIMEOUT_S", cls.model_timeout_s)),
            model_wait_s=float(e.get("VDQA_MODEL_WAIT_S", cls.model_wait_s)),
            api_host=e.get("VDQA_API_HOST", cls.api_host),
            api_port=int(e.get("VDQA_API_PORT", cls.api_port)),
            model_host=e.get("VDQA_MODEL_HOST", cls.model_host),
            model_port=int(e.get("VDQA_MODEL_PORT", cls.model_port)),
            fake_models=_flag("VDQA_FAKE_MODELS"),
            fake_delay_s=float(e.get("VDQA_FAKE_DELAY_S", cls.fake_delay_s)),
        )
