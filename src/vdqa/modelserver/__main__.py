"""Start the model service: `vdqa-model`."""
import logging

import uvicorn

from vdqa.config import Settings
from vdqa.modelserver.app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = Settings.from_env()
    if s.fake_models:
        from vdqa.modelserver.fake import FakeBackend
        backend = FakeBackend(delay_s=s.fake_delay_s)
    else:
        from vdqa.modelserver.real import RealBackend
        backend = RealBackend()
    uvicorn.run(create_app(backend), host=s.model_host, port=s.model_port, log_level="info")


if __name__ == "__main__":
    main()
