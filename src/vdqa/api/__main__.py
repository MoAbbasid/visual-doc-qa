"""Start the API service: `vdqa-api`. One worker process, because the job worker lives in the process."""
import logging

import uvicorn

from vdqa.config import Settings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per model call is too much
    s = Settings.from_env()
    uvicorn.run("vdqa.api.app:create_app", factory=True, host=s.api_host, port=s.api_port, workers=1,
                log_level="info")


if __name__ == "__main__":
    main()
