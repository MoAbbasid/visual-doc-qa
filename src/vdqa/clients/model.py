"""HTTP client for the model service."""
from dataclasses import dataclass

import httpx
import numpy as np

from vdqa.modelserver.app import MAX_IMAGES_PER_CALL
from vdqa.wire import b64e, decode_array


class ModelUnavailable(Exception):
    """The model service does not answer, or it is still loading."""


class ModelOOM(Exception):
    """The model service ran out of GPU memory for this call."""


@dataclass
class Generation:
    text: str
    input_tokens: int
    seconds: float
    output_tokens: int = 0


class HttpModelClient:
    def __init__(self, base_url: str = "", timeout_s: float = 300, http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=base_url, timeout=timeout_s)

    def _post(self, path: str, **kw) -> dict:
        try:
            r = self.http.post(path, **kw)
        except httpx.TransportError as e:
            raise ModelUnavailable(f"{path}: {type(e).__name__}") from e
        if r.status_code == 503:
            raise ModelUnavailable(f"{path}: {r.text[:200]}")
        if r.status_code == 507:
            raise ModelOOM(path)
        r.raise_for_status()
        return r.json()

    def health(self) -> dict:
        try:
            r = self.http.get("/health", timeout=10)
            return r.json()
        except (httpx.TransportError, ValueError) as e:
            return {"status": "unreachable", "error": type(e).__name__}

    def is_ready(self) -> bool:
        return self.health().get("status") == "ready"

    def parse(self, pdf: bytes, n_pages: int) -> list[str]:
        return self._post("/parse", files={"file": ("doc.pdf", pdf, "application/pdf")},
                          data={"n_pages": str(n_pages)})["pages"]

    def embed_pages(self, pngs: list[bytes]) -> list[np.ndarray]:
        out = []
        for i in range(0, len(pngs), MAX_IMAGES_PER_CALL):
            batch = [b64e(p) for p in pngs[i:i + MAX_IMAGES_PER_CALL]]
            out += [decode_array(d) for d in self._post("/embed/pages", json={"images": batch})["embeddings"]]
        return out

    def embed_question(self, text: str) -> np.ndarray:
        return decode_array(self._post("/embed/question", json={"text": text})["embedding"])

    def generate(self, prompt: str, images: list[bytes], max_new_tokens: int) -> Generation:
        j = self._post("/generate", json={"prompt": prompt, "images": [b64e(i) for i in images],
                                          "max_new_tokens": max_new_tokens})
        return Generation(j["text"], j["input_tokens"], j["seconds"], j.get("output_tokens", 0))
