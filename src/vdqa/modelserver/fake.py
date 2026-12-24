"""A fake model backend for tests, CI and local runs with no GPU."""
import hashlib
import time

import numpy as np

from vdqa.modelserver.app import OutOfMemory


def _rng(data: bytes) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(data).digest()[:8], "big"))


def default_script(prompt: str, images: list[bytes], max_new_tokens: int) -> str:
    if prompt.startswith("You are reading ONE page"):
        return "Value 37,477 (fake note)"
    if prompt.startswith("Answer the question using only the notes"):
        return '{"answer": "37,477 new cases.", "short": "37477", "pages": ["A"]}'
    return "fake"


class FakeBackend:
    def __init__(self, script=None, tokens: int = 16, delay_s: float = 0.0):
        self._loaded = False
        self.delay_s = delay_s  # seconds per generate call, so a test can see the stages change
        self.script = script or default_script
        self.tokens = tokens
        self.oom_next = 0
        self.unavailable_next = 0
        self.calls: list[str] = []
        self.prompts: list[str] = []
        self.image_counts: list[int] = []

    @property
    def ready(self) -> bool:
        if self.unavailable_next > 0:  # act like a model service that is starting
            self.unavailable_next -= 1
            return False
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def info(self) -> dict:
        return {"backend": "fake", "gpu": "none"}

    def parse(self, pdf: bytes, n_pages: int) -> list[str]:
        self.calls.append("parse")
        return [f"Fake text of page {i}" for i in range(1, n_pages + 1)]

    def embed_page(self, png: bytes) -> np.ndarray:
        return _rng(png).standard_normal((self.tokens, 128)).astype(np.float16)

    def embed_question(self, text: str) -> np.ndarray:
        self.calls.append("embed_question")
        return _rng(text.encode()).standard_normal((8, 128)).astype(np.float16)

    def generate(self, prompt: str, images: list[bytes], max_new_tokens: int) -> tuple[str, int, float, int]:
        self.calls.append("generate")
        self.prompts.append(prompt)
        self.image_counts.append(len(images))
        if self.oom_next > 0:
            self.oom_next -= 1
            raise OutOfMemory()
        t0 = time.perf_counter()
        time.sleep(self.delay_s)
        text = self.script(prompt, images, max_new_tokens)
        return text, len(prompt) // 4 + 1, time.perf_counter() - t0, len(text) // 4 + 1
