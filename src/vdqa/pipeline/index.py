"""The page index of one collection: multi-vector page embeddings and MaxSim search on the CPU."""
import os
from pathlib import Path

import numpy as np

from vdqa.pipeline.prompts import TOP_K


def save_index(path: Path, page_ids: list[str], embs: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0] + [len(e) for e in embs])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, page_ids=np.array(page_ids), offsets=offsets,
             emb=np.concatenate(embs).astype(np.float16))
    os.replace(tmp, path)


class PageIndex:
    def __init__(self, page_ids: list[str], offsets: np.ndarray, emb: np.ndarray):
        self.page_ids = page_ids
        self.offsets = offsets
        self.emb = emb.astype(np.float32)

    @classmethod
    def load(cls, path: Path) -> "PageIndex":
        d = np.load(path)
        return cls([str(p) for p in d["page_ids"]], d["offsets"], d["emb"])

    def search(self, q: np.ndarray, k: int = TOP_K) -> list[str]:
        """MaxSim: for each question token, the best page token; the sum over question tokens is the score."""
        sim = q.astype(np.float32) @ self.emb.T
        scores = np.maximum.reduceat(sim, self.offsets[:-1], axis=1).sum(axis=0)
        return [self.page_ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


def collection_dir(data_dir: Path, collection_id: str) -> Path:
    return Path(data_dir) / "collections" / collection_id


def index_path(data_dir: Path, collection_id: str) -> Path:
    return collection_dir(data_dir, collection_id) / "index.npz"
