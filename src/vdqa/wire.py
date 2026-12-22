"""Encoding of arrays and images in JSON between the API service and the model service."""
import base64

import numpy as np


def b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def b64d(text: str) -> bytes:
    return base64.b64decode(text)


def encode_array(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "b64": b64e(a.tobytes())}


def decode_array(d: dict) -> np.ndarray:
    return np.frombuffer(b64d(d["b64"]), dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()
