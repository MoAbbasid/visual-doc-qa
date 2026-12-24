import numpy as np
import pytest

from vdqa.clients.model import ModelOOM


def test_wire_round_trip_batches_and_oom(fake_models):
    backend, client = fake_models
    embs = client.embed_pages([b"png-1", b"png-2"] * 5)
    assert len(embs) == 10 and embs[0].shape == (16, 128) and embs[0].dtype == np.float16
    assert np.array_equal(embs[0], embs[2]) and not np.array_equal(embs[0], embs[1])
    assert backend.calls.count("generate") == 0
    assert client.generate("x", [], 10).output_tokens > 0
    backend.oom_next = 1
    with pytest.raises(ModelOOM):
        client.generate("x", [], 10)
    assert client.generate("x", [], 10).text == "fake"
