from hashlib import sha256

from conftest import RecordingProgress

from vdqa.pipeline import qa
from vdqa.pipeline.prompts import COMBINE_PROMPT, READ_PROMPT


def test_prompts_are_the_scored_ones():
    assert sha256(READ_PROMPT.encode()).hexdigest() == "45e3dddeed27a5888be4cbb19bf07b2d97cd4f990ae5727392bb012d3433341e"
    assert sha256(COMBINE_PROMPT.encode()).hexdigest() == "866296e3627b2fd6bcaa7ebebb2f6d5dfb2ad6b621b1c12789f37c5f88f6b9fa"


def test_not_found_starts_the_image_reread(fake_models, sitrep_corpus):
    backend, client = fake_models
    backend.script = lambda prompt, images, n: "NONE" if prompt.startswith("You are reading") else \
        '{"answer": "NOT_FOUND", "short": "NOT_FOUND", "pages": []}'
    progress = RecordingProgress()
    out = qa.answer(client, sitrep_corpus.index, sitrep_corpus.corpus, "q", progress)
    assert out["used"] == "image" and out["found"] is False
    assert backend.image_counts.count(1) == 5
    assert progress.stages == ["retrieving"] + ["reading"] * 5 + ["combining"] + ["rereading_images"] * 5 + ["combining"]


def test_oom_retries_once_with_smaller_input(fake_models, sitrep_corpus):
    backend, client = fake_models
    backend.oom_next = 1
    out = qa.answer(client, sitrep_corpus.index, sitrep_corpus.corpus, "q", RecordingProgress())
    assert len(backend.prompts[1]) < len(backend.prompts[0]) and out["short"] == "37477"
    assert set(out["cited"]) <= set(out["retrieved"]) and len(out["retrieved"]) == 5
