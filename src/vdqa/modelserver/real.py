"""The real model backend: EVIE-4.5B (retrieval), Qwen3-VL-8B (reader) and Docling (parser), on one GPU.
The model calls are the same as in the notebook file qa.py. torch is imported only inside the methods,
so that the API service and CI can import this package without torch."""
import io
import logging
import os
import sys
import tempfile
import time

import numpy as np

from vdqa.modelserver.app import OutOfMemory
from vdqa.pins import EMBED_DIM, EVIE_ID, EVIE_REVISION, QWEN_ID, QWEN_REVISION

log = logging.getLogger("vdqa.model")


def _image(png: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(png)).convert("RGB")


class RealBackend:
    def __init__(self):
        self.ready = False

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        evie_dir = os.environ.get("EVIE_DIR", os.path.expanduser("~/EVIE"))
        sys.path.insert(0, os.path.join(evie_dir, "colpali"))
        from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor  # Tencent's fork
        from colpali_engine.models.qwen3_5.colqwen3_5.modeling_colqwen3_5 import set_active_head

        t0 = time.perf_counter()
        self.evie = ColQwen3_5.from_pretrained(EVIE_ID, revision=EVIE_REVISION, torch_dtype=torch.float16,
                                               device_map="cuda:0", attn_implementation="sdpa").eval()
        self.evie.enable_bidirectional_attention()
        set_active_head(self.evie, None)
        self.evie_proc = ColQwen3_5Processor.from_pretrained(EVIE_ID, revision=EVIE_REVISION)
        log.info("EVIE loaded in %.0f s", time.perf_counter() - t0)

        t0 = time.perf_counter()
        self.qwen_proc = AutoProcessor.from_pretrained(QWEN_ID, revision=QWEN_REVISION)
        self.qwen = AutoModelForImageTextToText.from_pretrained(
            QWEN_ID, revision=QWEN_REVISION, dtype=torch.float16, attn_implementation="sdpa",
            device_map="cuda:0").eval()
        log.info("Qwen loaded in %.0f s", time.perf_counter() - t0)

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True, do_chart_extraction=False,
                                  do_picture_description=False, do_picture_classification=False)
        opts.table_structure_options.mode = TableFormerMode.ACCURATE
        self.docling = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        self.torch = torch
        self.ready = True

    def info(self) -> dict:
        import transformers
        return {"backend": "real", "evie_revision": EVIE_REVISION, "qwen_revision": QWEN_REVISION,
                "gpu": self.torch.cuda.get_device_name(0), "torch": self.torch.__version__,
                "transformers": transformers.__version__,
                "gpu_memory_gb": round(self.torch.cuda.max_memory_allocated(0) / 2**30, 1)}

    def parse(self, pdf: bytes, n_pages: int) -> list[str]:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
            f.write(pdf)
            f.flush()
            doc = self.docling.convert(f.name).document
        return [doc.export_to_markdown(page_no=p) for p in range(1, n_pages + 1)]

    def _embed(self, batch) -> np.ndarray:
        with self.torch.inference_mode():
            batch = batch.to(self.evie.device)
            self.evie.rope_deltas = None
            return self.evie(**batch)[EMBED_DIM][0].to("cpu", self.torch.float16).numpy()

    def embed_page(self, png: bytes) -> np.ndarray:
        return self._oom_guard(lambda: self._embed(self.evie_proc.process_images([_image(png)])))

    def embed_question(self, text: str) -> np.ndarray:
        return self._oom_guard(lambda: self._embed(self.evie_proc.process_queries([text])))

    def generate(self, prompt: str, images: list[bytes], max_new_tokens: int) -> tuple[str, int, float, int]:
        ims = [_image(p) for p in images]
        content = [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": prompt}]

        def run():
            with self.torch.inference_mode():
                text = self.qwen_proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                          add_generation_prompt=True)
                kw = {"images": ims} if ims else {}
                inputs = self.qwen_proc(text=[text], return_tensors="pt", **kw).to(self.qwen.device)
                t0 = time.perf_counter()
                out = self.qwen.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                         pad_token_id=self.qwen_proc.tokenizer.eos_token_id)
                n_in = int(inputs["input_ids"].shape[1])
                seconds = time.perf_counter() - t0
                text = self.qwen_proc.decode(out[0][n_in:], skip_special_tokens=True)
                return text, n_in, seconds, int(out.shape[1]) - n_in

        return self._oom_guard(run)

    def _oom_guard(self, fn):
        try:
            return fn()
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            raise OutOfMemory() from None
