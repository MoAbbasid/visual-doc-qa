# Visual Document QA

Point it at a folder of PDFs, ask a question, and get the answer with the page it came from, the value marked on the page.
Everything runs locally in a free Kaggle notebook (2x T4 GPUs). No API key.

![demo](assets/demo-v3.gif)

## How it works

1. **Parse.** Docling extracts each page's text (tables kept as Markdown), and PyMuPDF renders each page as an image.
2. **Retrieve.** [EVIE-4.5B](https://huggingface.co/tencent/EVIE-4.5B) embeds every page *image* once. A question is matched to its 5 most relevant pages.
3. **Read.** [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) reads each page, writes the answer, and cites the pages it used. If the text alone is not enough (charts, figures), it reads the pages again as images.
4. **Show.** A Gradio app with the answer, its source and the cited page, with the answer value highlighted on the page.

## Results

Test questions were held out during development and scored once.

| Benchmark | Questions | Result |
|---|---|---|
| [ViDoRe V3](https://huggingface.co/vidore) HR: EU employment reports, human-written reference answers | 223 | **58%** correct, **81%** correct or partly correct |
| [ViDoRe V3](https://huggingface.co/vidore) Finance-EN: bank annual reports, human-written reference answers | 216 | **62.5%** correct, **79%** correct or partly correct |
| WHO Malaysia COVID-19 situation reports (31 reports, 155 pages) | 50 | **76%** exact numeric match |
| Page retrieval, ViDoRe V3 HR / Finance-EN (nDCG@10) | 223 / 216 | **68.0** / **72.1** |

- ViDoRe answers are graded against the reference answer by Qwen3-VL-8B. For context, the [ViDoRe V3 paper](https://arxiv.org/abs/2601.08620) reports, with retrieval, 61–66% on HR and 59.5–67.3% on Finance-EN for Qwen3-VL-235B, GPT-5.2 and Gemini 3 Pro.
- The retrieval setup reproduces EVIE's published HR score within a point (66.9 vs 67.82 on the full multilingual set).
- Median time: about 30 s per question.

## Run it

Open `visual_doc_qa.ipynb` on Kaggle (**GPU T4 x2**, **Internet on**) and run all cells. Section 4 opens the demo.

- **Your own documents:** set `MY_DOCS` to a folder of PDFs (e.g. a Kaggle dataset) or list download links in `MY_DOCS_URLS`. They are parsed and indexed once at startup (about 1-2 s per page). By default it loads two example reports (World Bank, DOSM) next to the WHO situation reports.
- **Benchmarks:** set `RUN_BENCHMARK = True` to re-score the test sets.

## Stack

Docling 2.150 · PyMuPDF · EVIE-4.5B (multi-vector page retrieval) · Qwen3-VL-8B-Instruct (fp16, split over two T4s) · Gradio

Data: WHO Malaysia COVID-19 situation reports, e.g. [report 98](https://www.who.int/malaysia/internal-publications-detail/covid-19-in-malaysia-situation-report-98) · [ViDoRe V3](https://huggingface.co/vidore)
