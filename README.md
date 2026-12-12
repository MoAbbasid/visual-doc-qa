# Visual Document QA

This tool finds answers in PDF reports. You give it a folder of PDFs and a question.
The tool gives the answer and the page that contains the answer. It also marks the value on that page.

All steps run locally in a free Kaggle notebook (2x T4 GPUs). You do not need an API key.

![demo](assets/demo-v3.gif)

## How it works

1. **Parse.** Docling extracts the text of each page. It keeps tables as Markdown. PyMuPDF renders each page as an image.
2. **Retrieve.** [EVIE-4.5B](https://huggingface.co/tencent/EVIE-4.5B) embeds each page *image* one time. For each question, it finds the 5 most relevant pages.
3. **Read.** [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) reads each page. It writes the answer and cites the pages that it used. If the text does not contain the answer (for example, in charts or figures), it reads the pages again as images.
4. **Show.** A Gradio app shows the answer, its source and the cited page. The app marks the answer value on the page.

## Results

Development did not use the test questions. The scores below come from one run.

| Benchmark | Questions | Result |
|---|---|---|
| [ViDoRe V3](https://huggingface.co/vidore) HR: EU employment reports, human-written reference answers | 223 | **58%** correct, **81%** correct or partly correct |
| [ViDoRe V3](https://huggingface.co/vidore) Finance-EN: bank annual reports, human-written reference answers | 216 | **62.5%** correct, **79%** correct or partly correct |
| WHO Malaysia COVID-19 situation reports (31 reports, 155 pages) | 50 | **76%** exact numeric match |
| Page retrieval, ViDoRe V3 HR / Finance-EN (nDCG@10) | 223 / 216 | **68.0** / **72.1** |

- Qwen3-VL-8B compares each ViDoRe answer with the reference answer and gives the grade.
- For comparison, the [ViDoRe V3 paper](https://arxiv.org/abs/2601.08620) gives these results with retrieval: 61–66% on HR and 59.5–67.3% on Finance-EN. These results are for Qwen3-VL-235B, GPT-5.2 and Gemini 3 Pro.
- The retrieval setup is within 1 point of the published EVIE HR score (66.9 against 67.82 on the full multilingual set).
- Median time: approximately 30 s for each question.

## Run it

1. Open `visual_doc_qa.ipynb` on Kaggle.
2. Set the accelerator to **GPU T4 x2**.
3. Set **Internet** to on.
4. Run all cells.
5. Go to Section 4 to open the demo.

Options:

- **Your own documents:** Set `MY_DOCS` to a folder of PDFs (for example, a Kaggle dataset). Or, put download links in `MY_DOCS_URLS`. At startup, the notebook parses and indexes the documents one time. This takes approximately 1–2 s for each page.
- **Default documents:** If you do not set these values, the notebook loads two example reports (World Bank and DOSM) and the WHO situation reports.
- **Benchmarks:** To score the test sets again, set `RUN_BENCHMARK = True`.

## Stack

Docling 2.150 · PyMuPDF · EVIE-4.5B (multi-vector page retrieval) · Qwen3-VL-8B-Instruct (fp16, split over two T4s) · Gradio

## Data

- WHO Malaysia COVID-19 situation reports, for example [report 98](https://www.who.int/malaysia/internal-publications-detail/covid-19-in-malaysia-situation-report-98).
- [ViDoRe V3](https://huggingface.co/vidore).

Source: World Health Organization, WHO Malaysia, Brunei Darussalam and Singapore, *Coronavirus Disease 2019 (COVID-19) Situation Report* series, [who.int/malaysia](https://www.who.int/malaysia). © World Health Organization.

This repository does not contain the reports. The notebook downloads them from who.int when it runs. The demo shows some report pages as examples.

## License

Copyright (c) 2026 MoAbbasid. All rights reserved.

The WHO reports, the ViDoRe data and the models have their own licenses.
