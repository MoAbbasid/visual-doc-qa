# Visual Document QA

This service finds answers in PDF reports. You ask a question in plain words.
The service gives a short answer and the page that contains it. It also marks the value on that page.

The service runs on one GPU on [Modal](https://modal.com). It stops when nobody uses it, so it costs nothing at rest.

![demo: ask a question, get the answer, open the cited page with the value marked](assets/demo-v5.gif)

Full demo video (1:37): [moabbasid.github.io/projects](https://moabbasid.github.io/projects/#visual-document-qa)

## What you can do

- **Ask in the web UI** at `/ui`. A password protects the UI.
- **Upload your own PDF** (at most 30 MB and 50 pages). You can ask about it when it is ready.
- **Use the REST API** at `/v1`. An API key protects the API. The API docs are at `/docs`.
- **Use the built-in documents:** 31 WHO Malaysia COVID-19 situation reports, and two example reports (World Bank and DOSM).

## How it works

```mermaid
flowchart LR
    U[Browser or API client] -->|HTTPS| A
    subgraph M[One Modal L40S container]
        A[API service<br>FastAPI + Gradio UI<br>job queue, answer cache] --> B[Model service]
        B --> R[EVIE-4.5B<br>page retrieval]
        B --> Q[Qwen3-VL-8B<br>page reader]
        B --> D[Docling<br>PDF parser]
    end
    A -.->|traces| W[W&B Weave]
```

1. **Parse.** Docling extracts the text of each page. It keeps tables as Markdown. PyMuPDF renders each page as an image.
2. **Retrieve.** [EVIE-4.5B](https://huggingface.co/tencent/EVIE-4.5B) embeds each page *image* one time. For each question, it finds the 5 most relevant pages.
3. **Read.** [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) reads each page. It writes the answer and cites the pages that it used. If the text does not contain the answer (for example, in charts or figures), it reads the pages again as images.
4. **Show.** The UI shows the answer, its source and the cited page, with the value marked on the page.

The API service queues each question as a job. The UI and the API clients poll the job until it is done. The API service keeps the answers in a cache, so the same question on the same documents returns at once.

## Use the API

Ask a question:

```bash
curl -s -X POST "$URL/v1/questions" -H "x-api-key: $KEY" -H "content-type: application/json" \
  -d '{"collection_id": "who-sitreps", "question": "What was the positivity rate in Johor in the week ending 17 April 2022?"}'
# {"job_id": "...", "cached": false}

curl -s "$URL/v1/jobs/<job_id>" -H "x-api-key: $KEY"
# {"status": "done", "result": {"answer": "...", "short": "4.1", "cited": ["sit:076:4"], ...}, ...}
```

Upload a PDF, then ask about it with the `collection_id` that the answer gives:

```bash
curl -s -X POST "$URL/v1/collections" -H "x-api-key: $KEY" -F file=@report.pdf -F name="My report"
# {"collection_id": "c_...", "job_id": "..."}
```

Other routes: `GET /v1/collections`, `GET /v1/collections/{id}`, `DELETE /v1/collections/{id}`, `GET /v1/pages/{page_id}/image?highlight=...`, `GET /healthz`, `GET /readyz`.

## Release: CI/CD with an eval gate

![release gate](assets/release-gate-v1.png)

GitHub Actions ([ci.yml](.github/workflows/ci.yml)) runs these jobs:

- **On each push and pull request:** unit tests with fake models, a UI test in a real browser (Playwright), and an API image build. These jobs use no GPU.
- **On a `v*` tag or the Run workflow button:** the `deploy` job starts a temporary copy of the app on Modal. It runs the gate set: 30 questions with known answers ([gate_set.json](eval/gate_set.json)). Then it stops the copy.
  - The gate blocks the release if the new version gets 2 or more fewer correct answers, or 2 or more fewer correct pages, than the accepted run ([accepted.json](eval/accepted.json)).
  - On a pass, `modal deploy` replaces the live app. On a block, the live app stays as it is.
  - The GitHub run page shows the gate table (this run against the accepted run) to signed-in users. The W&B project below is public.

The accepted gate run:

| Correct answers | Correct page found | Median time | p95 time | GPU cost of the 30 questions |
|---|---|---|---|---|
| 23 / 30 | 29 / 29 | 4.2 s | 8.4 s | about $0.11 |

Each gate run goes to the public W&B project `visual-doc-qa-evals` ([accepted run](https://forge.coreweave.com/wandb/abbas11/visual-doc-qa-evals/runs/3nt7hjuk)), with one table row for each question.

### Traces

Each question and each upload is a trace in W&B Weave: the retrieval, each page read and the final answer, with their times and inputs.

![trace](assets/trace-v1.jpg)

## Results

The v1 notebook scored these test sets on 2x T4 GPUs. The service uses the same models. Development did not use the test questions. The scores come from one run.

| Benchmark | Questions | Result |
|---|---|---|
| [ViDoRe V3](https://huggingface.co/vidore) HR: EU employment reports, human-written reference answers | 223 | **58%** correct, **81%** correct or partly correct |
| [ViDoRe V3](https://huggingface.co/vidore) Finance-EN: bank annual reports, human-written reference answers | 216 | **62.5%** correct, **79%** correct or partly correct |
| WHO Malaysia COVID-19 situation reports (31 reports, 155 pages) | 50 | **76%** exact numeric match |
| Page retrieval, ViDoRe V3 HR / Finance-EN (nDCG@10) | 223 / 216 | **68.0** / **72.1** |

- Qwen3-VL-8B compares each ViDoRe answer with the reference answer and gives the grade.
- For comparison, the [ViDoRe V3 paper](https://arxiv.org/abs/2601.08620) gives these results with retrieval: 61–66% on HR and 59.5–67.3% on Finance-EN. These results are for Qwen3-VL-235B, GPT-5.2 and Gemini 3 Pro.
- The retrieval setup is within 1 point of the published EVIE HR score (66.9 against 67.82 on the full multilingual set).
- Median time for each question: approximately 30 s on 2x T4 (notebook), and 4.2 s on one L40S (service).

## Run it yourself

### On Modal

1. Install the tools: `pip install -e ".[api,ui]" modal`, then `modal setup`.
2. Make the secret: `modal secret create vdqa VDQA_API_KEY=<key> VDQA_UI_PASSWORD=<password>`. To send traces, add `WANDB_API_KEY`, `WANDB_ENTITY` and `VDQA_TRACE_PROJECT`.
3. Start a test copy: `modal serve deploy/modal_app.py`. It prints a URL. Press Ctrl-C to stop it.
4. Deploy: `modal deploy deploy/modal_app.py`. This gives a fixed URL.

The first start downloads the model weights to a Modal volume and builds the built-in collections. Later starts copy the saved collections back, so the app is ready approximately 25 s after the container starts.

For CD, add `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` as GitHub Actions secrets. Then push a `v*` tag, or click Run workflow.

### On your own GPU machine

Copy `.env.example` to `.env` and set the values. Then run `docker compose up -d`. You need one NVIDIA GPU. The tested GPU is the L40S on Modal (48 GB). CI builds the API image, but it does not run this path on a GPU.

### Without a GPU

Set `VDQA_FAKE_MODELS=1` in `.env`, then run `scripts/start.sh`. Fake models give fixed answers. Use this to work on the API and the UI.

### Kaggle notebook (v1)

1. Open `visual_doc_qa.ipynb` on Kaggle.
2. Set the accelerator to **GPU T4 x2** and set **Internet** to on.
3. Run all cells. Go to Section 4 to open the demo.

## Costs

- The app uses one L40S GPU on Modal (approximately $1.99 for each hour that it runs).
- The app stops 10 min after the last request. When it stops, it costs nothing.
- The 30 gate questions use approximately $0.11 of GPU time. The start of the temporary app adds more.

## Stack

FastAPI · Gradio · Modal · Docling 2.150 · PyMuPDF · EVIE-4.5B (multi-vector page retrieval) · Qwen3-VL-8B-Instruct · W&B Weave · GitHub Actions · Playwright

## Data

- WHO Malaysia COVID-19 situation reports, for example [report 98](https://www.who.int/malaysia/internal-publications-detail/covid-19-in-malaysia-situation-report-98).
- [ViDoRe V3](https://huggingface.co/vidore).
- Example reports: World Bank *Malaysia Economic Monitor* (October 2025) and DOSM *Malaysia Economic Statistics Review* (October 2025). The service downloads them when it builds the built-in collections.
- The demo video uploads the World Bank *Global Economic Prospects, June 2026: East Asia and Pacific* regional highlights.

Source: World Health Organization, WHO Malaysia, Brunei Darussalam and Singapore, *Coronavirus Disease 2019 (COVID-19) Situation Report* series, [who.int/malaysia](https://www.who.int/malaysia). © World Health Organization.

This repository does not contain the reports. The service downloads them from who.int when it builds the built-in collections. The demo shows some report pages as examples.

## License

Copyright (c) 2026 MoAbbasid. All rights reserved.

The WHO reports, the ViDoRe data and the models have their own licenses.
