# FinInvestigator — Intelligent Multi-Document Investigation System (Financial Intelligence)

NLP examination project (WS 2026). The system analyses heterogeneous SEC filings (10-K/10-Q HTML, earnings
press releases, XBRL JSON, plus PDF/DOCX/CSV/TXT uploads), connects information across documents,
detects and *types* contradictions, extracts entities and relations, and gives traceable answers in which
**supported facts, inferences, conflicting evidence, missing information and uncertainty are shown separately**,
each fact with source references. It runs on a CPU-only laptop.

## 1. Installation (Windows, CPU only)

Requirements: Python 3.11 or 3.12 (tested with 3.12.10), ~3 GB disk, internet for the first run (packages, SEC data, models).

**VS Code (recommended):** double-click `nlp-examination.code-workspace`, then use **Terminal → Run Task…**

| Task | What it does | Time (laptop CPU) |
|---|---|---|
| 1. Setup environment | creates `.venv`, installs CPU PyTorch + `requirements.txt` | 5–10 min |
| 2. Download SEC dataset | `scripts/fetch_data.py` → `data/raw/` (+ provenance manifest) | 1–2 min |
| 3. Build index | `scripts/build_index.py` → ingestion, classifier, all indexes, incremental test | 3–6 min |
| 3b. Create evaluation set | `scripts/make_eval_set.py` → `eval/queries.jsonl` with verified ground truth | <1 min |
| 4. Fine-tune query classifier | `scripts/train_query_classifier.py` (BERT-tiny/mini/small + baselines) | 3–8 min |
| 5. Run evaluation | `scripts/run_eval.py` → `reports/results/eval_*` | 5–15 min |
| 6. Run resource experiments | `scripts/run_experiments.py` → `reports/results/experiments*` | 15–30 min |
| 7. Start web application | `app.py` → http://127.0.0.1:5000 | ~20 s start |
| 9. Check LangGraph orchestration | `scripts/check_langgraph.py` → identical answers vs plain loop | ~3 min |
| 10. Final re-run | setup → evaluation → LangGraph check → report | ~20 min |
| 0. Run full pipeline | tasks 2 → 6 in order | |

Every task writes its console output to `logs/<task>.log`.

**Command line equivalent:**
```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\fetch_data.py
.venv\Scripts\python scripts\build_index.py
.venv\Scripts\python scripts\make_eval_set.py
.venv\Scripts\python scripts\train_query_classifier.py
.venv\Scripts\python scripts\run_eval.py
.venv\Scripts\python scripts\run_experiments.py
.venv\Scripts\python app.py
```
(Linux/macOS: `python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -r requirements.txt`, then the same scripts.)

**Starting from a fresh clone of this repository:** the SEC source files (`data/raw/`), the evaluation queries
(`eval/queries.jsonl`), the demo upload files and all results are included. Generated artefacts are *not*
committed (see `.gitignore`): the search indexes (`data/index/`) and the fine-tuned query classifier
(`data/models/`, ~115 MB, above GitHub's file-size limit). Re-create them with task 1 → task 3 → task 4
(about 15 min on a laptop CPU), then start the app with task 7. Without task 4 the app still runs and falls back
to the TF-IDF query classifier.

## 2. Configuration
`config.yaml` holds every tunable setting (chunk size, retrieval depth, BM25 k1/b, LSA dimensions, IVF
nlist/nprobe, model names, verification thresholds, SEC User-Agent). The values shipped are the final
configuration selected in the resource experiments (see the technical report). Pretrained models are
downloaded from Hugging Face on first use and cached in `%USERPROFILE%\.cache\huggingface`.

| Component | Model | Params |
|---|---|---|
| Dense retrieval / semantic similarity | `sentence-transformers/all-MiniLM-L6-v2` | 22.7M |
| NLI / contradiction / claim verification | `cross-encoder/nli-deberta-v3-small` (chosen in E7 over xsmall) | 44M backbone |
| Query-type classifier (fine-tuned here) | `google/bert_uncased_L-4_H-256_A-4` (BERT-mini) | 11M |
| Optional summary LLM (experiments / app toggle) | `Qwen/Qwen2.5-0.5B-Instruct` | 494M |

**Orchestration:** the investigation runs as a **LangGraph** `StateGraph` (analyze → plan → retrieve → verify →
retry/advance → finalize) whose retrieval goes through **LangChain** `BaseRetriever` wrappers (`fininvest/agent_graph.py`,
`fininvest/lc_components.py`). Set `orchestration: python` in `config.yaml` to use the equivalent plain loop.
The app's **Graph** page shows the state graph; each answer shows the node trace.

## 3. Using the application
* **Ask** — type a question, choose a retrieval strategy (`adaptive` = automatic selection), and toggle
  decomposition / verification / contradiction analysis (useful for showing ablations live). The answer page
  shows: answer + decision (answer / partial / abstain) + uncertainty level, supported facts with citations
  (document, chunk, filing date, quote), inferences with their computation, conflicting evidence typed as
  *genuine contradiction / restatement / different period / entity / scope / terminology*, missing
  information, claims rejected by the verifier, and the full plan with per-sub-question retrieval traces.
* **Compare all retrieval strategies** — side-by-side top-k of BM25, TF-IDF, LSA, dense, dense-IVF, graph,
  fixed hybrid and adaptive for the same question, with latencies and the router weights.
* **Upload** — add a PDF/DOCX/HTML/TXT/JSON/CSV file; it is classified, de-duplicated (exact + MinHash
  near-duplicate), chunked, NER/relation/fact-extracted and appended to every index without a rebuild.
  Demo files are created in `data/demo_uploads/` (a near-duplicate press release, PDF and DOCX versions of
  press releases, and a CSV with one deliberately altered value to demonstrate a genuine contradiction).
* **Documents** — metadata, predicted vs. true document type, duplicate status; click through to the
  extracted relations, numeric facts and entities of each document.
* **Results** — evaluation and experiment summaries.

Example questions: *"Which company had higher revenue in fiscal 2024: Apple or Microsoft?"*, *"Who is the CEO of
the company that acquired VMware?"*, *"Do Apple's filings report the same revenue figure for fiscal 2023, or was
it revised?"*, *"What does NVIDIA say about the impact of U.S. export controls?"*, *"What was Tesla's revenue in
2023?"* (→ abstains: not in the corpus).

## 4. Project structure
```
app.py                       Flask web application
config.yaml                  configuration (final, experiment-selected values)
fininvest/
  textutil.py                tokenisation, company gazetteer, money / fiscal-period / metric normalisation
  store.py                   SQLite metadata store (documents, chunks, facts, relations, entities)
  system.py                  wires all components together
  generation.py              optional LLM summary + sentence-level verification
  agent_graph.py             LangGraph StateGraph orchestration of the investigation
  lc_components.py           LangChain retrievers (BaseRetriever) and ChatPromptTemplate
  ingest/loaders.py          HTML (SEC iXBRL), TXT, JSON (XBRL API), CSV, PDF, DOCX loaders
  ingest/dedup.py            SHA-256 exact + MinHash/LSH near-duplicate detection (from scratch)
  ingest/extract.py          NER, relation extraction, numeric fact extraction
  ingest/pipeline.py         chunking, document-type classifier, incremental ingestion
  retrieval/lexical.py       BM25 + TF-IDF on an incremental inverted index (from scratch)
  retrieval/semantic.py      dense bi-encoder (exact + IVF from scratch) and LSA
  retrieval/engine.py        graph retriever, adaptive router, weighted RRF fusion, metadata filters
  nlu/query.py               query parsing + rule / TF-IDF / fine-tuned transformer query classifiers
  nlu/models.py              bi-encoder and NLI cross-encoder loaders (CPU)
  nlu/train_data.py          template generator for query-classifier training data
  reasoning/investigator.py  decomposition, multi-step retrieval, inference, answer composition
  reasoning/conflicts.py     contradiction typing (genuine vs period/entity/scope/terminology/restatement)
  reasoning/verify.py        claim verifier (numeric/entity/period grounding + NLI), abstention logic
scripts/                     data download, index build, eval-set creation, training, evaluation, experiments
eval/queries.jsonl           evaluation queries with verified ground truth (dev/test split)
reports/                     technical report, AI-usage declaration, results (JSON/CSV/Markdown)
data/raw/                    SEC source files + .meta.json provenance + manifest.csv (created by task 2)
```

## 5. Dataset
Public-domain U.S. government data from SEC EDGAR for Microsoft, Activision Blizzard, Broadcom, VMware,
NVIDIA and Apple (chosen because they are linked by two large acquisitions and supplier/competitor
relations): latest 10-K and 10-Q (HTML), two most recent earnings press releases (8-K exhibit 99.1, stored as
text), and the XBRL company-facts JSON. Provenance (URL, accession number, dates, SHA-256, retrieval time) is in
`data/raw/manifest.csv` and per-file `.meta.json`. The data contain no personal data beyond names of executive
officers published in mandatory public filings. Re-create with task 2; SEC asks for a declared User-Agent
(`config.yaml → sec.user_agent`) and ≤10 requests/s.

## 6. Reproducibility
Fixed seeds (training, k-means, MinHash), pinned model identifiers, configuration in one file, and every result
regenerated by the scripts above. Hardware used: Windows 11 laptop, CPU only.
