# Defense notes: what to say in the individual examination

## 0. Demo script (5 minutes)
1. Start **Task 7** (web app) and open http://127.0.0.1:5000.
2. **Ask:** *"Which company had higher revenue in fiscal 2026: Apple or Microsoft?"*
   → show the 2 sub-questions in the plan, the verified facts with XBRL citations, the comparison *inference*, and the
   uncertainty note ("fiscal years end in different months").
3. **Ask:** *"Who is the CEO of the company that acquired VMware?"*
   → bridge decomposition: S1 → Broadcom, then S2 → Hock Tan. Open the cited sentences.
4. **Ask:** *"Who is the CEO of Apple?"* → John Ternus. The conflict panel shows Tim Cook (10-Q, June 2026) vs.
   John Ternus (10-K, Nov 2026), typed as a **different period, not a contradiction**.
5. **Ask:** *"Do Apple's filings report the same revenue figure for fiscal 2025, or was it revised?"*
   → contradiction analysis across every filing that reported the value.
6. **Ask:** *"What was Tesla's revenue in fiscal 2023?"* → **abstains** (entity not in the corpus).
7. Click **Compare all retrieval strategies** → BM25 vs dense vs graph vs adaptive, with the router weights.
8. **Upload** `data/demo_uploads/analyst_key_metrics.csv` (row 1 altered by +7%) → ask about that company's revenue →
   shows a **genuine contradiction**. Upload the near-duplicate TXT → shown as a near duplicate (MinHash).
   Upload the PDF/DOCX → classified and searchable immediately (incremental).
9. Untick **verification** or **decomposition** → show what changes (live ablation).

## 0b. Headline numbers (test split, 75 questions)
- Full system **0.973** accuracy (73/75), precision 0.986 when it answers. Baselines: dense single-pass RAG 0.707, BM25 single-pass 0.52.
- Without decomposition: **0.547**. This is the biggest drop, so multi-step retrieval is the key component.
- Verifier: precision **1.0**. It rejects every wrong value, wrong period, wrong company and irrelevant evidence.
- LangGraph orchestration: **90/90 identical answers** to the plain loop, with no extra latency.
- The 2 failures are both text-only figures (segment revenue, employee count).
- Honest story: in the first run, verification lowered accuracy (0.84). The cause was the NLI veto on numeric and relation
  claims. It was fixed using experiment E7 (NLI-small, no veto on numbers). The first-run results are kept in `reports/results_v1`.

## 1. One-sentence answers to likely questions

**Why LangGraph?** The method has loops: verify → retry with wider retrieval, and iterating over sub-questions whose
inputs depend on earlier answers. A StateGraph makes those loops explicit edges, with a trace per question. Retrievers
are LangChain `BaseRetriever`s, so they plug into any chain. The algorithms themselves (BM25, MinHash, contradiction
typing, verifier) are our own code, so they can be explained and tested.

**Why not just RAG + an LLM?** Plain RAG retrieves passages and lets an LLM paraphrase them. It cannot tell a
restatement from a contradiction, it cannot guarantee that numbers come from the evidence, and it answers even when the
evidence is missing. This system breaks questions into sub-questions, extracts typed facts, explains why figures differ,
checks every claim independently, and abstains when evidence is insufficient.

**BM25 formula?** score = Σ IDF(t) · f·(k₁+1) / (f + k₁(1 − b + b·|D|/avgdl)), with IDF = ln((N − n + 0.5)/(n + 0.5) + 1).
k₁ = 1.5 saturates term frequency; b = 0.75 normalises by length. Written from scratch in `retrieval/lexical.py` and
unit-tested against the formula.

**Why RRF for fusion?** The retrievers' scores live on different scales (BM25 is unbounded, cosine lies in [−1, 1], graph
scores are counts). RRF uses only ranks: Σ w/(60 + rank). It is robust and needs no calibration.

**How does adaptive selection work?** The fine-tuned BERT-mini outputs probabilities for 6 query types. Each retriever's
weight = base + Σ p(type)·Δ. Exact queries lean on BM25, semantic ones on dense/LSA, relational ones switch the graph on.
Metadata filters for company and period are applied afterwards.

**What did you fine-tune and why that model?** BERT-mini (4 layers, 256 hidden units, 11M parameters), multi-label with 6
sigmoid outputs and BCE loss, AdamW at lr 1e-4 for 6 epochs. It is small enough to run in milliseconds on a CPU for every
query, and it captures word order ("the company **that acquired** X") better than bag-of-words. It was compared with
keyword rules, TF-IDF + logistic regression, BERT-tiny and BERT-small.

**Why is the template test score ~1.0?** Template data is easy and repetitive. The honest number is the hand-written
evaluation set. This is listed as a limitation.

**MinHash?** P[min-hash equal] = Jaccard similarity. 128 hashes give an estimate; LSH with 32 bands × 4 rows makes
similar documents collide in some band with probability 1 − (1 − J⁴)³². This finds near-duplicates without comparing
every pair.

**IVF (approximate search)?** k-means splits the vectors into nlist cells; a query scans only the nprobe nearest cells.
Fewer cells scanned means faster but lower recall. At our size (~4.5k vectors) exact search takes about 1 ms, so it is the
final choice; experiment E4 shows where IVF starts to pay off (≥100k vectors).

**LSA?** Truncated SVD of the TF-IDF matrix, X ≈ U_k S_k V_kᵀ, with k = 200. Co-occurring terms share dimensions. New
documents are folded in with V_k, so the SVD does not have to be recomputed.

**How do you tell genuine contradictions from other differences?** An ordered decision procedure: rounding → entity →
period → outlook → loose text reference → scope (GAAP vs non-GAAP, segment) → terminology (narrower concept) →
restatement (later XBRL filing) → only then "genuine". For textual statements: NLI.

**How is the verifier independent of generation?** It never asks the generator. It checks that every number appears in
the cited evidence (after unit normalisation and rounding), that entity and period match, and that NLI entailment holds
for non-numeric claims. It was evaluated on gold and perturbed claims: wrong value, wrong period, wrong company,
irrelevant evidence, swapped role.

**How was the ground truth verified?** Numbers come from the raw XBRL JSON via a separate parser, and the same figure
must appear printed in the 10-K/10-Q text. Role holders must appear next to their title in the most recent filing.
Unverifiable items are excluded.

**Why patterns for NER/RE instead of a transformer?** SEC language is formulaic. Patterns are precise, traceable to the
sentence and cheap on a CPU. Generic NER models don't produce financial relations. Limitation: recall on unusual
phrasing.

**Incremental addition?** Only the new file is processed; every index is append-only. BM25 statistics are counters, LSA
uses folding-in, dense vectors are appended to the nearest IVF centroid, and graph edges are added. The build test shows
identical BM25 scores to a full rebuild, and adding one file takes seconds instead of minutes.

**Biggest limitations?** Text-only figures (segment revenue, employees) are often not extracted. Some competitor/supplier
relations are noisy. The evaluation is partly optimistic because XBRL is both the ground truth and a source the system
can use, and the ablation without structured look-up quantifies this. There are only six companies.

## 2. Where things are in the code
| Requirement | File |
|---|---|
| A: formats, classification, dedup, NER/RE, metadata, incremental | `ingest/loaders.py`, `ingest/pipeline.py`, `ingest/dedup.py`, `ingest/extract.py`, `store.py` |
| B: retrieval, router, BM25 from scratch | `retrieval/lexical.py`, `retrieval/semantic.py`, `retrieval/engine.py` |
| C: transformer tasks, fine-tuning | `nlu/query.py`, `nlu/models.py`, `scripts/train_query_classifier.py` |
| D: multi-step | `reasoning/investigator.py` (`plan`, `answer`, `infer`) |
| E: contradictions | `reasoning/conflicts.py` |
| F: verification | `reasoning/verify.py`, `generation.py` |
| G: experiments | `scripts/run_experiments.py` |
| Evaluation | `scripts/make_eval_set.py`, `scripts/run_eval.py` |
