# Evaluation summary (test split, 75 queries)

## Retrieval (relevant = chunks of the gold source files containing the gold evidence)

| strategy | Recall@5 | Recall@10 | Hit@5 | MRR@10 | nDCG@10 | latency ms |
|---|---|---|---|---|---|---|
| bm25 | 0.269 | 0.29 | 0.577 | 0.428 | 0.27 | 38.8 |
| tfidf | 0.256 | 0.292 | 0.592 | 0.434 | 0.271 | 41.8 |
| lsa | 0.256 | 0.323 | 0.648 | 0.472 | 0.289 | 58.3 |
| dense | 0.319 | 0.352 | 0.789 | 0.42 | 0.28 | 78.7 |
| dense_ivf | 0.325 | 0.348 | 0.789 | 0.425 | 0.279 | 61.5 |
| graph | 0.062 | 0.077 | 0.169 | 0.094 | 0.054 | 30.7 |
| hybrid_rrf | 0.317 | 0.367 | 0.746 | 0.518 | 0.319 | 74.1 |
| adaptive | 0.324 | 0.335 | 0.704 | 0.502 | 0.298 | 91.0 |
| adaptive_no_metadata | 0.237 | 0.249 | 0.592 | 0.439 | 0.236 |  |

## Answer quality, baselines and ablations

| configuration | accuracy | precision when answered | abstain rate | unsupported-claim rate | citation precision | mean latency ms | p95 ms |
|---|---|---|---|---|---|---|---|
| full_system | 0.84 | 0.952 | 0.173 | 0.122 | 0.762 | 567.3 | 1249.0 |
| baseline_bm25_single_pass | 0.52 | 0.685 | 0.28 | 0.0 | 0.558 | 80.5 | 68.8 |
| baseline_dense_single_pass | 0.707 | 0.739 | 0.08 | 0.0 | 0.644 | 107.6 | 110.3 |
| ablation_no_decomposition | 0.467 | 0.635 | 0.307 | 0.111 | 0.616 | 341.3 | 1013.3 |
| ablation_no_verification | 0.973 | 0.986 | 0.067 | 0.0 | 0.723 | 231.4 | 795.5 |
| ablation_fixed_fusion | 0.84 | 0.952 | 0.173 | 0.122 | 0.766 | 444.5 | 1089.6 |
| ablation_no_structured_lookup | 0.84 | 0.952 | 0.173 | 0.122 | 0.762 | 500.4 | 1198.3 |
| ablation_no_conflict_analysis | 0.84 | 0.952 | 0.173 | 0.122 | 0.762 | 500.4 | 1093.4 |

### Accuracy by category (full system)

- bridge: 0.0
- contradiction: 1.0
- exact_numeric: 0.882
- multihop_compare: 1.0
- multihop_growth: 0.833
- relational: 0.667
- robustness_calendar: 1.0
- robustness_paraphrase: 1.0
- robustness_text_only: 0.0
- semantic: 1.0
- temporal: 0.917
- unanswerable: 1.0

## Verifier (independent evaluation)

- **full_verifier**: acc 0.911, precision 1.0, recall 0.683, F1 0.811; by case {'gold': 0.909, 'wrong_value': 1.0, 'wrong_period': 1.0, 'wrong_entity': 1.0, 'irrelevant_evidence': 1.0, 'gold_text': 0.433, 'role_or_direction_swap': 1.0}
- **numeric_rules_only (no NLI)**: acc 0.867, precision 1.0, recall 0.524, F1 0.688; by case {'gold': 1.0, 'wrong_value': 1.0, 'wrong_period': 1.0, 'wrong_entity': 1.0, 'irrelevant_evidence': 1.0, 'gold_text': 0.0, 'role_or_direction_swap': 1.0}
- **nli_only**: acc 0.8, precision 0.636, recall 0.667, F1 0.651; by case {'gold': 0.879, 'wrong_value': 1.0, 'wrong_period': 0.303, 'wrong_entity': 0.97, 'irrelevant_evidence': 1.0, 'gold_text': 0.433, 'role_or_direction_swap': 1.0}
- **lexical_overlap_baseline**: acc 0.747, precision 0.542, recall 0.619, F1 0.578; by case {'gold': 1.0, 'wrong_value': 0.576, 'wrong_period': 0.576, 'wrong_entity': 0.879, 'irrelevant_evidence': 1.0, 'gold_text': 0.2, 'role_or_direction_swap': 0.967}

## Contradiction-type classifier: accuracy 1.0 on 360 controlled pairs

{'consistent': 1.0, 'different_entity': 1.0, 'different_period': 1.0, 'different_scope': 1.0, 'different_terminology': 1.0, 'genuine_contradiction': 1.0, 'restatement': 1.0, 'unclear_reference': 1.0}

## Failure analysis: 12 failed test queries

{'over-abstention (evidence retrieved but claim rejected/not extracted)': 6, 'combination step failed (one sub-answer missing or wrong)': 1, 'retrieval miss (no relevant chunk retrieved)': 5}

- Q027 [exact_numeric] What was VMware's total revenue in fiscal 2023? -> gold: 13.35 billion USD | abstained | decision=abstain
- Q028 [exact_numeric] How much net income did VMware report for fiscal 2023? -> gold: 1.31 billion USD | abstained | decision=abstain
- Q031 [temporal] What was VMware's revenue in the second quarter of fiscal 2024? -> gold: 3.41 billion USD | abstained | decision=abstain
- Q032 [multihop_growth] By what percentage did VMware's revenue change from fiscal 2022 to fiscal 2023? -> gold: +3.9% | growth missing/wrong | decision=partial
- Q044 [relational] Who is the chief executive officer of NVIDIA? -> gold: Jen-Hsun Huang | abstained | decision=abstain
- Q063 [relational] Which company acquired Activision Blizzard? -> gold: Microsoft | abstained | decision=abstain
- Q064 [relational] Which company acquired VMware? -> gold: Broadcom | abstained | decision=abstain
- Q065 [relational] Who manufactures NVIDIA's chips? -> gold: Taiwan Semiconductor | entity missing | decision=partial
- Q067 [bridge] Who is the CEO of the company that acquired VMware? -> gold: Hock Tan | abstained | decision=abstain
- Q068 [bridge] Who is the CEO of the company that acquired Activision Blizzard? -> gold: Satya Nadella | abstained | decision=abstain
- Q084 [robustness_text_only] What was NVIDIA's Data Center segment revenue in the third quarter of fiscal 2027? -> gold: 107.6 billion USD | value missing | decision=answer
- Q085 [robustness_text_only] How many employees did NVIDIA have at the end of its last fiscal year? -> gold: approximately 42,000 | abstained | decision=abstain