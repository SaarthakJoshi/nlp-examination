"""Fine-tune a small transformer for multi-label query-type classification and compare it with
two baselines (keyword rules; TF-IDF + logistic regression).

Model: google/bert_uncased_L-4_H-256_A-4 ("BERT-mini", 11M parameters, Turc et al. 2019).
Why: the router needs a classification every query on a CPU in a few milliseconds; a 4-layer,
256-hidden BERT keeps latency ~5-10 ms while capturing word order and paraphrase better than
bag-of-words. Model-size comparison: BERT-tiny (2 layers, 4.4M) and BERT-small (4 layers, 512 hidden, 29M).

Training: full fine-tuning, [CLS] -> linear head with 6 sigmoid outputs, BCE loss, AdamW
(lr 1e-4, weight decay 0.01, linear warm-up 10%), 6 epochs, batch 32, max 48 tokens. Per-label
decision thresholds are tuned on the validation split. Test: (a) held-out template split,
(b) the hand-written evaluation queries (different wording; the real generalisation test).

Outputs: data/models/query_classifier/ (best model), data/models/query_tfidf.pkl,
         reports/results/query_classifier.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import load_config  # noqa: E402
from fininvest.nlu.query import LABELS, RuleQueryClassifier, TfidfQueryClassifier  # noqa: E402
from fininvest.nlu.train_data import generate  # noqa: E402

MODELS = {"bert-tiny": "google/bert_uncased_L-2_H-128_A-2", "bert-mini": "google/bert_uncased_L-4_H-256_A-4",
          "bert-small": "google/bert_uncased_L-4_H-512_A-8"}


def to_Y(labels_list):
    return np.array([[1 if l in labs else 0 for l in LABELS] for labs in labels_list], dtype=np.float32)


def metrics(Y, P, thr=None):
    from sklearn.metrics import f1_score

    thr = thr or {l: 0.5 for l in LABELS}
    pred = np.stack([(P[:, i] >= thr[l]).astype(int) for i, l in enumerate(LABELS)], axis=1)
    per = {l: round(float(f1_score(Y[:, i], pred[:, i], zero_division=0)), 3) for i, l in enumerate(LABELS)}
    return {"micro_f1": round(float(f1_score(Y, pred, average="micro", zero_division=0)), 3),
            "macro_f1": round(float(f1_score(Y, pred, average="macro", zero_division=0)), 3),
            "exact_match": round(float(np.mean(np.all(pred == Y, axis=1))), 3), "per_label_f1": per}


def probs_of(clf, texts):
    return np.array([[d[l] for l in LABELS] for d in clf.predict(texts)], dtype=np.float32)


def train_transformer(name, hf_id, tr, va, out_dir, epochs=6, lr=1e-4, bs=32, seed=0):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    enc = tok([q for q, _ in tr], padding="max_length", truncation=True, max_length=48, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(to_Y([l for _, l in tr])))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for ids, am, y in dl:
            opt.zero_grad()
            loss = lossf(model(input_ids=ids, attention_mask=am).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item() * len(y)
        Pva = predict_raw(model, tok, [q for q, _ in va])
        m = metrics(to_Y([l for _, l in va]), Pva)
        hist.append({"epoch": ep + 1, "train_loss": round(tot / len(ds), 4), "val_micro_f1": m["micro_f1"]})
        print(f"  [{name}] epoch {ep + 1}: loss={tot / len(ds):.4f} val micro-F1={m['micro_f1']}")
    train_s = time.time() - t0
    # tune per-label thresholds on validation
    Pva = predict_raw(model, tok, [q for q, _ in va])
    Yva = to_Y([l for _, l in va])
    from sklearn.metrics import f1_score

    thr = {}
    for i, l in enumerate(LABELS):
        best = max(np.arange(0.2, 0.81, 0.05), key=lambda t: f1_score(Yva[:, i], (Pva[:, i] >= t).astype(int), zero_division=0))
        thr[l] = round(float(best), 2)
    n_params = sum(p.numel() for p in model.parameters())
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "thresholds.json").write_text(json.dumps(thr))
    return model, tok, thr, {"history": hist, "train_seconds": round(train_s, 1), "params": n_params}


def predict_raw(model, tok, texts):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=48, return_tensors="pt")
            out.append(torch.sigmoid(model(**enc).logits).numpy())
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["bert-tiny", "bert-mini", "bert-small"])
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    data = generate()
    # leakage guard: remove generated queries that equal / nearly equal an evaluation query
    evalq = []
    ep = Path(cfg["paths"]["eval_dir"]) / "queries.jsonl"
    if ep.exists():
        evalq = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_norm = {q["query"].lower().strip(" ?") for q in evalq}
    before = len(data)
    data = [d for d in data if d[0].lower().strip(" ?") not in ev_norm]
    n = len(data)
    tr, va, te = data[:int(0.8 * n)], data[int(0.8 * n):int(0.9 * n)], data[int(0.9 * n):]
    print(f"training data: {n} generated queries (removed {before - n} overlapping with eval); "
          f"train {len(tr)} / val {len(va)} / test {len(te)}")
    Yte = to_Y([l for _, l in te])
    ev_texts = [q["query"] for q in evalq if q.get("types")]
    Yev = to_Y([q["types"] for q in evalq if q.get("types")]) if ev_texts else None
    report = {"labels": LABELS, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "n_eval_handwritten": len(ev_texts),
              "models": {}}

    def evaluate(name, clf_or_fn, thr=None, extra=None):
        fn = clf_or_fn if callable(clf_or_fn) else (lambda X: probs_of(clf_or_fn, X))
        t = time.perf_counter()
        Pte = fn([q for q, _ in te])
        lat = (time.perf_counter() - t) / max(1, len(te)) * 1000
        r = {"template_test": metrics(Yte, Pte, thr), "latency_ms_per_query": round(lat, 2)}
        if ev_texts:
            r["handwritten_eval"] = metrics(Yev, fn(ev_texts), thr)
        r.update(extra or {})
        report["models"][name] = r
        print(f"{name:18s} template-test microF1={r['template_test']['micro_f1']} "
              f"handwritten microF1={r.get('handwritten_eval', {}).get('micro_f1')} latency={r['latency_ms_per_query']}ms")

    evaluate("rules", RuleQueryClassifier())
    tf = TfidfQueryClassifier().fit([q for q, _ in tr], to_Y([l for _, l in tr]))
    tf.save(Path(cfg["paths"]["model_dir"]) / "query_tfidf.pkl")
    evaluate("tfidf-logreg", tf)
    best_name, best_score = None, -1
    tmp_root = Path(cfg["paths"]["model_dir"]) / "qc_candidates"
    for name in args.models:
        try:
            out_dir = tmp_root / name
            model, tok, thr, info = train_transformer(name, MODELS[name], tr, va, out_dir, epochs=args.epochs)
            evaluate(name, lambda X, m=model, t=tok: predict_raw(m, t, X), thr, {"thresholds": thr, **info})
            score = report["models"][name]["template_test"]["micro_f1"]
            if ev_texts:  # select on validation-independent handwritten set? no: select on template validation
                score = metrics(to_Y([l for _, l in va]), predict_raw(model, tok, [q for q, _ in va]), thr)["micro_f1"]
            if score > best_score + 0.005 or (best_name and abs(score - best_score) <= 0.005 and
                                               info["params"] < report["models"][best_name]["params"]):
                best_name, best_score = name, score
        except Exception as e:
            print(f"!! {name} failed: {e}")
            report["models"][name] = {"error": str(e)}
    if best_name:
        import shutil

        dst = Path(cfg["models"]["query_classifier_dir"])
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(tmp_root / best_name, dst)
        report["selected_model"] = best_name
        report["selection_rule"] = "highest validation micro-F1; ties (<=0.005) broken by fewer parameters"
        print(f"selected {best_name} -> {dst}")
    (res_dir / "query_classifier.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING OK ->", res_dir / "query_classifier.json")


if __name__ == "__main__":
    main()
