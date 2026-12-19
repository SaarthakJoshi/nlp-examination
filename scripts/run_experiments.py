"""Resource-constrained optimisation experiments (requirement G). Configuration choices are made
on the DEV split; test-split numbers are reported alongside for transparency only.

  E1 chunk size            100 / 180 / 300 / 500 words   (full re-ingestion per setting)
  E2 retrieval depth k     3 / 5 / 8 / 12 / 20
  E3 embedding model       MiniLM-L3 (17M) / MiniLM-L6 (22M) / bge-small (33M)
  E4 exact vs approximate  brute force vs IVF (nlist x nprobe) + scaling test at 100k vectors
  E5 context length        1 / 2 / 4 / 8 evidence passages for the LLM generator (+ verifier)
  E6 generation            template NLG vs Qwen2.5-0.5B-Instruct (optionally 1.5B with --big)
  E7 NLI model size        nli-deberta-v3-xsmall (22M backbone) vs nli-deberta-v3-small (44M)
Outputs: reports/results/experiments.json, experiments_summary.md
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import ROOT, load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval as RE  # noqa: E402


def retrieval_scores(sysm, Q, strategies=("adaptive", "bm25", "dense"), k=10):
    out = {}
    for s in strategies:
        per, lat = [], []
        for q in Q:
            rel = RE.relevant_chunks(sysm, q)
            if not rel:
                continue
            r = sysm.engine.search(q["query"], strategy=s, k=k)
            lat.append(r["latency_ms"])
            per.append(RE.ranking_metrics([h["chunk_id"] for h in r["hits"]], rel, k))
        if per:
            out[s] = {m: round(float(np.mean([p[m] for p in per])), 3) for m in ("recall@5", "mrr@10", "ndcg@10")}
            out[s]["latency_ms"] = round(float(np.mean(lat)), 1)
    return out


def answer_acc(sysm, Q, **kw):
    ok, lat = [], []
    for q in Q:
        t = time.perf_counter()
        a = sysm.ask(q["query"], **kw)
        lat.append((time.perf_counter() - t) * 1000)
        ok.append(RE.judge(q, a)[0])
    return round(float(np.mean(ok)), 3), round(float(np.mean(lat)), 1)


def e1_chunk_size(cfg, dev, test, sizes):
    from build_index import ingest_all  # noqa

    res = {}
    for cs in sizes:
        idx = ROOT / "data" / "index_exp" / f"cs{cs}"
        if idx.exists():
            shutil.rmtree(idx)
        idx.mkdir(parents=True)
        shutil.copy(Path(cfg["paths"]["index_dir"]) / "doctype_clf.pkl", idx / "doctype_clf.pkl")
        c2 = load_config(overrides={"chunking": {"chunk_words": cs, "overlap_words": max(10, int(cs * 0.15))},
                                    "paths": {"index_dir": str(idx)}})
        t = time.time()
        sysm = ingest_all(c2)
        build_s = time.time() - t
        RE.relevant_chunks.__defaults__[0].clear()
        r = {"chunks": sysm.store.stats()["chunks"], "build_seconds": round(build_s, 1),
             "dev_retrieval": retrieval_scores(sysm, dev), "test_retrieval": retrieval_scores(sysm, test)}
        r["dev_answer_accuracy"], r["dev_answer_latency_ms"] = answer_acc(sysm, dev)
        res[cs] = r
        print(f"  E1 chunk={cs}: chunks={r['chunks']} dev MRR(adaptive)={r['dev_retrieval'].get('adaptive', {}).get('mrr@10')} "
              f"dev acc={r['dev_answer_accuracy']} build={build_s:.0f}s")
        del sysm
    RE.relevant_chunks.__defaults__[0].clear()
    return res


def e2_depth(sysm, dev, test):
    res = {}
    for k in (3, 5, 8, 12, 20):
        acc, lat = answer_acc(sysm, dev, k=k)
        acc_t, lat_t = answer_acc(sysm, test, k=k)
        res[k] = {"dev_accuracy": acc, "dev_latency_ms": lat, "test_accuracy": acc_t, "test_latency_ms": lat_t}
        print(f"  E2 k={k}: dev acc={acc} lat={lat}ms | test acc={acc_t}")
    return res


def e3_embeddings(sysm, cfg, dev, test, models):
    from fininvest.nlu import models as M
    from fininvest.retrieval.semantic import DenseIndex

    rows = [(c["chunk_id"], c["text"]) for c in sysm.store.all_indexed_chunks()]
    orig = sysm.engine.dense
    res = {}
    for name in models:
        try:
            d = DenseIndex(name)
            t = time.time()
            d.add_many(rows, batch_size=32)
            enc_s = time.time() - t
            if not len(d.ids):
                raise RuntimeError("model unavailable")
            sysm.engine.dense = d
            m = M.embedder(name)
            params = sum(p.numel() for p in m.parameters())
            r = {"params_M": round(params / 1e6, 1), "dim": int(d.emb.shape[1]), "corpus_encode_s": round(enc_s, 1),
                 "dev": retrieval_scores(sysm, dev, ("dense",)).get("dense"), "test": retrieval_scores(sysm, test, ("dense",)).get("dense")}
            res[name] = r
            print(f"  E3 {name}: params={r['params_M']}M encode={enc_s:.0f}s dev MRR={r['dev'] and r['dev']['mrr@10']}")
        except Exception as e:
            res[name] = {"error": str(e)}
            print(f"  E3 {name} failed: {e}")
    sysm.engine.dense = orig
    return res


def e4_ann(sysm, Q):
    d = sysm.engine.dense
    if not len(d.ids):
        return {"error": "no dense index"}
    qs = [q["query"] for q in Q]
    QV = np.vstack([d.encode_query(q) for q in qs])
    res = {"corpus_vectors": len(d.ids), "configs": {}}
    t = time.perf_counter()
    exact_top = [np.argsort(-d.scores_exact(v))[:10] for v in QV for _ in range(5)][::5]
    res["exact_ms_per_query"] = round((time.perf_counter() - t) / len(QV) * 1000 / 1, 3)
    for nlist in (16, 32, 64):
        d.build_ivf(nlist)
        for nprobe in (1, 2, 4, 8):
            t = time.perf_counter()
            tops = [np.argsort(-d.scores_ivf(v, nprobe))[:10] for v in QV]
            ms = (time.perf_counter() - t) / len(QV) * 1000
            rec = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(tops, exact_top)]))
            res["configs"][f"nlist={nlist},nprobe={nprobe}"] = {"recall@10_vs_exact": round(rec, 3), "ms_per_query": round(ms, 3),
                                                                "fraction_scanned": round(nprobe / nlist, 3)}
    d.build_ivf(sysm.cfg["retrieval"]["ivf_nlist"])
    # scaling test with synthetic unit vectors (where does ANN start to pay off?)
    rng = np.random.default_rng(0)
    scal = {}
    for n in (10_000, 100_000):
        X = rng.standard_normal((n, d.emb.shape[1])).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        from fininvest.retrieval.semantic import DenseIndex

        tmp = DenseIndex(d.model_name)
        tmp.emb, tmp.ids = X, [str(i) for i in range(n)]
        t = time.time()
        tmp.build_ivf(int(np.sqrt(n)))
        build = time.time() - t
        qv = X[:20] + 0.05 * rng.standard_normal((20, X.shape[1])).astype(np.float32)
        t = time.perf_counter()
        ex = [np.argpartition(-(X @ v), 10)[:10] for v in qv]
        ex_ms = (time.perf_counter() - t) / 20 * 1000
        t = time.perf_counter()
        ap = [np.argpartition(-tmp.scores_ivf(v, 8), 10)[:10] for v in qv]
        ap_ms = (time.perf_counter() - t) / 20 * 1000
        scal[n] = {"exact_ms": round(ex_ms, 2), "ivf_ms(nprobe=8)": round(ap_ms, 2), "ivf_build_s": round(build, 1),
                   "recall@10": round(float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ap, ex)])), 3)}
    res["scaling_synthetic"] = scal
    print(f"  E4 exact={res['exact_ms_per_query']}ms; scaling={scal}")
    return res


def e5_e6_generation(sysm, cfg, dev, llms):
    from fininvest.generation import get_llm, verify_generated

    qs = [q for q in dev if q["answer_type"] in ("number", "entity", "keywords")][:6]
    if len(qs) < 4:
        qs = qs + [q for q in dev if q not in qs][:6 - len(qs)]
    res = {"template": {}, "llm": {}}
    # template NLG timing = full pipeline minus nothing (generation is string formatting)
    acc, lat = answer_acc(sysm, qs)
    res["template"] = {"accuracy": acc, "pipeline_latency_ms": lat, "generation_ms": "<1", "supported_fraction": 1.0}
    for name in llms:
        g = get_llm(name)
        if g is None:
            res["llm"][name] = {"error": "could not load"}
            continue
        per_ctx = {}
        for n_ctx in (1, 2, 4, 8):
            lat, toks, sup, ptoks = [], [], [], []
            for q in qs:
                hits = sysm.engine.search(q["query"], strategy="adaptive", k=n_ctx)["hits"]
                passages = [h["text"] for h in hits]
                out = g.generate(q["query"], passages)
                ver = verify_generated(out["text"], [{"text": p, "chunk_id": h["chunk_id"], "ticker": h["ticker"]} for p, h in zip(passages, hits)],
                                       sysm.investigator.verifier)
                lat.append(out["latency_s"])
                toks.append(out["generated_tokens"])
                ptoks.append(out["prompt_tokens"])
                if ver["supported_fraction"] is not None:
                    sup.append(ver["supported_fraction"])
            per_ctx[n_ctx] = {"mean_prompt_tokens": int(np.mean(ptoks)), "mean_latency_s": round(float(np.mean(lat)), 2),
                              "mean_generated_tokens": int(np.mean(toks)),
                              "verified_supported_fraction": round(float(np.mean(sup)), 3) if sup else None}
            print(f"  E5/E6 {name} ctx={n_ctx}: prompt={per_ctx[n_ctx]['mean_prompt_tokens']} tok, "
                  f"latency={per_ctx[n_ctx]['mean_latency_s']}s, supported={per_ctx[n_ctx]['verified_supported_fraction']}")
        res["llm"][name] = {"params_M": round(g.params / 1e6), "load_s": round(g.load_s, 1), "by_context_passages": per_ctx}
    return res


def e7_nli(sysm, cfg, test, models):
    from fininvest.nlu import models as M

    res = {}
    orig = sysm.nli
    for name in models:
        n = M.nli(name)
        if not n.available():
            res[name] = {"error": "unavailable"}
            continue
        sysm.nli = n
        r = RE.eval_verifier(sysm, test, cfg)
        res[name] = {k: v for k, v in r.items() if k in ("full_verifier", "nli_only", "n_cases")}
    sysm.nli = orig
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--big", action="store_true", help="also test Qwen2.5-1.5B-Instruct")
    ap.add_argument("--chunk-sizes", nargs="*", type=int, default=[100, 180, 300])
    args = ap.parse_args()
    cfg = load_config()
    res_dir = Path(cfg["paths"]["results_dir"])
    from fininvest.system import System

    sysm = System(cfg)
    dev = RE.load_queries(cfg, "dev")
    test = RE.load_queries(cfg, "test")
    print(f"dev={len(dev)} test={len(test)}")
    out = {"dev_n": len(dev), "test_n": len(test)}
    path = res_dir / "experiments.json"
    if path.exists():
        out.update(json.loads(path.read_text(encoding="utf-8")))

    def save():
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    if "E2" not in args.skip:
        print("E2 retrieval depth"); out["E2_retrieval_depth"] = e2_depth(sysm, dev, test); save()
    if "E3" not in args.skip:
        print("E3 embedding models")
        out["E3_embedding_models"] = e3_embeddings(sysm, cfg, dev, test, ["sentence-transformers/paraphrase-MiniLM-L3-v2",
                                                                          "sentence-transformers/all-MiniLM-L6-v2",
                                                                          "BAAI/bge-small-en-v1.5"]); save()
    if "E4" not in args.skip:
        print("E4 exact vs approximate"); out["E4_exact_vs_ivf"] = e4_ann(sysm, dev + test); save()
    if "E7" not in args.skip:
        print("E7 NLI model size")
        out["E7_nli_models"] = e7_nli(sysm, cfg, test, ["cross-encoder/nli-deberta-v3-xsmall", "cross-encoder/nli-deberta-v3-small"]); save()
    if "E5" not in args.skip:
        print("E5/E6 generation & context length")
        llms = ["Qwen/Qwen2.5-0.5B-Instruct"] + (["Qwen/Qwen2.5-1.5B-Instruct"] if args.big else [])
        out["E5_E6_generation"] = e5_e6_generation(sysm, cfg, dev, llms); save()
    if "E1" not in args.skip:
        print("E1 chunk size (re-ingests the corpus per setting)")
        del sysm
        out["E1_chunk_size"] = e1_chunk_size(cfg, dev, test, args.chunk_sizes); save()
    write_summary(out, res_dir / "experiments_summary.md")
    print("EXPERIMENTS OK ->", path)


def write_summary(o, path):
    L = ["# Resource experiments (selection on dev split; test shown for transparency)", ""]
    if "E1_chunk_size" in o:
        L += ["## E1 chunk size", "", "| words | chunks | build s | dev MRR adaptive | dev MRR bm25 | dev MRR dense | dev answer acc | test MRR adaptive |", "|---|---|---|---|---|---|---|---|"]
        for cs, r in o["E1_chunk_size"].items():
            d, t = r["dev_retrieval"], r["test_retrieval"]
            L.append(f"| {cs} | {r['chunks']} | {r['build_seconds']} | {d.get('adaptive', {}).get('mrr@10')} | {d.get('bm25', {}).get('mrr@10')} | "
                     f"{d.get('dense', {}).get('mrr@10')} | {r['dev_answer_accuracy']} | {t.get('adaptive', {}).get('mrr@10')} |")
    if "E2_retrieval_depth" in o:
        L += ["", "## E2 retrieval depth k", "", "| k | dev acc | dev latency ms | test acc | test latency ms |", "|---|---|---|---|---|"]
        for k, r in o["E2_retrieval_depth"].items():
            L.append(f"| {k} | {r['dev_accuracy']} | {r['dev_latency_ms']} | {r['test_accuracy']} | {r['test_latency_ms']} |")
    if "E3_embedding_models" in o:
        L += ["", "## E3 embedding model", "", "| model | params M | dim | corpus encode s | dev MRR | dev R@5 | test MRR | query ms |", "|---|---|---|---|---|---|---|---|"]
        for m, r in o["E3_embedding_models"].items():
            if "error" in r:
                L.append(f"| {m} | error: {r['error']} |||||||")
                continue
            L.append(f"| {m} | {r['params_M']} | {r['dim']} | {r['corpus_encode_s']} | {r['dev'] and r['dev']['mrr@10']} | "
                     f"{r['dev'] and r['dev']['recall@5']} | {r['test'] and r['test']['mrr@10']} | {r['test'] and r['test']['latency_ms']} |")
    if "E4_exact_vs_ivf" in o and "configs" in o["E4_exact_vs_ivf"]:
        e = o["E4_exact_vs_ivf"]
        L += ["", f"## E4 exact vs IVF (corpus {e['corpus_vectors']} vectors; exact = {e['exact_ms_per_query']} ms/query)", "",
              "| config | recall@10 vs exact | ms/query | fraction scanned |", "|---|---|---|---|"]
        for c, r in e["configs"].items():
            L.append(f"| {c} | {r['recall@10_vs_exact']} | {r['ms_per_query']} | {r['fraction_scanned']} |")
        L += ["", f"Scaling (synthetic): {e.get('scaling_synthetic')}"]
    if "E5_E6_generation" in o:
        g = o["E5_E6_generation"]
        L += ["", "## E5/E6 generation and context length", "", f"Template NLG: {g['template']}", ""]
        for m, r in g["llm"].items():
            if "error" in r:
                L.append(f"- {m}: {r['error']}")
                continue
            L += [f"### {m} ({r['params_M']}M params, load {r['load_s']} s)", "", "| passages | prompt tokens | latency s | generated tokens | verified-supported fraction |", "|---|---|---|---|---|"]
            for n, x in r["by_context_passages"].items():
                L.append(f"| {n} | {x['mean_prompt_tokens']} | {x['mean_latency_s']} | {x['mean_generated_tokens']} | {x['verified_supported_fraction']} |")
    if "E7_nli_models" in o:
        L += ["", "## E7 NLI model size (verifier evaluation)", ""]
        for m, r in o["E7_nli_models"].items():
            L.append(f"- {m}: {json.dumps(r)}")
    Path(path).write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
