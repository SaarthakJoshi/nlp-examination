"""Optional small local LLM for fluent summaries, always followed by claim verification.

The default answer path is template-based natural-language generation from verified facts
(deterministic, ~0 ms, cannot hallucinate numbers). An LLM (e.g. Qwen2.5-0.5B-Instruct) can write a
fluent summary from the same evidence; every generated sentence is then checked by the Verifier
and unsupported sentences are flagged/removed. Used in the generation-latency / context-length
experiments and as an optional mode in the app.
"""
from __future__ import annotations

import re
import time

from .reasoning.verify import Verifier
from .textutil import find_companies, split_sentences

_CACHE = {}


class LLMGenerator:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.torch = torch
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(name)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        except TypeError:  # transformers < 4.56 uses torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
        self.load_s = time.time() - t
        self.params = sum(p.numel() for p in self.model.parameters())

    def build_prompt(self, question: str, passages: list[str]) -> str:
        from .lc_components import prompt_messages

        msgs = prompt_messages(question, passages)  # LangChain ChatPromptTemplate
        if msgs:
            try:
                return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                return "\n\n".join(m["content"] for m in msgs) + "\nAnswer:"
        ev = "\n".join(f"[{i + 1}] {p[:700]}" for i, p in enumerate(passages))
        msgs = [{"role": "system", "content": "You are a careful financial analyst. Answer ONLY from the evidence. "
                                              "Quote figures exactly as written in the evidence and cite sources like [1]. "
                                              "If the evidence does not contain the answer, say that it is not in the documents."},
                {"role": "user", "content": f"Evidence:\n{ev}\n\nQuestion: {question}\nAnswer in at most 3 sentences."}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return msgs[0]["content"] + "\n\n" + msgs[1]["content"] + "\nAnswer:"

    def generate(self, question: str, passages: list[str], max_new_tokens: int = 120) -> dict:
        prompt = self.build_prompt(question, passages)
        enc = self.tok(prompt, return_tensors="pt")
        t = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        dt = time.perf_counter() - t
        gen = out[0][enc["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True).strip()
        return {"text": text, "prompt_tokens": int(enc["input_ids"].shape[1]), "generated_tokens": int(len(gen)),
                "latency_s": round(dt, 2), "tokens_per_s": round(len(gen) / dt, 1) if dt else None}


def get_llm(name: str) -> LLMGenerator | None:
    if not name:
        return None
    if name not in _CACHE:
        try:
            _CACHE[name] = LLMGenerator(name)
        except Exception as e:  # pragma: no cover
            print(f"[llm] {name} unavailable: {e}")
            _CACHE[name] = None
    return _CACHE[name]


def verify_generated(text: str, evidence: list[dict], verifier: Verifier) -> dict:
    """Split generated text into sentence-level claims and verify each against the evidence."""
    out = []
    for s in split_sentences(re.sub(r"\[\d+\]", "", text)):
        if len(s.split()) < 3:
            continue
        tk = find_companies(s)
        claim = {"text": s, "kind": "statement", "ticker": tk[0] if tk else None}
        v = verifier.check_claim(claim, evidence)
        out.append({"sentence": s, "supported": v["supported"], "verification": v})
    n = len(out)
    return {"sentences": out, "n": n, "supported_fraction": round(sum(o["supported"] for o in out) / n, 3) if n else None,
            "verified_text": " ".join(o["sentence"] for o in out if o["supported"])}
