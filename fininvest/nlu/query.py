"""Query understanding: entity/metric/period/relation parsing + query-type classification.

Query types (multi-label; a query can be e.g. temporal AND multi-hop):
  exact        - asks for a specific figure, tag, term or quoted phrase
  semantic     - asks about meaning/descriptions (risks, strategy, how/why)
  temporal     - constrained to or comparing reporting periods
  relational   - about relations between entities (acquired, CEO of, supplier, competitor)
  multihop     - needs evidence from several retrieval operations (comparisons, chains)
  contradiction- asks whether sources agree / conflict

Three interchangeable classifiers (compared in reports/):
  RuleQueryClassifier        - keyword baseline
  TfidfQueryClassifier       - TF-IDF + one-vs-rest logistic regression baseline
  TransformerQueryClassifier - fine-tuned BERT-mini (scripts/train_query_classifier.py)
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..textutil import COMPANIES, KNOWN_ORGS, Period, find_companies, find_metrics, parse_periods

LABELS = ["exact", "semantic", "temporal", "relational", "multihop", "contradiction"]

REL_HINTS = {
    "acquired": r"\bacqui(?:re|red|res|sition|sitions)\b|\bbought\b|\bpurchase[ds]?\b|\bmerger\b|\btakeover\b",
    "has_role:ceo": r"\bceo\b|\bchief executive\b",
    "has_role:cfo": r"\bcfo\b|\bchief financial\b",
    "has_role:chair": r"\bchair(?:man|woman)?\b",
    "has_role:president": r"\bpresident\b",
    "has_role": r"\bexecutives?\b|\bofficers?\b|\bwho (?:leads|runs|heads)\b|\bmanagement team\b",
    "supplier_of": r"\bsuppl(?:ier|iers|ies|y)\b|\bmanufactur(?:e|es|er|ers|ing)\b|\bfoundr(?:y|ies)\b|\bfab\b",
    "competes_with": r"\bcompet(?:e|es|itor|itors|ition)\b|\brivals?\b",
    "subsidiary_of": r"\bsubsidiar(?:y|ies)\b|\bowned by\b|\bparent\b",
}
_MULTI = r"\bcompare\b|\bcomparison\b|\bversus\b|\bvs\.?\b|\bboth\b|\bdifference between\b|\bhigher\b|\blower\b|\bgrew faster\b|\bmore than\b|\bless than\b|\bratio\b|\bcombined\b|\btotal of\b|\bwhich (?:company|of)\b|\bchange(?:d)? from\b|\bgrowth\b|\bincrease from\b|\bthe company that\b|\bwho is the .* of the company\b"
_CONTRA = r"\bcontradict\w*\b|\bconflict\w*\b|\bconsistent\b|\binconsisten\w*\b|\bdisagree\w*\b|\bdiscrepanc\w*\b|\bagree\b|\bmatch\b|\brestat\w*\b|\brevis\w*\b|\bsame (?:\w+ )?figure\b|\bdiffer\w*\b"
_SEM = r"\bwhat (?:does|do|did) .* (?:say|describe|mention|state)\b|\bdescribe\b|\bexplain\b|\bwhy\b|\bhow does\b|\bhow do\b|\brisks?\b|\bstrategy\b|\bimpact\b|\boutlook\b|\bsummar\w+\b|\bdiscuss\w*\b|\bapproach\b|\bfactors?\b|\bchallenges?\b|\bopportunit\w+\b"
_EXACT = r"\"[^\"]+\"|'[^']+'|\bhow much\b|\bwhat (?:was|were|is|are) .*(?:revenue|income|eps|assets|cash|sales|margin|expense|debt|dividends|employees)\b|\bexact\w*\b|\bfigure\b|\bamount\b|\bxbrl\b|\b[A-Z][a-z]+[A-Z]\w+\b|\$\s?\d|\baccession\b|\bhow many\b"


@dataclass
class QueryAnalysis:
    text: str
    companies: list[str] = field(default_factory=list)
    orgs: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    periods: list[Period] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    quoted: list[str] = field(default_factory=list)
    unknown_entities: list[str] = field(default_factory=list)
    type_probs: dict = field(default_factory=dict)
    classifier: str = ""

    @property
    def types(self) -> list[str]:
        return [k for k, v in self.type_probs.items() if v >= 0.5]

    def to_dict(self) -> dict:
        return {"companies": self.companies, "other_orgs": self.orgs, "unknown_entities": self.unknown_entities,
                "metrics": self.metrics,
                "periods": [p.label for p in self.periods], "relations": self.relations, "quoted": self.quoted,
                "type_probs": {k: round(v, 3) for k, v in self.type_probs.items()}, "types": self.types,
                "classifier": self.classifier}


_NOT_ENTITY = {"what", "which", "who", "how", "does", "did", "is", "the", "fiscal", "fy", "q1", "q2", "q3", "q4", "gaap",
               "ceo", "cfo", "coo", "cto", "ai", "u.s", "us", "xbrl", "eps", "r&d", "item", "form", "annual", "quarter",
               "company", "companies", "its", "their", "chief", "executive", "financial", "officer", "board", "sec",
               "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
               "november", "december", "china", "europe", "data", "center", "cloud", "non-gaap", "united", "states"}


def unknown_entities(q: str) -> list[str]:
    """Capitalised names used as the subject of the question ("Tesla's", "of Amazon") that are
    neither tracked companies nor known organisations -> the KB cannot answer about them."""
    known = {a for c in COMPANIES.values() for a in c.aliases + c.name.lower().split()} | set(KNOWN_ORGS)
    cands = re.findall(r"\b([A-Z][A-Za-z&\-]+)'s\b", q) + \
        re.findall(r"\b(?:of|for|does|did|at|by|about)\s+([A-Z][A-Za-z&\-]+)\b", q)
    out = []
    for c in cands:
        lc = c.lower()
        if lc in known or lc in _NOT_ENTITY or any(lc in k.split() for k in known):
            continue
        out.append(c)
    return sorted(set(out))


def rule_probs(q: str) -> dict:
    low = q.lower()
    p = {l: 0.0 for l in LABELS}
    if re.search(_EXACT, q) or re.search(_EXACT, low) or find_metrics(q, query_mode=True):
        p["exact"] = 1.0
    if re.search(_SEM, low):
        p["semantic"] = 1.0
    if parse_periods(q) or re.search(r"\b(?:quarter|fiscal|year[- ]over[- ]year|annual|latest|recent|since|before|after|during|as of)\b", low):
        p["temporal"] = 1.0
    if any(re.search(rx, low) for rx in REL_HINTS.values()):
        p["relational"] = 1.0
    if re.search(_MULTI, low) or len(find_companies(q)) > 1 or len(parse_periods(q)) > 1:
        p["multihop"] = 1.0
    if re.search(_CONTRA, low):
        p["contradiction"] = 1.0
    if not any(p.values()):
        p["semantic"] = 1.0
    return p


class RuleQueryClassifier:
    name = "rules"

    def predict(self, queries: list[str]) -> list[dict]:
        return [rule_probs(q) for q in queries]


class TfidfQueryClassifier:
    name = "tfidf-logreg"

    def __init__(self, pipe=None):
        self.pipe = pipe

    def fit(self, texts: list[str], Y: np.ndarray):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.pipeline import make_pipeline, make_union

        self.pipe = make_pipeline(
            make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
            OneVsRestClassifier(LogisticRegression(max_iter=3000, C=8.0, class_weight="balanced")))
        self.pipe.fit(texts, Y)
        return self

    def predict(self, queries: list[str]) -> list[dict]:
        P = self.pipe.predict_proba(queries)
        return [{l: float(v) for l, v in zip(LABELS, row)} for row in P]

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self.pipe, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            return cls(pickle.load(fh))


class TransformerQueryClassifier:
    name = "fine-tuned-transformer"

    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        meta = Path(model_dir) / "thresholds.json"
        self.thr = json.loads(meta.read_text()) if meta.exists() else {l: 0.5 for l in LABELS}

    def predict(self, queries: list[str]) -> list[dict]:
        with self.torch.no_grad():
            enc = self.tok(queries, padding=True, truncation=True, max_length=64, return_tensors="pt")
            P = self.torch.sigmoid(self.model(**enc).logits).numpy()
        # rescale so that the tuned per-label threshold maps to 0.5
        out = []
        for row in P:
            d = {}
            for l, v in zip(LABELS, row):
                t = self.thr.get(l, 0.5)
                d[l] = float(0.5 * v / t) if v < t else float(0.5 + 0.5 * (v - t) / max(1e-6, 1 - t))
            out.append(d)
        return out


def load_query_classifier(cfg: dict, prefer: str = "transformer"):
    mdir = Path(cfg["models"]["query_classifier_dir"])
    if prefer == "transformer" and (mdir / "config.json").exists():
        try:
            return TransformerQueryClassifier(str(mdir))
        except Exception as e:  # pragma: no cover
            print(f"[query] transformer classifier unavailable: {e}")
    base = Path(cfg["paths"]["model_dir"]) / "query_tfidf.pkl"
    if prefer in ("transformer", "tfidf") and base.exists():
        return TfidfQueryClassifier.load(base)
    return RuleQueryClassifier()


def analyze(query: str, classifier=None) -> QueryAnalysis:
    low = query.lower()
    qa = QueryAnalysis(text=query)
    qa.companies = find_companies(query)
    qa.orgs = sorted({v for k, v in KNOWN_ORGS.items()
                      if (re.search(r"(?<![A-Za-z])" + re.escape(k.upper()) + r"(?![A-Za-z])", query) if len(k) <= 3
                          else re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", low))})
    qa.metrics = find_metrics(query, query_mode=True)
    qa.periods = [p for p in parse_periods(query) if p.fy]
    qa.relations = [r for r, rx in REL_HINTS.items() if re.search(rx, low)]
    qa.quoted = re.findall(r"\"([^\"]{3,})\"", query)
    qa.unknown_entities = unknown_entities(query)
    clf = classifier or RuleQueryClassifier()
    probs = clf.predict([query])[0]
    # hard evidence from the parser complements the learned classifier
    if len(qa.companies) > 1 or len(qa.periods) > 1:
        probs["multihop"] = max(probs["multihop"], 0.75)
    if qa.periods:
        probs["temporal"] = max(probs["temporal"], 0.75)
    qa.type_probs = probs
    qa.classifier = getattr(clf, "name", "rules")
    return qa
