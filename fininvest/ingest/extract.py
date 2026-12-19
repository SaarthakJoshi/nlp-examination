"""Named-entity, relation and numeric-fact extraction.

Approach: high-precision patterns + gazetteers (tracked SEC filers, frequently mentioned
organisations, executive titles, financial metric lexicon). Rationale: SEC filings are formal,
template-like text in which entities and relations are expressed with very regular phrasing
("X, our Chief Executive Officer", "completed the acquisition of Y"), so patterns give
precise, explainable output on a CPU, and every extracted relation keeps a pointer to the
sentence it came from (traceability). A transformer NER model can be plugged in via
`TransformerNER` for open-domain uploads (evaluated in reports/).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from ..textutil import (COMPANIES, KNOWN_ORGS, METRICS, Period, find_companies, find_scope, parse_dates,
                        parse_money, parse_percents, parse_periods, split_sentences)

_METRIC_RES = {m: re.compile(p, re.I) for m, (p, _, _) in METRICS.items()}

TITLES = {
    "ceo": r"chief executive officer|ceo",
    "cfo": r"chief financial officer|cfo",
    "coo": r"chief operating officer|coo",
    "chair": r"chairman of the board|chairman|chair of the board|chairwoman",
    "president": r"president",
    "cto": r"chief technology officer|cto",
    "general_counsel": r"general counsel|chief legal officer",
    "cao": r"chief accounting officer|principal accounting officer",
}
_TITLE_ANY = "(?i:" + "|".join(f"(?:{v})" for v in TITLES.values()) + ")"
_NAME = r"(?P<name>(?:[A-Z][a-z]+(?:-[A-Z][a-z]+)?|[A-Z]\.)(?:\s(?:[A-Z]\.|[A-Z][a-z]+(?:-[A-Z][a-z]+)?|[A-Z][a-z]*'[A-Z][a-z]+)){1,3})"
_PERSON_TITLE_RES = [
    re.compile(r"(?:/s/\s*)?" + _NAME + r"(?:,|\s*\|)(?:\s*\d{2}\s*\|)?\s+(?i:our\s+|the\s+|its\s+)?(?:[A-Z][\w&]+['’]s\s+)?(?i:executive vice president(?: and)?,?\s+|senior vice president(?: and)?,?\s+)?(?P<title>" + _TITLE_ANY + r")(?:(?:,\s*(?i:and\s+)?|\s+(?i:and)\s+)(?P<title2>" + _TITLE_ANY + r"))?\b"),
    # "Chief Executive Officer Jensen Huang said" (no comma: avoids cross-assigning titles in "A, CEO, B, CFO" lists)
    re.compile(r"(?P<title>" + _TITLE_ANY + r")(?:\s+(?i:and)\s+(?P<title2>" + _TITLE_ANY + r"))?\s+" + _NAME),
]
_BAD_NAME_TOKENS = {"The", "Our", "We", "Board", "Company", "Officer", "Item", "Form", "Section", "Executive",
                    "Chief", "Financial", "Vice", "President", "Senior", "Annual", "Report", "Inc", "Corporation",
                    "Microsoft", "Apple", "Nvidia", "NVIDIA", "Broadcom", "VMware", "Activision", "Blizzard",
                    "Signature", "Title", "Date", "Director", "Directors", "Exhibit", "Principal", "Accounting",
                    "Award", "Awards", "Agreement", "Program", "Ratio", "Plan", "Unit", "Units", "Stock", "Policy",
                    "Compensation", "Letter", "Committee", "Performance", "Restricted", "Recognition", "Pay", "Bonus",
                    "Incentive", "Equity", "Offer", "Employment", "Separation", "Retention", "Grant", "Notice", "Form",
                    "Section", "Statement", "Code", "Conduct", "Ethics", "Certification", "Rule", "Act", "Annual"}

ORG_SUFFIX_RE = re.compile(
    r"\b(?P<org>(?:[A-Z][A-Za-z0-9&.\-]+\s){0,4}(?:Inc\.|Incorporated|Corporation|Corp\.|Ltd\.|Limited|LLC|L\.P\.|plc|Holdings|Co\.|Company|Group|Technologies))",
)
_ACQ_RES = [
    re.compile(r"(?P<buyer>[A-Z][\w&.\- ]{1,40}?)\s+(?:has\s+)?(?:completed|closed|consummated)\s+(?:its|the|our)\s+acquisition of\s+(?P<target>[A-Z][\w&.,\- ]{1,60}?)(?:\s*\(|,|\.|\s+on|\s+for|\s+in)", re.I),
    re.compile(r"\bacquisition of\s+(?P<target>[A-Z][\w&.,\- ]{1,60}?)\s+by\s+(?P<buyer>[A-Z][\w&.\- ]{1,40}?)(?:\s*\(|,|\.|\s+on|\s+for|\s+in)"),
    re.compile(r"(?P<buyer>[A-Z][\w&.\- ]{1,40}?)\s+(?:acquired|agreed to acquire|will acquire)\s+(?P<target>[A-Z][\w&.,\- ]{1,60}?)(?:\s*\(|,|\.|\s+on|\s+for|\s+in)"),
    re.compile(r"\b(?:we|the company)\s+(?:completed|closed)\s+(?:our|the|its)\s+acquisition of\s+(?P<target>[A-Z][\w&.,\- ]{1,60}?)(?:\s*\(|,|\.|\s+on|\s+for|\s+in)", re.I),
]
_SUPPLIER_RES = [
    re.compile(r"(?:rely|relies|depend|depends)\s+on\s+(?:third[- ]party\s+)?(?:foundries|suppliers|manufacturers|partners)?[^.]{0,80}?(?:such as|including)\s+(?P<org>[A-Z][\w&.\- ]{2,60}?)(?:\s*\(|,|\.|\s+to\b|\s+and\b)", re.I),
    re.compile(r"(?P<org>Taiwan Semiconductor Manufacturing Company(?: Limited)?|TSMC|Samsung Electronics|Foxconn|Hon Hai)\b[^.]{0,80}?\b(?:manufactur|produc|fabricat)", re.I),
]
_COMPETE_RE = re.compile(r"(?:competitors?|compete with|competition from)\s+(?:include|includes|including|such as)?\s*(?P<list>[^.]{5,250})", re.I)
_SUBSID_RE = re.compile(r"(?P<sub>[A-Z][\w&.\- ]{2,50}?),?\s+(?:is\s+)?(?:now\s+)?a\s+wholly[- ]owned subsidiary of\s+(?P<parent>[A-Z][\w&.\- ]{2,50}?)(?:\s*\(|,|\.|\s)", re.I)
_CHANGE_CUE = re.compile(r"(increas|decreas|grew|growth|rose|declin|up|down|higher|lower|change|improv|offset|driven)\w*\s+(?:of\s+|by\s+)?(?:approximately\s+)?$", re.I)
_PRIOR_CUE = re.compile(r"(compared (?:to|with)|versus|vs\.?|from|prior year|a year ago|last year)\s*(?:the\s+)?(?:prior[- ]year\s+)?(?:amount of\s+)?$", re.I)


@dataclass
class Entity:
    text: str
    label: str  # ORG, PERSON, MONEY, PERCENT, DATE, PERIOD, METRIC
    norm: str


@dataclass
class Relation:
    subj: str
    rel: str
    obj: str
    sentence: str
    date: str | None = None
    attrs: dict | None = None


def _canon_org(name: str) -> str:
    n = name.strip(" ,.")
    low = n.lower()
    hits = find_companies(n)
    if hits:
        return COMPANIES[hits[0]].name
    for k, v in sorted(KNOWN_ORGS.items(), key=lambda kv: -len(kv[0])):
        if len(k) > 3 and re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", low):
            return v
        if len(k) <= 3 and re.search(r"(?<![A-Za-z])" + re.escape(k.upper()) + r"(?![A-Za-z])", n):
            return v
    n = re.sub(r"^(?:the|our|its)\s+", "", n, flags=re.I)
    return n


def extract_entities(text: str) -> list[Entity]:
    ents: list[Entity] = []
    for t in find_companies(text):
        ents.append(Entity(COMPANIES[t].name, "ORG", COMPANIES[t].name))
    low = text.lower()
    for k, v in KNOWN_ORGS.items():
        if len(k) <= 3:
            if re.search(r"(?<![A-Za-z])" + re.escape(k.upper()) + r"(?![A-Za-z])", text):
                ents.append(Entity(k.upper(), "ORG", v))
        elif re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", low):
            ents.append(Entity(k, "ORG", v))
    for m in ORG_SUFFIX_RE.finditer(text):
        org = m.group("org").strip()
        if len(org.split()) >= 2:
            ents.append(Entity(org, "ORG", _canon_org(org)))
    for name, title in extract_people(text):
        ents.append(Entity(name, "PERSON", name))
    for mo in parse_money(text):
        ents.append(Entity(mo.text, "MONEY", str(mo.value)))
    for p in parse_percents(text):
        ents.append(Entity(f"{p}%", "PERCENT", str(p)))
    for d in parse_dates(text):
        ents.append(Entity(d, "DATE", d))
    for p in parse_periods(text):
        ents.append(Entity(p.label, "PERIOD", p.label))
    for mname, rx in _METRIC_RES.items():
        if rx.search(text):
            ents.append(Entity(mname, "METRIC", mname))
    # de-duplicate on (label, norm)
    seen, out = set(), []
    for e in ents:
        key = (e.label, e.norm.lower())
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _title_key(title: str) -> str:
    tl = title.lower()
    for k, v in TITLES.items():
        if re.fullmatch(v, tl):
            return k
    return tl


def extract_people(sentence: str) -> list[tuple[str, str]]:
    out = []
    for rx in _PERSON_TITLE_RES:
        for m in rx.finditer(sentence):
            name = m.group("name").strip()
            toks = name.split()
            if any(t.strip(".,") in _BAD_NAME_TOKENS for t in toks) or len(toks) < 2:
                continue
            out.append((name, _title_key(m.group("title"))))
            if m.groupdict().get("title2"):
                out.append((name, _title_key(m.group("title2"))))
    return out


def extract_relations(text: str, doc_company: str | None = None) -> list[Relation]:
    rels: list[Relation] = []
    comp_name = COMPANIES[doc_company].name if doc_company in COMPANIES else None
    compete_ctx, compete_header = -1, ""
    for idx, sent in enumerate(split_sentences(text)):
        if len(sent) > 1200:
            continue
        dates = parse_dates(sent)
        # executives: only attach to the document's company unless another tracked company is named
        for name, title in extract_people(sent):
            comps = find_companies(sent)
            org = COMPANIES[comps[0]].name if comps else comp_name
            if org:
                rels.append(Relation(name, f"has_role:{title}", org, sent))
        for rx in _ACQ_RES:
            for m in rx.finditer(sent):
                buyer = m.groupdict().get("buyer") or comp_name
                if not buyer or re.search(r"\b(?:we|our|us|the company)\b", buyer, re.I) or buyer[0].islower():
                    buyer = comp_name
                target = _canon_org(m.group("target"))
                buyer = _canon_org(buyer) if buyer else None
                if buyer and target and buyer != target and len(target) > 2:
                    rels.append(Relation(buyer, "acquired", target, sent, dates[0] if dates else None))
        if comp_name:
            known = {c.name for c in COMPANIES.values()} | set(KNOWN_ORGS.values())
            regulators = {"SEC", "Federal Trade Commission", "European Commission", "Competition and Markets Authority",
                          "Internal Revenue Service"}
            low = sent.lower()
            if re.search(r"\bcompetitors?\s+(?:include|are|such as)\b", low):
                compete_ctx = idx + 8  # bullet lists that follow "Our current competitors include:"
                compete_header = sent
            noise = re.search(r"merger|acqui|competition and markets|antitrust|competition authorit|competition law|regulator", low)
            orgs = None
            if (re.search(r"\bcompet(?:e|es|itor|itors|ition|itive)\b", low) or idx <= compete_ctx) and not noise and len(sent) < 900:
                orgs = [e.norm for e in extract_entities(sent) if e.label == "ORG"]
                for o in orgs:
                    if o in known and o != comp_name and o not in regulators and o != "Taiwan Semiconductor Manufacturing Company":
                        ev = sent if re.search(r"compet", low) else f"{compete_header} … {sent}"
                        rels.append(Relation(comp_name, "competes_with", o, ev))
            elif re.search(r"\bfoundr\w*|\bcontract manufactur\w*|\bsuppliers?\b|\bpurchase[sd]? \w+ from\b|\bto (?:produce|manufacture|assemble|fabricate)\b|\boutsourcing partners?\b", low):
                orgs = [e.norm for e in extract_entities(sent) if e.label == "ORG"]
                for o in orgs:
                    if o in known and o != comp_name and o not in regulators:
                        rels.append(Relation(o, "supplier_of", comp_name, sent))
        for m in _SUBSID_RE.finditer(sent):
            rels.append(Relation(_canon_org(m.group("sub")), "subsidiary_of", _canon_org(m.group("parent")), sent))
    # de-duplicate
    seen, out = set(), []
    for r in rels:
        k = (r.subj.lower(), r.rel, r.obj.lower())
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


_EXCLUDE_CTX = re.compile(r"deferred revenue|unearned revenue|remaining performance obligation|backlog|revenue from (?!operations)|"
                          r"customers?\b|accounted for|recogni[sz]ed (?:over|ratably)|outlook|guidance|expects?\b|expected|"
                          r"anticipate|forecast|target|range of|per share data|pro forma|share of", re.I)
_CLEAN_LEVEL = re.compile(r"(?:total |record |quarterly |full[- ]year |annual |fiscal (?:year )?\d{2,4} |fourth[- ]quarter |third[- ]quarter |second[- ]quarter |first[- ]quarter )*"
                          r"(?:net )?(?:revenues?|net sales|net income|net earnings|operating income|gross margin|gross profit)"
                          r"(?: for (?:the )?(?:[\w ]{0,40}?))?(?:,)?\s+(?:was|were|of|totaled|reached|came in at|amounted to|grew to|increased to|rose to|decreased to|declined to)\s+(?:a record\s+)?(?:approximately\s+)?\$", re.I)


def extract_numeric_facts(text: str, ticker: str | None, doc_period: Period | None = None,
                          doc_scale: float = 1.0) -> list[dict]:
    """Sentence-level (metric, value, period, scope) facts from prose such as
    'Revenue for the fourth quarter was $22.10 billion, up 22% from the previous quarter'.
    Money amounts that are changes ('increased $7.5 billion') or prior-period comparatives
    ('compared with $6.1 billion') are not taken as the level of the metric."""
    facts = []
    for sent in split_sentences(text):
        if len(sent) > 600 or "|" in sent:
            continue
        monies = parse_money(sent, doc_scale)
        if not monies:
            continue
        for metric, rx in _METRIC_RES.items():
            if metric in ("employees",):
                continue
            for mm in rx.finditer(sent):
                # nearest money after the metric mention, not a change/prior amount
                cand = None
                for mo in monies:
                    if mo.span[0] < mm.end():
                        continue
                    if mo.span[0] - mm.end() > 90:
                        break
                    prefix = sent[max(0, mo.span[0] - 40):mo.span[0]]
                    if _CHANGE_CUE.search(prefix) or _PRIOR_CUE.search(prefix):
                        continue
                    between = sent[mm.end():mo.span[0]].lower()
                    if re.search(r"\b(?:cost|expense|margin|tax)\b", between) and metric == "revenue":
                        break
                    cand = mo
                    break
                if cand is None:
                    continue
                pers = parse_periods(sent, default_fy=doc_period.fy if doc_period else None)
                ctx = sent.lower()
                if pers:
                    per = pers[0]
                elif doc_period is not None:
                    if re.search(r"full[- ]year|fiscal year|for the year|annual", ctx):
                        per = Period(doc_period.fy, 0)
                    elif re.search(r"quarter|quarterly", ctx):
                        per = doc_period if doc_period.fq else Period(doc_period.fy, 0)
                    else:
                        per = doc_period
                else:
                    per = Period(None)
                if re.search(r"full[- ]year|fiscal year", ctx) and per.fq and not re.search(r"quarter", ctx):
                    per = Period(per.fy, 0)
                scope = find_scope(sent)
                window = sent[max(0, mm.start() - 60):cand.span[1]]
                if re.search(r"outlook|guidance|expects?\b|expected|anticipate|forecast", sent, re.I):
                    scope = scope + ["outlook"]
                clean = bool(_CLEAN_LEVEL.search(window)) and not _EXCLUDE_CTX.search(sent) and bool(pers) \
                    and not re.search(r"recogni[sz]ed revenue|included in|respectively", sent, re.I)
                facts.append({
                    "ticker": ticker, "metric": metric, "value": cand.value,
                    "unit": "USD/shares" if metric.startswith("eps") else "USD",
                    "period_label": per.label, "fy": per.fy, "fq": per.fq, "start": None, "end": None,
                    "form": None, "filed": None, "accn": None, "xbrl_tag": None,
                    "scope": "outlook" if "outlook" in scope else ("non-GAAP" if "non-GAAP" in scope else ("segment" if "segment" in scope else "GAAP/unspecified")),
                    "sentence": sent, "money_text": cand.text, "quality": "clean" if clean else "loose",
                })
                break
    return facts
