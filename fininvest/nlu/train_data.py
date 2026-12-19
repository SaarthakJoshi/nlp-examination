"""Template-based generator for query-type training data (multi-label).

Deliberately uses a WIDER entity vocabulary than the corpus (other companies, topics, periods)
so the classifier learns query *structure* rather than memorising our six companies. The
hand-written evaluation queries (eval/queries.jsonl) are never generated here; the training
script checks for exact and near-exact overlap and drops any colliding example.
"""
from __future__ import annotations

import random

COMPANIES = ["Apple", "Microsoft", "NVIDIA", "Broadcom", "VMware", "Activision Blizzard", "Tesla", "Amazon", "Meta",
             "Alphabet", "Intel", "AMD", "Oracle", "Salesforce", "Adobe", "Qualcomm", "Netflix", "IBM", "Cisco",
             "Texas Instruments", "Micron", "PayPal", "Uber", "Walmart", "Coca-Cola", "Pfizer", "JPMorgan", "Visa"]
METRICS = ["revenue", "net sales", "total revenue", "net income", "profit", "operating income", "gross margin",
           "diluted EPS", "earnings per share", "R&D expense", "research and development spending", "total assets",
           "cash and cash equivalents", "free cash flow", "operating cash flow", "share buybacks", "dividends paid",
           "long-term debt", "income tax expense", "headcount", "number of employees", "data center revenue",
           "services revenue", "cloud revenue"]
PERIODS = ["fiscal 2023", "fiscal year 2022", "FY2024", "FY21", "2022", "2023", "Q3 2024", "the second quarter of fiscal 2023",
           "Q1 FY2025", "the fourth quarter of 2022", "calendar 2023", "fiscal 2020", "the most recent quarter",
           "the latest fiscal year", "last year"]
TOPICS = ["artificial intelligence", "AI", "export controls", "supply chain risks", "competition", "cybersecurity",
          "climate change", "regulation", "China", "inflation", "interest rates", "gaming", "cloud growth", "antitrust",
          "the semiconductor shortage", "foreign exchange", "litigation", "data privacy", "talent retention", "pricing"]
ROLES = ["CEO", "CFO", "chief executive officer", "chief financial officer", "chairman", "president", "COO"]
TARGETS = ["VMware", "Activision Blizzard", "LinkedIn", "Nuance", "Mellanox", "Symantec", "Figma", "Slack", "GitHub",
           "Xilinx", "Red Hat", "Twitter", "Whole Foods", "Instagram", "Beats", "Arm", "CA Technologies", "Brocade"]
PHRASES = ["remaining performance obligations", "material weakness", "going concern", "Item 1A", "goodwill impairment",
           "non-GAAP", "segment information", "forward-looking statements"]
TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss", "OperatingIncomeLoss", "EarningsPerShareDiluted",
        "ResearchAndDevelopmentExpense"]
SOURCES = ["press release", "10-K", "annual report", "quarterly report", "earnings release", "XBRL data", "10-Q"]

# (template, labels)
T = [
    ("What was {C}'s {M} in {P}?", "exact temporal"),
    ("How much {M} did {C} report for {P}?", "exact temporal"),
    ("{C} {M} {P}", "exact temporal"),
    ("Tell me {C}'s {M} for {P}", "exact temporal"),
    ("what were the {M} of {C} during {P}", "exact temporal"),
    ("Give me the exact {M} figure of {C}", "exact"),
    ("What is {C}'s {M}?", "exact"),
    ("How many employees does {C} have?", "exact"),
    ("What value is reported under the XBRL tag {TAG} for {C}?", "exact"),
    ("Find where {C} mentions \"{PH}\"", "exact"),
    ("Which filing of {C} contains the phrase \"{PH}\"?", "exact"),
    ("What does {C} say about {TOPIC}?", "semantic"),
    ("How does {C} describe its exposure to {TOPIC}?", "semantic"),
    ("Explain {C}'s strategy regarding {TOPIC}", "semantic"),
    ("Summarize the main risk factors of {C}", "semantic"),
    ("What challenges does {C} mention related to {TOPIC}?", "semantic"),
    ("Why did {C}'s {M} change?", "semantic"),
    ("What drove the change in {C}'s {M} in {P}?", "semantic temporal"),
    ("Describe how {TOPIC} affects {C}'s business", "semantic"),
    ("What is {C}'s outlook on {TOPIC}?", "semantic"),
    ("Discuss {C}'s approach to {TOPIC} in {P}", "semantic temporal"),
    ("What happened to {C}'s {M} in {P}?", "exact temporal"),
    ("{C}'s {M} before {P}", "exact temporal"),
    ("Show {C}'s quarterly {M} for {P}", "exact temporal"),
    ("Who is the {R} of {C}?", "relational"),
    ("Who serves as {C}'s {R}?", "relational"),
    ("Name the {R} at {C}", "relational"),
    ("Which company acquired {O}?", "relational"),
    ("Who bought {O}?", "relational"),
    ("What companies has {C} acquired?", "relational"),
    ("When did {C} complete the acquisition of {O}?", "relational temporal"),
    ("Who are {C}'s main competitors?", "relational"),
    ("Which firms compete with {C}?", "relational"),
    ("Which suppliers does {C} depend on?", "relational"),
    ("Who manufactures {C}'s chips?", "relational"),
    ("Is {O} a subsidiary of {C}?", "relational"),
    ("Compare {C}'s and {C2}'s {M} in {P}", "exact temporal multihop"),
    ("Which had higher {M} in {P}, {C} or {C2}?", "exact temporal multihop"),
    ("{C} vs {C2} {M} {P}", "exact temporal multihop"),
    ("How did {C}'s {M} change from {P} to {P2}?", "exact temporal multihop"),
    ("What was the growth in {C}'s {M} between {P} and {P2}?", "exact temporal multihop"),
    ("Calculate the year-over-year growth of {C}'s {M} in {P}", "exact temporal multihop"),
    ("Did {C}'s {M} grow faster than its {M2} in {P}?", "exact temporal multihop"),
    ("Who is the {R} of the company that acquired {O}?", "relational multihop"),
    ("What was the {M} of the company that bought {O} in {P}?", "relational multihop exact temporal"),
    ("How do {C} and {C2} describe {TOPIC}?", "semantic multihop"),
    ("What is the combined {M} of {C} and {C2}?", "exact multihop"),
    ("Do {C}'s {S} and {S2} agree on {M} for {P}?", "contradiction exact temporal"),
    ("Are there conflicting {M} figures for {C} in {P}?", "contradiction exact temporal"),
    ("Is the {M} reported by {C} consistent across filings?", "contradiction exact"),
    ("Was {C}'s {P} {M} restated later?", "contradiction exact temporal"),
    ("Check whether sources disagree about {C}'s {TOPIC}", "contradiction semantic"),
    ("Do the documents contradict each other on the price paid for {O}?", "contradiction relational"),
    ("Why do {C}'s {S} and {S2} show different {M}?", "contradiction semantic exact"),
    ("Is there a discrepancy between {C}'s {M} in the {S} and the {S2}?", "contradiction exact"),
    ("Do {C} and {C2} report {M} for the same period in {P}?", "contradiction multihop temporal exact"),
]


def _fill(t: str, rng: random.Random) -> str:
    c, c2 = rng.sample(COMPANIES, 2)
    m, m2 = rng.sample(METRICS, 2)
    p, p2 = rng.sample(PERIODS[:12], 2)
    s, s2 = rng.sample(SOURCES, 2)
    return t.format(C=c, C2=c2, M=m, M2=m2, P=p, P2=p2, TOPIC=rng.choice(TOPICS), R=rng.choice(ROLES),
                    O=rng.choice(TARGETS), PH=rng.choice(PHRASES), TAG=rng.choice(TAGS), S=s, S2=s2)


def _perturb(q: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.15:
        return q.lower()
    if r < 0.25:
        return q.rstrip("?")
    if r < 0.32:
        return "Please tell me: " + q[0].lower() + q[1:]
    if r < 0.38:
        return q.replace("What", "Can you find what", 1)
    return q


def generate(n_per_template: int = 30, seed: int = 7) -> list[tuple[str, list[str]]]:
    rng = random.Random(seed)
    out, seen = [], set()
    for t, labs in T:
        for _ in range(n_per_template):
            q = _perturb(_fill(t, rng), rng)
            if q.lower() not in seen:
                seen.add(q.lower())
                out.append((q, labs.split()))
    rng.shuffle(out)
    return out
