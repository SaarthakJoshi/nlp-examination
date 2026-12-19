"""Shared text utilities: tokenisation, entity gazetteer, money/period/metric parsing.

Design note: the financial domain is dominated by a small closed vocabulary of
metrics (revenue, net income, ...), reporting periods (fiscal years/quarters
that differ per company) and figures with units. Normalising these three is what
makes exact-term, temporal and contradiction reasoning possible, so they are
handled with explicit, testable rules instead of a black-box model.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Iterable

# ---------------------------------------------------------------- tokenisation
STOPWORDS = set(
    """a an the and or but if of at by for with about against between into through during before after above
    below to from up down in out on off over under again further then once here there when where why how all any
    both each few more most other some such no nor not only own same so than too very s t can will just don should
    now i me my we our ours you your he him his she her it its they them their what which who whom this that these
    those am is are was were be been being have has had having do does did doing would could ought also per
    as up via within whose""".split()
)
# words that carry meaning in financial questions and must survive stopword removal
KEEP = {"not", "no", "up", "down", "before", "after", "over", "under", "between", "against", "more", "most"}
STOPWORDS -= KEEP

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def simple_stem(tok: str) -> str:
    """Very light suffix stripping (Porter-style step 1) — keeps tokens readable.
    'revenues'->'revenue', 'acquired'->'acquire', 'reporting'->'report'."""
    if len(tok) <= 4 or tok.isdigit():
        return tok
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            if suf == "s" and tok.endswith("ss"):
                return tok
            return tok[: -len(suf)] + rep
    return tok


def tokenize(text: str, stem: bool = True, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    out = []
    for t in toks:
        if drop_stop and t in STOPWORDS:
            continue
        out.append(simple_stem(t) if stem else t)
    return out


def split_sentences(text: str) -> list[str]:
    if "\n" in text:
        return [s for line in text.split("\n") for s in split_sentences(line)]
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # avoid splitting on decimals, abbreviations like Inc. / U.S. / No.
    parts = re.split(r"(?<!\b[A-Z]\.)(?<!\bInc\.)(?<!\bCorp\.)(?<!\bNo\.)(?<!\bCo\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bvs\.)(?<!\bU\.S\.)(?<=[.!?])\s+(?=[A-Z(\"'])", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- companies
@dataclass
class Company:
    ticker: str
    name: str
    cik: str
    aliases: list[str]
    fye_month: int  # fiscal-year-end month (after shifting 52/53-week dates back 7 days)


COMPANIES: dict[str, Company] = {
    "MSFT": Company("MSFT", "Microsoft Corporation", "0000789019", ["microsoft", "msft"], 6),
    "ATVI": Company("ATVI", "Activision Blizzard, Inc.", "0000718877", ["activision blizzard", "activision", "atvi"], 12),
    "AVGO": Company("AVGO", "Broadcom Inc.", "0001730168", ["broadcom", "avgo"], 10),
    "VMW": Company("VMW", "VMware, Inc.", "0001124610", ["vmware", "vmw"], 1),
    "NVDA": Company("NVDA", "NVIDIA Corporation", "0001045810", ["nvidia", "nvda"], 1),
    "AAPL": Company("AAPL", "Apple Inc.", "0000320193", ["apple", "aapl"], 9),
}

# Other organisations frequently mentioned in the corpus (non-filers in our data set)
KNOWN_ORGS = {
    "tsmc": "Taiwan Semiconductor Manufacturing Company", "taiwan semiconductor": "Taiwan Semiconductor Manufacturing Company",
    "samsung": "Samsung", "amazon": "Amazon", "alphabet": "Alphabet", "google": "Alphabet", "meta": "Meta Platforms",
    "intel": "Intel", "amd": "AMD", "advanced micro devices": "AMD", "qualcomm": "Qualcomm", "sony": "Sony",
    "nintendo": "Nintendo", "openai": "OpenAI", "dell": "Dell Technologies", "dell technologies": "Dell Technologies",
    "linkedin": "LinkedIn", "github": "GitHub", "nuance": "Nuance Communications", "king": "King Digital Entertainment",
    "foxconn": "Foxconn", "hon hai": "Foxconn", "mellanox": "Mellanox", "arm": "Arm", "symantec": "Symantec",
    "ca technologies": "CA Technologies", "ca, inc.": "CA Technologies", "brocade": "Brocade",
    "ftc": "Federal Trade Commission", "federal trade commission": "Federal Trade Commission",
    "european commission": "European Commission", "cma": "Competition and Markets Authority",
    "competition and markets authority": "Competition and Markets Authority",
    "irs": "Internal Revenue Service", "internal revenue service": "Internal Revenue Service", "sec": "SEC",
    "huawei": "Huawei", "alibaba": "Alibaba Group", "baidu": "Baidu", "marvell": "Marvell Technology", "cisco": "Cisco",
    "arista": "Arista Networks", "hewlett packard enterprise": "Hewlett Packard Enterprise", "oracle": "Oracle",
    "salesforce": "Salesforce", "ibm": "IBM", "red hat": "Red Hat", "sap": "SAP", "nutanix": "Nutanix", "citrix": "Citrix",
    "electronic arts": "Electronic Arts", "take-two": "Take-Two Interactive", "tencent": "Tencent", "netease": "NetEase",
    "epic games": "Epic Games", "ubisoft": "Ubisoft", "roblox": "Roblox", "amazon web services": "Amazon",
    "mediatek": "MediaTek", "texas instruments": "Texas Instruments", "nxp": "NXP", "infineon": "Infineon",
    "micron": "Micron", "sk hynix": "SK hynix", "xilinx": "Xilinx", "emc": "EMC", "lattice": "Lattice Semiconductor",
    "palo alto networks": "Palo Alto Networks", "crowdstrike": "CrowdStrike", "servicenow": "ServiceNow",
    "wistron": "Wistron", "fabrinet": "Fabrinet", "amkor": "Amkor", "spil": "SPIL", "jabil": "Jabil", "flex ltd": "Flex",
    "zoom": "Zoom", "slack": "Slack", "meta platforms": "Meta Platforms", "xiaomi": "Xiaomi", "lenovo": "Lenovo",
    "hp inc": "HP Inc.", "nokia": "Nokia", "ericsson": "Ericsson", "coreweave": "CoreWeave", "anthropic": "Anthropic",
}

_ALIAS_INDEX: list[tuple[str, str]] = sorted(
    [(a, c.ticker) for c in COMPANIES.values() for a in c.aliases + [c.name.lower()]], key=lambda x: -len(x[0])
)


def find_companies(text: str) -> list[str]:
    """Return tickers of tracked companies mentioned in text (ordered by first mention)."""
    low = text.lower()
    hits: dict[str, int] = {}
    for alias, tick in _ALIAS_INDEX:
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", low):
            if alias in ("apple",) and re.match(r"apple (music|tv|watch|pay|card|store)", low[m.start():m.start() + 12]):
                pass  # still Apple the company
            hits[tick] = min(hits.get(tick, 10**9), m.start())
    return [t for t, _ in sorted(hits.items(), key=lambda x: x[1])]


def company_name(ticker: str | None) -> str:
    if ticker and ticker in COMPANIES:
        return COMPANIES[ticker].name
    return ticker or "unknown"


# ---------------------------------------------------------------- metrics
# concept -> (regex for text, list of XBRL us-gaap tags, human label)
METRICS: dict[str, tuple[str, list[str], str]] = {
    "revenue": (
        r"(?<!cost of )(?<!costs of )\b(?:total )?(?:net )?(?:revenues?|net sales|total net sales)\b(?! growth rate)",
        ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
         "RevenueFromContractWithCustomerIncludingAssessedTax"], "revenue"),
    "net_income": (r"\bnet (?:income|earnings|\(loss\) income|income \(loss\)|loss)\b", ["NetIncomeLoss", "ProfitLoss"], "net income"),
    "operating_income": (r"\b(?:operating income|income from operations|operating profit|operating \(loss\) income)\b",
                         ["OperatingIncomeLoss"], "operating income"),
    "gross_profit": (r"\bgross (?:profit|margin)\b", ["GrossProfit"], "gross margin"),
    "eps_diluted": (r"\bdiluted (?:earnings|net income|eps)(?: per share)?\b|\bearnings per diluted share\b",
                    ["EarningsPerShareDiluted"], "diluted EPS"),
    "rd_expense": (r"\bresearch and development\b", ["ResearchAndDevelopmentExpense"], "R&D expense"),
    "total_assets": (r"\btotal assets\b", ["Assets"], "total assets"),
    "cash": (r"\bcash and cash equivalents\b", ["CashAndCashEquivalentsAtCarryingValue"], "cash and cash equivalents"),
    "operating_cash_flow": (r"\b(?:cash flows? from operations|operating cash flow|cash provided by operating activities|cash from operations)\b",
                            ["NetCashProvidedByUsedInOperatingActivities"], "operating cash flow"),
    "free_cash_flow": (r"\bfree cash flow\b", [], "free cash flow"),
    "share_repurchase": (r"\b(?:repurchases? of (?:common )?stock|share repurchases?|stock repurchases?|repurchased)\b",
                         ["PaymentsForRepurchaseOfCommonStock"], "share repurchases"),
    "dividends": (r"\bdividends?\b", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"], "dividends paid"),
    "income_tax": (r"\b(?:provision for income taxes|income tax expense|income taxes)\b", ["IncomeTaxExpenseBenefit"], "income tax expense"),
    "long_term_debt": (r"\blong-term debt\b", ["LongTermDebtNoncurrent", "LongTermDebt"], "long-term debt"),
    "employees": (r"\b(?:full-time employees|employees|headcount)\b", [], "employees"),
}
XBRL_TO_METRIC = {tag: m for m, (_, tags, _) in METRICS.items() for tag in tags}
_METRIC_RES = {m: re.compile(p, re.I) for m, (p, _, _) in METRICS.items()}

# words in the query that name a metric differently from the documents (terminology layer)
METRIC_QUERY_SYNONYMS = {
    "revenue": ["revenue", "revenues", "sales", "net sales", "turnover", "top line", "top-line"],
    "net_income": ["net income", "profit", "earnings", "bottom line", "net earnings", "net loss"],
    "operating_income": ["operating income", "operating profit", "income from operations", "ebit"],
    "gross_profit": ["gross margin", "gross profit"],
    "eps_diluted": ["eps", "earnings per share", "diluted eps"],
    "rd_expense": ["r&d", "research and development"],
    "total_assets": ["total assets", "assets"],
    "cash": ["cash and cash equivalents", "cash position"],
    "operating_cash_flow": ["operating cash flow", "cash from operations"],
    "free_cash_flow": ["free cash flow", "fcf"],
    "share_repurchase": ["buyback", "buybacks", "repurchase", "repurchases"],
    "dividends": ["dividend", "dividends"],
    "income_tax": ["income tax", "tax expense"],
    "long_term_debt": ["long-term debt", "debt"],
    "employees": ["employees", "headcount", "workforce", "staff"],
}


def find_metrics(text: str, query_mode: bool = False) -> list[str]:
    out = []
    low = text.lower()
    if query_mode:
        for m, syns in METRIC_QUERY_SYNONYMS.items():
            if any(re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", low) for s in syns):
                out.append(m)
        # "earnings" alone in a question about EPS
        if "eps_diluted" in out and "net_income" in out and "per share" in low:
            out.remove("net_income")
        if "total_assets" in out and "total assets" not in low:
            out.remove("total_assets")
        return out
    for m, rx in _METRIC_RES.items():
        if rx.search(text):
            out.append(m)
    return out


def metric_label(m: str) -> str:
    return METRICS.get(m, ("", [], m))[2]


# ---------------------------------------------------------------- scope markers
SCOPE_PATTERNS = {
    "non-GAAP": r"\bnon-gaap\b|\badjusted\b|\bexcluding\b|\bpro forma\b",
    "segment": r"\bsegment\b|\bdivision\b|\bdata center\b|\bgaming\b|\bintelligent cloud\b|\bproductivity and business processes\b|\bmore personal computing\b|\bservices\b|\biphone\b|\bsemiconductor solutions\b|\binfrastructure software\b",
    "constant-currency": r"\bconstant currency\b",
    "continuing-ops": r"\bcontinuing operations\b",
    "region": r"\bamericas\b|\beurope\b|\bgreater china\b|\bjapan\b|\brest of asia pacific\b|\bunited states\b",
}


def find_scope(text: str) -> list[str]:
    low = text.lower()
    return [s for s, p in SCOPE_PATTERNS.items() if re.search(p, low)]


# ---------------------------------------------------------------- money / numbers
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "trillion": 1e12, "tn": 1e12}
MONEY_RE = re.compile(
    r"(?P<neg>\()?\$\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<scale>trillion|billion|million|thousand|bn|mn|tn|[bmk])?\b",
    re.I,
)
PCT_RE = re.compile(r"(?P<num>-?\d+(?:\.\d+)?)\s?(?:%|percent\b)", re.I)
NUM_RE = re.compile(r"(?<![\w.$])(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s*(?P<scale>billion|million|thousand))?(?![\w%])", re.I)


@dataclass
class Money:
    value: float
    text: str
    span: tuple[int, int]
    unit: str = "USD"


def parse_money(text: str, default_scale: float = 1.0) -> list[Money]:
    out = []
    for m in MONEY_RE.finditer(text):
        num = float(m.group("num").replace(",", ""))
        sc = m.group("scale")
        scale = _SCALE.get(sc.lower(), 1.0) if sc else default_scale
        val = num * scale
        if m.group("neg") and text[m.end():m.end() + 1] == ")":
            val = -val
        out.append(Money(val, m.group(0).strip(), m.span()))
    return out


def parse_percents(text: str) -> list[float]:
    return [float(m.group("num")) for m in PCT_RE.finditer(text)]


def fmt_money(v: float | None, unit: str = "USD") -> str:
    if v is None:
        return "n/a"
    if unit in ("USD/shares", "USD/share"):
        return f"${v:,.2f} per share"
    if unit not in ("USD",):
        return f"{v:,.0f} {unit}"
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f} billion"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f} million"
    return f"{sign}${a:,.0f}"


def numbers_in(text: str) -> list[float]:
    """All numeric magnitudes mentioned (money with scale, percents, plain numbers)."""
    vals = [m.value for m in parse_money(text)]
    for m in NUM_RE.finditer(text):
        n = float(m.group("num").replace(",", ""))
        sc = m.group("scale")
        vals.append(n * (_SCALE[sc.lower()] if sc else 1.0))
    return vals


def close(a: float, b: float, rel: float = 0.005) -> bool:
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b))


def approx_in(value: float, candidates: Iterable[float], rel: float = 0.01) -> bool:
    """value matches a candidate allowing rounding to the precision typically used in prose."""
    for c in candidates:
        if close(value, c, rel):
            return True
    return False


# ---------------------------------------------------------------- periods
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}


@dataclass(frozen=True)
class Period:
    fy: int | None
    fq: int = 0  # 0 = full fiscal year, 1-4 quarter
    calendar: bool = False  # True if the user explicitly said calendar year
    instant: str | None = None  # ISO date for balance-sheet items

    @property
    def label(self) -> str:
        if self.instant:
            return f"as of {self.instant}"
        if self.fy is None:
            return "unspecified period"
        pre = "CY" if self.calendar else "FY"
        return f"Q{self.fq} {pre}{self.fy}" if self.fq else f"{pre}{self.fy}"


def fiscal_period_from_dates(ticker: str | None, start: str | None, end: str) -> Period:
    """Map an (start, end) reporting window to the company's own fiscal year/quarter."""
    e = dt.date.fromisoformat(end) - dt.timedelta(days=7)  # 52/53-week calendars end a few days into next month
    fye = COMPANIES[ticker].fye_month if ticker in COMPANIES else 12
    fy = e.year if e.month <= fye else e.year + 1
    if start is None:
        return Period(fy, 0, instant=end)
    days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
    if days > 300:
        return Period(fy, 0)
    if 80 <= days <= 100:
        q = ((e.month - fye - 1) % 12) // 3 + 1
        return Period(fy, q)
    return Period(fy, -1)  # other durations (half-year, nine months) are tagged but not used for matching


_FY_RE = re.compile(r"\b(?:fiscal(?: year)?|fy)\s?'?(?P<y>(?:19|20)?\d{2})\b", re.I)
_Q_RE = re.compile(
    r"\b(?:(?P<ord>first|second|third|fourth|1st|2nd|3rd|4th) quarter|q(?P<qn>[1-4]))(?: of| and)?(?: (?:the )?(?:fiscal(?: year)?|fy|calendar(?: year)?))?\s?'?(?P<y>(?:19|20)\d{2}|\d{2})?\b",
    re.I,
)
_CAL_RE = re.compile(r"\bcalendar(?: year)? (?P<y>(?:19|20)\d{2})\b", re.I)
_YEAR_RE = re.compile(r"(?<![\d$.,])(?P<y>(?:19|20)\d{2})(?![\d,])")


def _yy(y: str) -> int:
    y = int(y)
    return y + 2000 if y < 100 else y


def parse_periods(text: str, default_fy: int | None = None) -> list[Period]:
    """Extract reporting periods mentioned in a query or sentence."""
    out: list[Period] = []
    used: list[tuple[int, int]] = []

    def free(span):
        return all(span[1] <= a or span[0] >= b for a, b in used)

    for m in _Q_RE.finditer(text):
        q = ORD.get((m.group("ord") or "").lower()) or int(m.group("qn") or 0)
        y = m.group("y")
        fy = _yy(y) if y else default_fy
        cal = "calendar" in m.group(0).lower()
        out.append(Period(fy, q, calendar=cal))
        used.append(m.span())
    for m in _CAL_RE.finditer(text):
        if free(m.span()):
            out.append(Period(_yy(m.group("y")), 0, calendar=True))
            used.append(m.span())
    for m in _FY_RE.finditer(text):
        if free(m.span()):
            out.append(Period(_yy(m.group("y")), 0))
            used.append(m.span())
    for m in _YEAR_RE.finditer(text):
        if free(m.span()):
            out.append(Period(int(m.group("y")), 0))
            used.append(m.span())
    # de-duplicate, keep order
    seen, res = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


DATE_RE = re.compile(
    r"\b(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(?P<d>\d{1,2}),\s+(?P<y>(?:19|20)\d{2})\b",
    re.I,
)


def parse_dates(text: str) -> list[str]:
    out = []
    for m in DATE_RE.finditer(text):
        try:
            out.append(dt.date(int(m.group("y")), MONTHS[m.group("mon").lower()[:3]], int(m.group("d"))).isoformat())
        except ValueError:
            pass
    return out


def years_in(text: str) -> list[int]:
    return sorted({int(m.group("y")) for m in _YEAR_RE.finditer(text)})
