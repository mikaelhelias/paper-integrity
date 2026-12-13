# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ethics approval and trial registration numbers, and how widely each one is used.

One approval can properly cover several papers: follow-up analyses, stored samples used within
the approved scope, a cohort, a tissue bank, or tissue bought from a supplier that holds its own
approval. A number carried by many papers whose samples, countries or diseases differ is worth
comparing with the approval document. The number of papers alone never grades a finding above
weak, and nothing here says that an approval was misused.

`extract` reads the numbers from one paper, `ApprovalIndex` keeps them for a review collection,
and `findings` words the result. Counts across the literature come from
`references.approval_lookup`, on request only.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterable

from .model import Document, Finding, Location, Strength
from .textutil import normalize

NAME = "study_approvals"
MAX_NUMBERS = 12  # numbers kept per paper
MIN_LOCAL = 3  # papers of a collection that share a number before it is reported
MIN_LITERATURE = 10  # the same across the literature
MANY = 30  # papers from which a wide scope is graded moderate
LOOKUP_DAYS = 90  # age at which a stored lookup is asked for again

# --- reading the numbers ---------------------------------------------------------------------

_CONTEXT = re.compile(
    r"\bethic|\bIRB\b|\bIEC\b|\bREC\b|review\s+board|\bIACUC\b|helsinki|animal\s+(?:care|welfare|experiment|use|stud)|"
    r"under\s+approval\s+(?:numbers?|no)|protection\s+of\s+persons|protection\s+des\s+personnes|human\s+(?:subjects?|research)\b.{0,60}\bapprov", re.I)
_NEXT_SENTENCE = re.compile(r"(?<=[a-z0-9)\]*])[.;]\s+(?=[A-Z])")
# what a sentence has to speak of for a bare reference in brackets to be an approval
_APPROVAL_WORDS = re.compile(r"approv|\bethic|review\s+board|\bIRB\b|\bIACUC\b|committee|\bpermit|authori[sz]|helsinki", re.I)
_GLUED_LABEL = re.compile(r"\b(nos?|nr|ref|id)\.(?=[A-Za-z]{0,8}[-_]?\d)", re.I)  # "No.2021-019"
_ABBREVIATION = re.compile(r"\b(?:No|Nos|Nr|Ref|Reg|Approv|Co|Ltd|Inc|Dr|Prof|St|Univ|Dept|e\.g|i\.e|cf|approx)$", re.I)
_TOKEN = re.compile(
    r"(?<![\w@/-])(?<!\d\.)"
    r"(?:[\[(](?P<y>(?:19|20)\d\d)[\])]\s*(?:No\.?\s*)?(?P<n>\d{1,6})"  # [2020] 161, (2020) No. 161
    r"|(?P<y2>(?:19|20)\d\d)\s*[\[(](?P<n2>\d{1,6})[\])]"  # 2020 (161)
    r"|(?P<t>[A-Za-z0-9]+(?:[-/._]{0,2}[(\[][A-Za-z0-9-]{1,12}[)\]](?=[-/._]*[A-Za-z0-9])|[-/._]{1,2}[A-Za-z0-9]+|(?<=[)\]])[A-Za-z0-9]+)*))")
_CUE = re.compile(
    r"(?:numbers?|\bnos?\b\.?|\bnr\b\.?|n\s?[°º]|№|#|\bids?\b|identifier|codes?|reference|\bref\b\.?|approval|approved(?:\s+\w+){0,3}|"
    r"protocols?|permit|licen[cs]e|certificate|registration|document|opinion|agreement|decision|authori[sz]ation|clearance|file|\bIRB\b|\bIEC\b|\bREC\b|\bIACUC\b|\bCPP\b|committee|"
    r"\bunder|\bis|\bwas|\band|[,&:(\[/])\s*[:.,;#]*\s*[(\[]?\s*$", re.I)
_STRONG_CUE = re.compile(
    r"(?:numbers?|\bnos?\b\.?|\bnr\b\.?|n\s?[°º]|№|#|\bids?\b|identifier|codes?|reference|\bref\b\.?|approval|protocols?|"
    r"certificate|agreement|decision|authori[sz]ation|clearance|\bIRB\b|\bIEC\b|\bREC\b|\bIACUC\b|\bCPP\b)\s*(?:is|was|are|were)?\s*[:.,;#]*\s*[(\[]?\s*$", re.I)
_NOT_AN_APPROVAL = re.compile(
    r"(?:grants?|fund(?:ed|ing)|foundation|supported\s+by|award|directive|regulations?|decrees?|\blaws?\b|\bact\b|guidelines?|"
    r"standards?|publications?|arrays?|TMAs?|plasmids?|addgene|antibod(?:y|ies)|abcam|sigma|\bNIH\b|\bDHHS\b|\bGB\b|GB/T|\bISO\b|\bCFR\b|catalog(?:ue)?|\bcat\b\.?|\blot\b|batch|version|"
    r"doi|https?|www|tel|phone|fax|passages?|\baged?\b|strains?|stock|production|quality|facility|"
    r"dated|\bdate\b|between|from|until|during|since|"
    r"January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s*(?:[\w.,:#'()]+\s+){0,2}[\w.,:#(]*\s*$", re.I)
_UNIT_AFTER = re.compile(r"^\s*(?:%|°|mg|kg|g\b|µ|μ|u?[lLmM]\b|ml|mm|cm|nm|days?|weeks?|months?|years?|patients|mice|rats|samples|"
                         r"cases|participants|women|men\b|h\b|hours?|min\b|×|x\s?\d)")
_REJECT = re.compile(
    r"^(?:(?:19|20)\d\d(?:[-/.](?:19|20)?\d\d){0,2}|\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)?\d\d|10\.\d{4,9}.*|"
    r"(?:19|20)?\d\d[/-]\d{2,4}[/-](?:E[CUE]{1,2}|UE|CEE|EEC)|GB[-/T]*\d+.*|GBT\d+.*|\d+(?:st|nd|rd|th)|"
    r"S[YC]XK.*|CD\d+.*|IRB0{2,}\d+|FWA\d+|IORG\d+|P\d{1,2}|COVID.*|SARS.*|HTTPS?.*|WWW.*|\d{4}-\d{3}[\dX]|0000-000\d.*)$", re.I)
_ANIMAL = re.compile(r"\banimals?\b|\bIACUC\b|\bmice\b|\bmouse\b|\brats?\b|\brabbits?\b|\bpigs?\b|zebrafish|\bxenograft|"
                     r"laboratory\s+animal|\bin\s+vivo\b|veterinar", re.I)
_HUMAN = re.compile(r"\bhumans?\b|patients?|participants?|volunteers?|\bconsent|helsinki|\bIRB\b|review\s+board|\bclinical\b|"
                    r"medical\s+ethic|donors?|specimens?|tissue\s+(?:samples?|micro)|\bREC\b|\bIEC\b", re.I)
_ANIMAL_NUMBER = re.compile(r"IACUC|ANIMAL|LAEC|SYDW|(?:^|-)AE?UP?(?:-|$)", re.I)

# A supplier of tissue holds one approval for everything it sells; its customers cite it.
_COMPANY = re.compile(r"\b(?:Co\.?,?\s*Ltd|Ltd\b|Inc\b|LLC\b|GmbH|Corp(?:oration)?\b|Compan(?:y|ies)\b|"
                      r"Bio-?tech(?:nology|nologies)?\b|Biomax|BioSciences?\b)")
_SUPPLIED = re.compile(r"\b(?:purchased|bought|procured|commercial(?:ly)?|supplied|vendor|supplier|tissue\s+(?:micro)?arrays?|TMAs?)\b", re.I)
# Public resources made to be used in any number of studies: their approval says nothing about a paper.
_PUBLIC = re.compile(
    r"UK\s?Biobank|North\s?West\s+(?:Multi-?cent(?:re|er)|[-\s]*Haydock)|\d\d/NW/\d{4}|\bNHANES\b|National\s+Health\s+and\s+Nutrition|"
    r"\bNCHS\b|\bALSPAC\b|Framingham|\bTCGA\b|\bCHARLS\b|\bCLHLS\b|\bFinnGen\b|\bMIMIC\b|English\s+Longitudinal\s+Study|"
    r"National\s+(?:Health\s+Insurance|Inpatient)", re.I)
# A hospital's own tissue bank or registry: reuse is expected, within what the bank may collect.
_BANK = re.compile(r"bio-?bank|bio-?repository|(?:tissue|tumou?r|specimen|sample|blood)\s+bank|\b(?:cancer|disease|patient)\s+registry\b", re.I)

_TRIAL = re.compile(
    r"(?<![A-Za-z0-9])(NCT\s?\d{8}|ChiCTR[-\w]{6,20}|ISRCTN\s?\d{8}|CTRI/\d{4}/\d{2,3}/\d{6}|UMIN\d{9}|DRKS\d{8}|"
    r"ACTRN\d{14}|IRCT\d{10,}N\d+|jRCT\w?\d{9,10}|KCT\d{7}|EudraCT[\s:]*\d{4}-\d{6}-\d{2})(?![A-Za-z0-9])", re.I)
# the registration of this study, as against a trial that the text discusses
_OWN_TRIAL = re.compile(
    r"trial\s+registration|clinical\s+trial\s+(?:number|no)|registration\s+(?:number|no|id)|"
    r"\b(?:we|our|this|the\s+present|the\s+current)\b.{0,200}\bregist|(?:was|were|is|been)\s+(?:\w+ly\s+)?registered|"
    r"\bwe\s+(?:conducted|performed|carried\s+out|did|initiated)\b", re.I)
MAX_OWN_TRIALS = 2  # a paper naming more registrations than this is discussing trials
_OTHER_TRIAL = re.compile(r"\bet\s+al\b|\bongoing\b|\brecruiting\b|\bphase\s+[I1-4]+\b.{0,80}\b(?:is|are)\s+(?:under|being)|"
                          r"\btrials\b|previous(?:ly)?\b|reported\b", re.I)
_SURVEY = re.compile(r"\b(?:systematic\s+review|meta-analys[ie]s|scoping\s+review|narrative\s+review|a\s+review\b|pooled\s+analysis)", re.I)

_PLACE_WORD = re.compile(r"[^\W\d_][^\W\d_'-]{3,}")
# words that do not set an institution apart
_GENERIC_PLACE = frozenset("""
university universities universitaire universitaria universidad universita universitat college school faculty department division section unit
institute institut instituto institution institutional hospital hospitals hopital hopitaux clinic clinical center centre centro laboratory laboratories
medical medicine medicinal sciences science health healthcare research academy academic affiliated first second third fourth fifth sixth people peoples
national international state general central provincial municipal city province county district region road street avenue building
china japan france germany italy spain india iran turkey korea republic kingdom united states america canada australia brazil egypt pakistan
saudi arabia russia russian poland netherlands switzerland sweden denmark norway finland austria belgium portugal greece israel mexico
cancer oncology surgery surgical pathology biology biological biomedical chemistry pharmacy pharmacology pharmaceutical immunology
gastroenterology gastrointestinal urology neurology neurosurgery cardiology dermatology radiology orthopedics orthopaedics hematology
haematology gynecology obstetrics pediatrics nephrology hepatology endocrinology respiratory infectious diseases disease molecular
cellular genetics genomics biochemistry physiology microbiology bioengineering engineering technology key innovation ministry education
with from this that were was have been study approved approval committee committees ethics ethical board review protocol number informed
consent patients human animal animals experiments according accordance declaration helsinki written obtained participants tissue samples
company biotech biotechnology limited services service group tumor tumour translational precision life public
independent researcher consultant thoracic bone basic epidemiology infection family cardiovascular vascular metabolic applied special administrative area oblast prefecture centers centres
ward block floor drive lane suite room post office graduate undergraduate women womens woman children childrens
stomatology stomatological ophthalmology psychiatry nursing dental dentistry veterinary agricultural agriculture forestry
sector zone park campus main work works contributed equally present address
north south east west northern southern eastern western teaching authors author email corresponding https grid
""".split())


@dataclass(frozen=True)
class ApprovalRecord:
    """One number as one paper gives it."""

    key: str  # normalised, for comparing papers
    raw: str
    kind: str  # human | animal | trial
    sentence: str
    page: int | None = None
    source: str | None = None
    origin: str = ""  # "supplier", "public" (a resource) or "bank" when the sentence names one
    own: bool = False  # trial: given as the registration of this study


@dataclass(frozen=True)
class PaperApprovals:
    records: tuple[ApprovalRecord, ...]
    places: tuple[str, ...]  # distinguishing words of the institutions, most frequent first
    title: str
    abstract: str
    survey: bool = False  # a review of other studies: it cites their registrations


def number_key(raw: str) -> str:
    """One spelling for "2021-019", "2021.019" and "2021/019"."""
    text = normalize(raw).upper().strip(" .,:;*-_/()[]")
    return re.sub(r"[-/._\s()\[\]]+", "-", text).strip("-")


def distinctive(key: str) -> bool:
    """Whether a number is long enough to mean the same approval wherever it appears. Short ones
    ("2021-125") are given out by many committees, so the institution must agree as well."""
    plain = key.replace("-", "")
    letters = sum(c.isalpha() for c in plain)
    return len(plain) >= 11 or (letters >= 3 and len(plain) - letters >= 5)


def _sentences(text: str) -> Iterable[str]:
    start = 0
    for m in _NEXT_SENTENCE.finditer(text):
        if _ABBREVIATION.search(text[start:m.start()]):
            continue
        yield text[start:m.start() + 1]
        start = m.end()
    yield text[start:]


def _usable(token: str) -> bool:
    plain = [c for c in token if c.isalnum()]
    digits = sum(c.isdigit() for c in plain)
    return digits >= 3 and 5 <= len(plain) <= 40 and not _REJECT.match(token)


def _kind(sentence: str, start: int, token: str) -> str:
    """Human or animal work: what the words nearest before the number are about."""
    if _ANIMAL_NUMBER.search(token):
        return "animal"
    before = sentence[:start]
    animal = max((m.start() for m in _ANIMAL.finditer(before)), default=-1)
    human = max((m.start() for m in _HUMAN.finditer(before)), default=-1)
    if animal >= 0 and human > animal and re.match(r"IRB\b", before[human:], re.I):
        # "Animal Care and Use Committee (IRB number ...)": the label, not the subject
        human = max((m.start() for m in _HUMAN.finditer(before) if m.group(0).upper() != "IRB"), default=-1)
    if animal < 0 and human < 0:
        return "animal" if _ANIMAL.search(sentence) and not _HUMAN.search(sentence) else "human"
    return "animal" if animal > human else "human"


def _approval_numbers(sentence: str) -> Iterable[tuple[str, int]]:
    for m in _TOKEN.finditer(sentence):
        if m.group("y") or m.group("y2"):
            token = f"{m.group('y') or m.group('y2')}-{m.group('n') or m.group('n2')}"
        else:
            token = m.group("t")
        if not _usable(token) or _TRIAL.fullmatch(token):
            continue
        before, after = sentence[:m.start()], sentence[m.end():]
        near = before[-60:]
        if _UNIT_AFTER.match(after) or not _CUE.search(near):
            continue
        strong = _STRONG_CUE.search(near)
        if not _APPROVAL_WORDS.search(sentence) and (not strong or re.search(r"\bcat|\blot\b|certificate", near, re.I)):
            continue
        if _NOT_AN_APPROVAL.search(near) and not (strong and re.search(r"ethic|approv|IRB|IACUC", near, re.I)):
            continue
        if not strong:  # only a bracket, a comma or "under": the token itself must look like a reference
            mixed = any(c.isalpha() for c in token) and any(c.isdigit() for c in token)
            if not (re.search(r"[-/._]", token) or mixed) or sum(c.isdigit() for c in token) < 4:
                continue
        yield token, m.start()


# numbers of tissue suppliers' own committees, as their customers cite them
_SUPPLIER_NUMBER = re.compile(r"SHYJS-?CP-|SHXC20\d\d|YBM-0\d-0\d$|SHLLS-BA-")


def _origin(sentence: str, key: str = "") -> str:
    if _SUPPLIER_NUMBER.match(key):
        return "supplier"
    if re.search(r"(?:committee|board|IRB|ethic\w*)\b[^.;]{0,60}", sentence, re.I) and _COMPANY.search(sentence):
        committee = re.search(r"(?:committee|board)\s+(?:of|at|from)\s+(?:the\s+)?([^,;(]{3,80})", sentence, re.I)
        if (committee and _COMPANY.search(committee.group(1))) or _SUPPLIED.search(sentence) or re.search(
                r"(?:Company|Ltd\.?|Biotech\w*)\s*\W{0,3}(?:Medical\s+)?(?:Ethic|Institutional\s+Review)", sentence):
            return "supplier"
    return "public" if _PUBLIC.search(sentence) else "bank" if _BANK.search(sentence) else ""


def _place_words(text: str) -> list[str]:
    text = "".join(c for c in unicodedata.normalize("NFKD", normalize(text)) if not unicodedata.combining(c))
    return [w.lower() for w in _PLACE_WORD.findall(text) if w[0].isupper() and w.lower() not in _GENERIC_PLACE]


_INSTITUTION = re.compile(r"universit|hospital|h[oô]pita|institut|college|school|academy|cent(?:er|re)\b|clinic\b", re.I)
_NAMED_INSTITUTION = re.compile(r"universit|\buniv\b|hospital|h[oô]pita|institut|college|academy", re.I)
_UNIT = re.compile(r"department|\bdept\b|division|laborator|section\b|\bunit\b|faculty|school\s+of|program|service\b|group\b|"
                   r"key\s+lab|ministry|road\b|street\b|avenue|district\b", re.I)
_ADDRESS_NOISE = re.compile(r"https?://\S*?(?=[A-Z])|https?://\S+|grid\.[\w.]+\s?|\S+@\S+|\b(?:ROR|ISNI|GRID)\b|\d{4}\s\d{4}\s\d{4}\s\d{3}[\dX]")


def _places(doc: Document, sentences: list[str]) -> tuple[str, ...]:
    """Words that set the paper's institutions apart (names and towns), from the affiliations and
    from the committee's name."""
    counts: Counter[str] = Counter()
    affiliations = (doc.metadata or {}).get("affiliations") or [
        b.text for b in doc.blocks[:40] if b.section != "references" and (b.page or 1) <= 1
        and len(b.text) < 2500 and _INSTITUTION.search(b.text)]
    for text in affiliations[:40]:
        for part in re.split(r"[,;]", _ADDRESS_NOISE.sub(" ", text)):
            named = bool(_NAMED_INSTITUTION.search(part))
            if _UNIT.search(part) and not named:
                continue
            for word in dict.fromkeys(_place_words(part)):
                counts[word] += 1 if named or _INSTITUTION.search(part) else 2  # the town weighs more than a name
    committee = {w for s in sentences for m in re.finditer(r"(?:committee|board|IRB)\w*\s+(?:of|at|from|for)\s+([^;(]{3,120})", s, re.I)
                 for w in _place_words(m.group(1))}
    for word in committee:  # where a paper has several institutions, the one whose committee gave the number
        counts[word] = 3 * counts[word] if word in counts else 1
    return tuple(w for w, _ in counts.most_common(12))


def extract(doc: Document) -> PaperApprovals | None:
    """The approval and registration numbers a paper gives, or None when it gives none."""
    found: dict[tuple[str, str], ApprovalRecord] = {}
    title = normalize(doc.title or "")
    abstract = normalize(doc.abstract or "")
    survey = bool(_SURVEY.search(title)) or str((doc.metadata or {}).get("article_type") or "").startswith("review")
    for block in doc.blocks:
        if block.section == "references":
            continue
        text = _GLUED_LABEL.sub(r"\1. ", normalize(block.text))
        heading = normalize(block.source or "") if doc.format in ("jats", "docx") else ""
        for m in _TRIAL.finditer(text):
            around = text[max(0, m.start() - 160):m.end() + 60]
            key = number_key(m.group(1)).replace("NCT-", "NCT")
            lead = text[max(0, m.start() - 220):m.end()]
            own = (not survey and bool(_OWN_TRIAL.search(lead) or re.search(r"registration|registry", heading, re.I))
                   and not _OTHER_TRIAL.search(lead))
            old = found.get(("trial", key))
            if old is None or (own and not old.own):
                found["trial", key] = ApprovalRecord(key, m.group(1), "trial", around.strip(), block.page, block.source, own=own)
        in_ethics_section = bool(_CONTEXT.search(heading))
        if not in_ethics_section and not _CONTEXT.search(text):
            continue
        previous = False
        for sentence in _sentences(text):
            here = bool(_CONTEXT.search(sentence))
            # the number may be in the sentence after the one naming the committee
            if not (here or in_ethics_section or (previous and re.search(r"approv|protocol|reference|number", sentence, re.I))):
                previous = here
                continue
            previous = here
            for token, start in _approval_numbers(sentence):
                key = number_key(token)
                kind = _kind(sentence, start, token)
                lo = max(0, start - 260)
                quoted = ("…" if lo else "") + sentence[lo:start + len(token) + 80].strip()
                record = ApprovalRecord(key, token, kind, quoted, block.page, block.source, _origin(quoted, key))
                old = found.get(("ethics", key))
                if old is None or (record.origin and not old.origin):
                    found["ethics", key] = record
    if not found:
        return None
    if sum(r.own for r in found.values()) > MAX_OWN_TRIALS or sum(k == "trial" for k, _ in found) > 3 * MAX_OWN_TRIALS:
        found = {k: replace(r, own=False) for k, r in found.items()}
    records = tuple(found.values())[:MAX_NUMBERS]
    return PaperApprovals(records, _places(doc, [r.sentence for r in records if r.kind != "trial"]), title, abstract[:4000], survey)


# --- what the papers sharing a number are about ----------------------------------------------

def _any(*words: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(words) + r")", re.I)


SAMPLES = {
    "stool or gut": _any("stools?\\b", "f(?:a)?ec(?:al|es)\\b", "gut\\b", "intestinal\\s+(?:flora|microbio)"),
    "urine": _any("urin(?:e|ary)\\b"),
    "blood": _any("blood\\b", "serum\\b", "plasma\\b", "PBMC"),
    "saliva or mouth": _any("saliva", "oral\\s+(?:cavity|flora|microb|swab|fluid)", "dental\\s+plaque", "subgingival", "gingiv"),
    "airways": _any("sputum", "bronch", "nasopharyn", "respiratory\\s+(?:sample|tract|specimen)", "pharyn"),
    "vagina or cervix": _any("vagin", "cervi(?:x|cal\\s+s)"),
    "skin": _any("skin\\b", "cutaneous"),
    "breast milk": _any("breast\\s*milk", "human\\s+milk", "colostrum"),
    "cerebrospinal fluid": _any("cerebrospinal", "CSF\\b"),
    "semen": _any("semen\\b", "sperm"),
}
FIELDS = {
    "stomach and bowel": _any("gastric", "stomach", "colorectal", "colon\\b", "rectal", "gastrointestin", "oesophag", "esophag", "bowel", "crohn"),
    "liver and pancreas": _any("liver", "hepat", "pancrea", "biliary", "cholangio"),
    "lung": _any("lung", "pulmonary", "asthma", "tubercul"),
    "breast": _any("breast\\s+(?:cancer|tumou?r|carcin)"),
    "women's health": _any("ovarian", "cervical\\s+(?:cancer|carcin)", "endometri", "pregnan", "placent"),
    "kidney, bladder and prostate": _any("renal", "kidney", "bladder", "urothelial", "prostat"),
    "brain and nerves": _any("gliom", "glioblast", "brain", "alzheimer", "parkinson", "stroke\\b", "epilep", "depressi"),
    "blood": _any("leuk(?:a)?emi", "lymphom", "myelom", "an(?:a)?emia"),
    "bone and muscle": _any("osteo", "bone\\b", "sarcoma", "arthrit", "musc(?:le|ular)"),
    "heart and vessels": _any("cardi(?:ac|o)", "heart\\b", "coronary", "atheroscl", "hypertensi"),
    "hormones and weight": _any("diabet", "obes", "thyroid", "adrenal", "pituitary"),
    "skin": _any("melanoma", "psoria", "dermatit"),
    "head and neck": _any("head\\s+and\\s+neck", "nasopharyngeal\\s+carc", "oral\\s+(?:squamous|cancer)", "laryn"),
    "eye": _any("retin(?:a|al|opathy)\\b", "ocular", "glaucoma", "cataract", "myopi"),
}
PEOPLE = {
    "healthy volunteers": _any("healthy\\s+(?:volunteers?|subjects?|individuals?|adults?|donors?|wom[ae]n|m[ae]n|child|\\w+\\s+(?:individuals?|subjects?|wom[ae]n|m[ae]n))"),
    "patients": _any("patients?\\b"),
    "children": _any("child(?:ren)?\\b", "infants?\\b", "newborns?\\b", "p(?:a)?ediatric", "preterm"),
    "pregnant women": _any("pregnan"),
    "older adults": _any("elderly\\b", "older\\s+adults?", "geriatric"),
}
_COUNTRIES = """Afghanistan|Albania|Algeria|Angola|Argentina|Armenia|Australia|Austria|Azerbaijan|Bangladesh|Belgium|Benin|Bolivia|Botswana|
Brazil|Bulgaria|Burkina Faso|Burundi|Cambodia|Cameroon|Canada|Chad|Chile|China|Colombia|Congo|Costa Rica|Croatia|Cuba|Cyprus|Czech Republic|
Denmark|Ecuador|Egypt|Estonia|Ethiopia|Finland|France|Gabon|Gambia|Georgia|Germany|Ghana|Greece|Guatemala|Guinea|Haiti|Honduras|Hungary|
Iceland|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Ivory Coast|Japan|Jordan|Kazakhstan|Kenya|Kuwait|Laos|Latvia|Lebanon|Libya|Lithuania|
Madagascar|Malawi|Malaysia|Mali|Mauritania|Mexico|Mongolia|Morocco|Mozambique|Myanmar|Namibia|Nepal|Netherlands|New Zealand|Nicaragua|Niger|
Nigeria|Norway|Oman|Pakistan|Panama|Paraguay|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Rwanda|Saudi Arabia|Senegal|Serbia|
Sierra Leone|Singapore|Slovakia|Slovenia|Somalia|South Africa|South Korea|Spain|Sri Lanka|Sudan|Sweden|Switzerland|Syria|Taiwan|Tanzania|
Thailand|Togo|Tunisia|Turkey|Uganda|Ukraine|United Arab Emirates|United Kingdom|United States|Uruguay|Uzbekistan|Venezuela|Vietnam|Yemen|Zambia|Zimbabwe"""
_COUNTRY = re.compile(r"\b(" + re.sub(r"\s*\n\s*", "", _COUNTRIES).replace(" ", r"\s") + r")\b")
_DIMENSIONS = (("samples", SAMPLES, 3), ("fields", FIELDS, 4), ("people", PEOPLE, 3))
COUNTRIES_WIDE = 3


def scope(papers: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """What the papers (title, abstract) are about: for samples, fields, people and countries the
    number of papers naming each, and which of the four spread widely. A value counts once at
    least two papers, and one in twenty, name it."""
    texts = [f"{t}. {a}" for t, a in papers if t or a]
    floor = max(2, round(0.05 * len(texts)))
    out: dict[str, Any] = {"papers": len(texts), "wide": []}
    for name, vocabulary, enough in _DIMENSIONS:
        counts = {label: sum(bool(rx.search(t)) for t in texts) for label, rx in vocabulary.items()}
        kept = {k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v >= floor}
        out[name] = kept
        if len(kept) >= enough:
            out["wide"].append(name)
    countries: Counter[str] = Counter()
    for t in texts:
        countries.update(set(_COUNTRY.findall(t)))
    out["countries"] = {k: v for k, v in countries.most_common() if v >= 2}
    if len(out["countries"]) >= COUNTRIES_WIDE:
        out["wide"].append("countries")
    return out


_SCOPE_WORDS = {"samples": "sample types", "fields": "disease areas", "people": "groups of people", "countries": "countries"}


def describe_scope(found: dict[str, Any]) -> str:
    parts = []
    for name in ("samples", "countries", "people", "fields"):
        values = found.get(name) or {}
        if len(values) > 1:
            parts.append(f"{_SCOPE_WORDS[name]}: " + ", ".join(f"{k} ({v})" for k, v in list(values.items())[:8]))
    return "; ".join(parts)


# --- the collection --------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS approval_papers (
    sha256 TEXT PRIMARY KEY,
    work TEXT NOT NULL,
    places TEXT NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    survey INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS approval_numbers (
    sha256 TEXT NOT NULL,
    key TEXT NOT NULL,
    raw TEXT NOT NULL,
    kind TEXT NOT NULL,
    sentence TEXT NOT NULL,
    page INTEGER,
    source TEXT,
    origin TEXT NOT NULL DEFAULT '',
    own INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS approval_numbers_key ON approval_numbers(key);
CREATE INDEX IF NOT EXISTS approval_numbers_sha ON approval_numbers(sha256);
CREATE TABLE IF NOT EXISTS approval_lookups (
    key TEXT NOT NULL,
    place TEXT NOT NULL,
    data TEXT NOT NULL,
    fetched REAL NOT NULL,
    PRIMARY KEY (key, place)
);
CREATE TABLE IF NOT EXISTS approval_stale (
    sha256 TEXT PRIMARY KEY
);
"""


class ApprovalIndex:
    """The numbers given by the papers of a review collection."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(SCHEMA)

    def paper(self, sha256: str) -> PaperApprovals | None:
        row = self._db.execute("SELECT * FROM approval_papers WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            return None
        records = tuple(
            ApprovalRecord(r["key"], r["raw"], r["kind"], r["sentence"], r["page"], r["source"], r["origin"], bool(r["own"]))
            for r in self._db.execute("SELECT * FROM approval_numbers WHERE sha256 = ? ORDER BY rowid", (sha256,)))
        return PaperApprovals(records, tuple(row["places"].split()), row["title"], row["abstract"], bool(row["survey"]))

    def peers(self, sha256: str, record: ApprovalRecord) -> list[dict[str, Any]]:
        """Other works of the collection giving the same number, one entry per work. A short
        number also needs an institution in common."""
        mine = self._db.execute("SELECT work, places FROM approval_papers WHERE sha256 = ?", (sha256,)).fetchone()
        if mine is None:
            return []
        places = set(mine["places"].split())
        kinds = ("trial",) if record.kind == "trial" else ("human", "animal")
        rows = self._db.execute(
            "SELECT p.sha256, p.work, p.places, p.title, p.abstract, n.origin, n.own FROM approval_numbers n "
            f"JOIN approval_papers p ON p.sha256 = n.sha256 WHERE n.key = ? AND n.kind IN ({','.join('?' * len(kinds))}) "
            "AND p.work != ? ORDER BY p.sha256", (record.key, *kinds, mine["work"])).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            theirs = set(r["places"].split())
            if record.kind != "trial" and not distinctive(record.key) and not places & theirs:
                continue
            out.setdefault(r["work"], {"sha256": r["sha256"], "title": r["title"], "abstract": r["abstract"],
                                       "origin": r["origin"], "own": bool(r["own"]), "same_place": bool(places & theirs)})
        return list(out.values())

    def linked(self, sha256: str) -> set[str]:
        keys = [r["key"] for r in self._db.execute("SELECT DISTINCT key FROM approval_numbers WHERE sha256 = ?", (sha256,))]
        if not keys:
            return set()
        return {r["sha256"] for r in self._db.execute(
            f"SELECT DISTINCT sha256 FROM approval_numbers WHERE sha256 != ? AND key IN ({','.join('?' * len(keys))})",
            (sha256, *keys))}

    def mark_linked(self, sha256: str) -> None:
        """Note that the reports sharing a number with this paper have to be brought up to date. One
        number can be in hundreds of papers, so this is not done for each paper added."""
        self._db.executemany("INSERT OR IGNORE INTO approval_stale (sha256) VALUES (?)", [(s,) for s in self.linked(sha256)])

    def take_stale(self) -> list[str]:
        """Papers sharing a number with one added, changed or removed since their report was updated."""
        out = [r["sha256"] for r in self._db.execute("SELECT sha256 FROM approval_stale ORDER BY sha256")]
        self._db.execute("DELETE FROM approval_stale")
        return out

    def replace(self, sha256: str, work: str, paper: PaperApprovals | None) -> None:
        """Store a paper's numbers and note the papers whose findings may change."""
        self.mark_linked(sha256)
        self._db.execute("DELETE FROM approval_numbers WHERE sha256 = ?", (sha256,))
        self._db.execute("DELETE FROM approval_papers WHERE sha256 = ?", (sha256,))
        if paper is None:
            return
        self._db.execute("INSERT INTO approval_papers (sha256, work, places, title, abstract, survey) VALUES (?,?,?,?,?,?)",
                         (sha256, work, " ".join(paper.places), paper.title, paper.abstract, int(paper.survey)))
        self._db.executemany(
            "INSERT INTO approval_numbers (sha256, key, raw, kind, sentence, page, source, origin, own) VALUES (?,?,?,?,?,?,?,?,?)",
            [(sha256, r.key, r.raw, r.kind, r.sentence, r.page, r.source, r.origin, int(r.own)) for r in paper.records])
        self.mark_linked(sha256)

    # lookups

    @staticmethod
    def place_key(record: ApprovalRecord, places: tuple[str, ...]) -> str:
        return "" if record.kind == "trial" else places[0] if places else ""

    def lookup(self, record: ApprovalRecord, places: tuple[str, ...]) -> dict[str, Any] | None:
        row = self._db.execute("SELECT data FROM approval_lookups WHERE key = ? AND place = ?",
                               (record.key, self.place_key(record, places))).fetchone()
        return json.loads(row["data"]) if row else None

    def lookups(self, sha256: str) -> dict[str, dict[str, Any]]:
        paper = self.paper(sha256)
        found = {r.key: self.lookup(r, paper.places) for r in paper.records} if paper else {}
        return {k: v for k, v in found.items() if v}

    def save_lookup(self, record: ApprovalRecord, places: tuple[str, ...], data: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO approval_lookups (key, place, data, fetched) VALUES (?,?,?,?)",
                         (record.key, self.place_key(record, places), json.dumps(data, ensure_ascii=False), time.time()))

    def to_look_up(self) -> list[tuple[str, ApprovalRecord, PaperApprovals]]:
        """(sha256, number, paper) for every number without a recent lookup, once per number and
        institution: trial registrations, then approvals by how many works of the collection give
        them. Numbers for animal work and registrations of other studies are left out."""
        shared = {r["key"]: r["works"] for r in self.shared_numbers()}
        fresh = {(r["key"], r["place"]) for r in self._db.execute(
            "SELECT key, place FROM approval_lookups WHERE fetched > ?", (time.time() - LOOKUP_DAYS * 86400,))}
        out = []
        for row in self._db.execute("SELECT sha256 FROM approval_papers ORDER BY rowid").fetchall():
            paper = self.paper(row["sha256"])
            if paper is None:
                continue
            for record in paper.records:
                at = (record.key, self.place_key(record, paper.places))
                if at not in fresh and wants_lookup(record):
                    fresh.add(at)
                    out.append((row["sha256"], record, paper))
        out.sort(key=lambda item: (item[1].kind != "trial", -shared.get(item[1].key, 1)))
        return out

    def holders(self, key: str) -> list[str]:
        return [r["sha256"] for r in self._db.execute("SELECT DISTINCT sha256 FROM approval_numbers WHERE key = ?", (key,))]

    def shared_numbers(self) -> list[dict[str, Any]]:
        """Numbers given by more than one work, most used first."""
        rows = self._db.execute(
            "SELECT n.key, n.kind, count(DISTINCT p.work) AS works FROM approval_numbers n "
            "JOIN approval_papers p ON p.sha256 = n.sha256 GROUP BY n.key HAVING works > 1 ORDER BY works DESC, n.key").fetchall()
        return [dict(r) for r in rows]


_SHARED_BY_DESIGN = ("supplier", "public")


def wants_lookup(record: ApprovalRecord) -> bool:
    if record.kind == "trial":
        return record.own and record.key.startswith("NCT")
    return record.kind == "human" and record.origin not in _SHARED_BY_DESIGN


# --- findings --------------------------------------------------------------------------------

_LEGITIMATE = ("One approval can properly cover several papers: follow-up analyses, stored samples used within the approved "
               "scope, a cohort or a tissue bank. Compare the approval document with what this paper did: samples, people, "
               "country and dates.")


def _grade(papers: int, found: dict[str, Any], origin: str, enough: int) -> Strength | None:
    if papers < enough or origin in _SHARED_BY_DESIGN:
        return None
    wide = [w for w in found.get("wide", []) if w != "fields"]
    if origin == "bank" or not found.get("wide"):
        return Strength.INFO
    return Strength.MODERATE if papers >= MANY and wide else Strength.WEAK


def findings(paper: PaperApprovals | None, peers: dict[str, list[dict[str, Any]]],
             lookups: dict[str, dict[str, Any]], papers: dict[str, dict[str, Any]] | None = None) -> list[Finding]:
    """Findings for one paper from its numbers, the works of the collection sharing them
    (`peers`, by number) and what the lookups returned (`lookups`, by number)."""
    if paper is None:
        return []
    papers = papers or {}
    out: list[Finding] = []
    for record in paper.records:
        looked = lookups.get(record.key) or {}
        if record.kind == "trial":
            if not paper.survey and record.own and (f := _registry_finding(record, looked)):
                out.append(f)
            continue
        others = peers.get(record.key) or []
        origins = [record.origin, *(o.get("origin", "") for o in others)]
        # several hospitals citing one number of a company's committee: the supplier's approval
        origin = next((o for o in _SHARED_BY_DESIGN if o in origins), "public" if looked.get("resource") else record.origin)
        local = len(others) + 1
        local_scope = scope([(paper.title, paper.abstract), *((o["title"], o.get("abstract", "")) for o in others)])
        grade, count, where, seen = _grade(local, local_scope, origin, MIN_LOCAL), local, "of this collection", local_scope
        if record.kind == "animal":
            grade = Strength.INFO if grade else None
        total = int(looked.get("papers") or 0)
        wider = _grade(total, looked.get("scope") or {}, origin, MIN_LITERATURE) if record.kind == "human" else None
        if wider is not None and (grade is None or wider.rank >= grade.rank):
            grade, count, where, seen = wider, total, f"in Europe PMC with an author from {looked['place'].title()}", looked["scope"]
        if grade is None:
            continue
        spread = describe_scope(seen)
        read = int(looked.get("read") or 0) if seen is not local_scope else 0
        subject = f"The titles and abstracts of {read} of them name" if 0 < read < count else "These papers cover"
        examples = [{"sha256": o["sha256"], "id": (papers.get(o["sha256"]) or {}).get("id"), "title": o["title"]} for o in others[:20]]
        label = "Animal study approval" if record.kind == "animal" else "Ethics approval"
        note = " The text names a tissue bank or registry, whose samples many studies may use." if origin == "bank" else ""
        out.append(Finding(
            detector=NAME, category="approval_number_reuse", strength=grade,
            title=f"{label} {record.raw} is given by {count} papers {where}",
            evidence=record.sentence,
            location=Location(page=record.page, source=record.source, section="ethics statement"),
            explanation=(f"{subject} {spread}. " if spread else "") + _LEGITIMATE + note + (
                " The papers were counted by full-text search; a few may contain the same digits for another reason."
                if count == total and seen is not local_scope else ""),
            details={"number": record.raw, "key": record.key, "kind": record.kind, "origin": origin,
                     "local_papers": local, "literature_papers": total or None, "place": looked.get("place"),
                     "scope": seen, "papers_read": read or None, "search_url": looked.get("url"), "others": examples,
                     "examples": (looked.get("examples") or [])[:12]},
        ))
    return out


def _registry_finding(record: ApprovalRecord, looked: dict[str, Any]) -> Finding | None:
    status = looked.get("registry")
    if status not in ("missing", "different"):
        return None
    url = f"https://clinicaltrials.gov/study/{record.key}"
    if status == "missing":
        title = f"Trial registration {record.key} is not in ClinicalTrials.gov"
        explanation = "The registry has no record with this number. A typing error is the usual cause; check the number with the paper's other versions."
    else:
        title = f"Trial registration {record.key} is for a study on another subject"
        explanation = (f"The registry describes: {looked.get('title') or 'no title'} (conditions: "
                       f"{', '.join(looked.get('conditions') or []) or 'none given'}). None of its subject words appear in this "
                       "paper's title or abstract. The number may be mistyped, name an umbrella study, or use other terms for the same subject.")
    return Finding(
        detector=NAME, category="trial_registration_mismatch", strength=Strength.WEAK, title=title, evidence=record.sentence,
        location=Location(page=record.page, source=record.source, section="trial registration"), explanation=explanation,
        details={"number": record.key, "registry": status, "url": url, "registry_title": looked.get("title"),
                 "conditions": looked.get("conditions") or []},
    )
