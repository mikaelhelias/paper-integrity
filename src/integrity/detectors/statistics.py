# SPDX-License-Identifier: AGPL-3.0-or-later
"""Statistical and numerical consistency checks (offline, stdlib math only).

Checks four objective numerical consistency classes:
1. `statcheck`-style test-statistic verification (t, F, r, chi-square, z vs reported p-value),
   accounting for rounding intervals, one-tailed tests, and multiple-comparison adjustments.
2. GRIM (Granularity-Related Inconsistency of Means) for small-N integer/Likert scales.
3. Explicit `k/N (P%)` proportion arithmetic mismatches.
4. Copy-pasted multi-column decimal numeric rows repeated across distinct tables or sections.
"""
from __future__ import annotations

import math
import re

from ..model import Block, Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize, snippet

NAME = "statistics"
MAX_FINDINGS = 20

# --- Exact tail probabilities (pure Python stdlib math) -------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _reg_upper_gamma(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x)."""
    if x <= 0.0:
        return 1.0
    eps = 3.0e-12
    fpmin = 1.0e-300
    gln = math.lgamma(a)
    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P
        ap = a
        total = s = 1.0 / a
        for _ in range(300):
            ap += 1.0
            s *= x / ap
            total += s
            if abs(s) < abs(total) * eps:
                break
        p = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p))
    # Continued fraction for Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q))


def z_pvalue(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def t_pvalue(t: float, df: float) -> float:
    if df <= 0.0:
        return math.nan
    x = df / (df + t * t)
    return max(0.0, min(1.0, _reg_inc_beta(0.5 * df, 0.5, x)))


def f_pvalue(f: float, df1: float, df2: float) -> float:
    if df1 <= 0.0 or df2 <= 0.0 or f < 0.0:
        return math.nan
    if f == 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f)
    return max(0.0, min(1.0, _reg_inc_beta(0.5 * df2, 0.5 * df1, x)))


def r_pvalue(r: float, df: float) -> float:
    if df <= 0.0 or abs(r) > 1.0:
        return math.nan
    if abs(r) == 1.0:
        return 0.0
    t = abs(r) * math.sqrt(df / (1.0 - r * r))
    return t_pvalue(t, df)


def chi2_pvalue(x2: float, df: float) -> float:
    if df <= 0.0 or x2 < 0.0:
        return math.nan
    return _reg_upper_gamma(0.5 * df, 0.5 * x2)


# --- Patterns -------------------------------------------------------------------------------

_NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_P_CLAUSE = rf"[,;]\s*p\s*([=<>≤≥])\s*({_NUM})"

_T_STAT = re.compile(rf"(?<![A-Za-z])t\s*\(\s*({_NUM})\s*\)\s*=\s*({_NUM})\s*{_P_CLAUSE}", re.I)
_F_STAT = re.compile(rf"(?<![A-Za-z])F\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*\)\s*=\s*({_NUM})\s*{_P_CLAUSE}")
_R_STAT = re.compile(rf"(?<![A-Za-z])r\s*\(\s*({_NUM})\s*\)\s*=\s*({_NUM})\s*{_P_CLAUSE}")
_CHI2_STAT = re.compile(
    rf"(?<![A-Za-z])(?:χ2|χ²|chi[\-\s]?2|chi[\-\s]?square|X2|X²)\s*"
    rf"\(\s*(?:df\s*=\s*)?({_NUM})(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*({_NUM})\s*{_P_CLAUSE}",
    re.I,
)
_Z_STAT = re.compile(rf"(?<![A-Za-z])[Zz]\s*=\s*({_NUM})\s*{_P_CLAUSE}")

_ONE_TAILED = re.compile(r"\b(?:one[\-\s]?tailed|one[\-\s]?sided|directional\s+test)\b", re.I)
_ADJUSTED_P = re.compile(
    r"\b(?:bonferroni|holm|sidak|šidák|benjamini|hochberg|tukey|scheffe|scheffé|dunnett|"
    r"fdr|false\s+discovery|adjusted\s+p|p[\-\s_]?adj|corrected\s+p|multiple[\-\s]?comparison)\b",
    re.I,
)

# GRIM: only when explicit integer/Likert/score scale context is present
_GRIM_CONTEXT = re.compile(
    r"\b(?:likert|[\-\s]point\s+scale|rating\s+scale|questionnaire|score\s+of|scores?\s+ranged|"
    r"item\s+scale|integer\s+scale|count\s+of)\b",
    re.I,
)
_GRIM_PAIR = re.compile(
    r"\b(?:M|mean)\s*=\s*(\d+\.\d{2})\b[^.;\n]{0,60}?\b[Nn]\s*=\s*(\d{1,2})\b"
    r"|\b[Nn]\s*=\s*(\d{1,2})\b[^.;\n]{0,60}?\b(?:M|mean)\s*=\s*(\d+\.\d{2})\b"
)

# Explicit k/N (P%) proportions
_RATIO_PCT = re.compile(r"(?<![\d./-])(\d{1,5})\s*/\s*(\d{1,5})\s*\(\s*(\d{1,3}(?:\.\d+)?)\s*%\s*\)")
_TRIAL_CODE_PREFIX = re.compile(
    r"(?:^|[\s(,;])(?:phase|stage|grade|protocol|study|trial)\s+$",
    re.I,
)
_ACRONYM_PREFIX = re.compile(r"(?:^|[\s(,;])[A-Z]{2,}(?:-[A-Z0-9]+)+\s+$")

# Decimal numbers for duplicated-table-row check
_DECIMAL_TOKEN = re.compile(r"(?<![A-Za-z0-9.])[-+]?\d+\.\d+(?![A-Za-z0-9.])")
_P_THRESHOLD = re.compile(r"(?<![A-Za-z])[pq]\s*[<>=≤≥]\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)", re.I)


def _sig_digits(token: str) -> int:
    """Count significant digits in a decimal token ('0.05' -> 1, '0.10' -> 1, '12.34' -> 4, '0.892' -> 3)."""
    digits = token.lstrip("+-").replace(".", "").strip("0")
    return len(digits)


def _is_progression(sorted_vals: list[float]) -> bool:
    """True when >= 3 sorted unique numbers form an arithmetic or geometric progression (plot ticks / p-value ladders)."""
    if len(sorted_vals) < 3:
        return True
    # Arithmetic progression (e.g. 0.0, 0.05, 0.10 or 0.0, 0.1, 0.2)
    diffs = [sorted_vals[i + 1] - sorted_vals[i] for i in range(len(sorted_vals) - 1)]
    if diffs[0] > 0 and all(abs(d - diffs[0]) <= 1e-6 * max(1.0, abs(diffs[0])) for d in diffs):
        return True
    # Geometric progression (e.g. 0.0001, 0.001, 0.01, 0.1)
    if all(v > 0 for v in sorted_vals):
        ratios = [sorted_vals[i + 1] / sorted_vals[i] for i in range(len(sorted_vals) - 1)]
        if all(abs(r - ratios[0]) <= 1e-4 * max(1.0, ratios[0]) for r in ratios):
            return True
    return False


def extract_numeric_row(text: str) -> tuple[str, ...] | None:
    """Extract a canonical sequence of >= 4 non-trivial measured decimal values, filtering out
    p-value significance legends (`0.05, 0.01, 0.001, 0.0001`) and plot axis ticks (`0.2, 0.1, 0.0, 0.1, 0.2`)."""
    cleaned = _P_THRESHOLD.sub(" ", text)
    nums = _DECIMAL_TOKEN.findall(cleaned)
    if len(nums) < 4:
        return None
    uniq = sorted({float(x) for x in nums})
    if len(uniq) < 3 or _is_progression(uniq):
        return None
    if sum(1 for tok in nums if _sig_digits(tok) >= 2) < 3:
        return None
    return tuple(nums[:8])


def _decimals(num_str: str) -> int:
    return len(num_str.split(".", 1)[1]) if "." in num_str else 0


def _p_interval(kind: str, val: float, val_str: str, df1: float, df2: float | None = None) -> tuple[float, float]:
    """(p_min, p_max) over the rounding interval [val - eps, val + eps]."""
    eps = 0.5 * (10.0 ** (-_decimals(val_str)))
    lo_v, hi_v = val - eps, val + eps
    if kind == "t":
        vals = [t_pvalue(lo_v, df1), t_pvalue(hi_v, df1)]
        if lo_v <= 0.0 <= hi_v:
            vals.append(1.0)
    elif kind == "z":
        vals = [z_pvalue(lo_v), z_pvalue(hi_v)]
        if lo_v <= 0.0 <= hi_v:
            vals.append(1.0)
    elif kind == "F":
        vals = [f_pvalue(max(0.0, lo_v), df1, df2 or 1.0), f_pvalue(max(0.0, hi_v), df1, df2 or 1.0)]
    elif kind == "r":
        vals = [r_pvalue(max(-1.0, min(1.0, lo_v)), df1), r_pvalue(max(-1.0, min(1.0, hi_v)), df1)]
        if lo_v <= 0.0 <= hi_v:
            vals.append(1.0)
    else:  # chi2
        vals = [chi2_pvalue(max(0.0, lo_v), df1), chi2_pvalue(max(0.0, hi_v), df1)]
    return min(vals), max(vals)


def _check_stat(block: Block, text: str, kind: str, span: tuple[int, int],
                val_str: str, op: str, p_str: str, df1: float, df2: float | None,
                one_tailed: bool, adjusted: bool) -> Finding | None:
    try:
        val = float(val_str)
        p_rep = float(p_str)
    except ValueError:
        return None

    loc = Location(page=block.page, bbox=block.bbox, source=block.source)
    ev = snippet(text, span[0], span[1])

    # 1. Gross mathematical impossibilities
    impossible = None
    if p_rep < 0.0 or p_rep > 1.0:
        impossible = f"reported p = {p_str} is outside [0, 1]"
    elif kind == "r" and abs(val) > 1.0:
        impossible = f"reported correlation r = {val_str} has |r| > 1"
    elif kind in ("F", "chi2") and val < 0.0:
        impossible = f"reported {kind} = {val_str} cannot be negative"
    elif kind != "z" and (df1 <= 0.0 or (df2 is not None and df2 <= 0.0)):
        impossible = "degrees of freedom must be positive"
    if impossible:
        return Finding(
            detector=NAME, category="statistical_inconsistency", strength=Strength.STRONG,
            title=f"Mathematically impossible statistic ({impossible})",
            location=loc, evidence=ev,
            details={"kind": kind, "value": val, "reported_p": p_rep, "issue": impossible},
        )

    p_lo, p_hi = _p_interval(kind, val, val_str, df1, df2)
    if math.isnan(p_lo) or math.isnan(p_hi):
        return None
    p_mid = 0.5 * (p_lo + p_hi)
    p_eps = 0.5 * (10.0 ** (-_decimals(p_str))) + 0.002  # rounding + small numerical tolerance

    # Candidate valid intervals: two-tailed, and also one-tailed for t/z/r if one-tailed context
    intervals = [(p_lo, p_hi)]
    if kind in ("t", "z", "r"):
        intervals.append((p_lo * 0.5, p_hi * 0.5)) if one_tailed else None

    def consistent_with(lo: float, hi: float) -> bool:
        if op == "=":
            if adjusted and p_rep > hi:
                return True  # multiple-comparison adjustment raises p
            return lo - p_eps <= p_rep <= hi + p_eps
        if op in ("<", "≤"):
            return lo <= p_rep + p_eps
        if op in (">", "≥"):
            if adjusted and p_rep >= hi:
                return True
            return hi >= p_rep - p_eps
        return True

    if any(consistent_with(lo, hi) for lo, hi in intervals):
        return None

    # Check if one-tailed would make it consistent even when not explicitly labeled one-tailed
    one_tail_ok = kind in ("t", "z", "r") and consistent_with(p_lo * 0.5, p_hi * 0.5)
    if one_tail_ok:
        return None  # avoid false positives on unlabelled one-tailed tests

    # Determine severity: gross decision flip (claims p < 0.05 when exact p > 0.05) vs general mismatch
    claims_sig = (op in ("<", "≤") and p_rep <= 0.05) or (op == "=" and p_rep < 0.05)
    actual_nonsig = p_lo > 0.055
    claims_nonsig = (op in (">", "≥") and p_rep >= 0.05) or (op == "=" and p_rep >= 0.05)
    actual_sig = p_hi < 0.045

    if claims_sig and p_lo >= 0.10:
        strength = Strength.STRONG
        kind_desc = "gross decision inconsistency (reported significant, computed p >= 0.10)"
    elif claims_sig and actual_nonsig:
        strength = Strength.MODERATE
        kind_desc = "decision inconsistency (reported p < 0.05, computed p > 0.05)"
    elif claims_nonsig and actual_sig and not adjusted:
        strength = Strength.MODERATE
        kind_desc = "decision inconsistency (reported non-significant, computed p < 0.05)"
    elif op == "=" and abs(p_mid - p_rep) >= 0.05 and not (adjusted and p_rep > p_hi):
        strength = Strength.MODERATE
        kind_desc = "reported p-value differs substantially from test statistic"
    else:
        return None  # minor discrepancy (e.g. p = 0.004 vs 0.008) — skip to keep signal high

    return Finding(
        detector=NAME, category="statistical_inconsistency", strength=strength,
        title=f"Statistical inconsistency: {kind_desc} (reported p {op} {p_str}, computed p ≈ {p_mid:.4f})",
        location=loc, evidence=ev,
        details={
            "kind": kind, "value": val, "df1": df1, "df2": df2,
            "operator": op, "reported_p": p_rep, "computed_p": round(p_mid, 6),
        },
    )


def _grim_possible(mean_val: float, n: int) -> bool:
    """Whether `mean_val` (2 decimals) can equal round(k / n, 2) for some integer k."""
    if n <= 0:
        return True
    center = round(mean_val * n)
    for k in (center - 1, center, center + 1):
        exact = k / n
        # Accept both half-to-even (Python round) and half-up rounding
        if abs(exact - mean_val) <= 0.005000001:
            return True
    return False


def _detect_statcheck(blocks: list[tuple[Block, str]]) -> list[Finding]:
    out: list[Finding] = []
    for block, text in blocks:
        one_tailed = bool(_ONE_TAILED.search(text))
        adjusted = bool(_ADJUSTED_P.search(text))
        for m in _T_STAT.finditer(text):
            f = _check_stat(block, text, "t", m.span(), m.group(2), m.group(3), m.group(4),
                            float(m.group(1)), None, one_tailed, adjusted)
            if f:
                out.append(f)
        for m in _F_STAT.finditer(text):
            f = _check_stat(block, text, "F", m.span(), m.group(3), m.group(4), m.group(5),
                            float(m.group(1)), float(m.group(2)), False, adjusted)
            if f:
                out.append(f)
        for m in _R_STAT.finditer(text):
            f = _check_stat(block, text, "r", m.span(), m.group(2), m.group(3), m.group(4),
                            float(m.group(1)), None, one_tailed, adjusted)
            if f:
                out.append(f)
        for m in _CHI2_STAT.finditer(text):
            f = _check_stat(block, text, "chi2", m.span(), m.group(2), m.group(3), m.group(4),
                            float(m.group(1)), None, False, adjusted)
            if f:
                out.append(f)
        for m in _Z_STAT.finditer(text):
            f = _check_stat(block, text, "z", m.span(), m.group(1), m.group(2), m.group(3),
                            1.0, None, one_tailed, adjusted)
            if f:
                out.append(f)
    return out


def _detect_grim(blocks: list[tuple[Block, str]]) -> list[Finding]:
    hits: list[tuple[Block, str, tuple[int, int], str, int]] = []
    for block, text in blocks:
        if not _GRIM_CONTEXT.search(text):
            continue
        for m in _GRIM_PAIR.finditer(text):
            mean_s = m.group(1) or m.group(4)
            n_s = m.group(2) or m.group(3)
            n = int(n_s)
            if not (5 <= n <= 99):
                continue
            mean_v = float(mean_s)
            if not _grim_possible(mean_v, n):
                hits.append((block, text, m.span(), mean_s, n))
    if not hits:
        return []
    strength = Strength.STRONG if len(hits) >= 2 else Strength.MODERATE
    out: list[Finding] = []
    for block, text, span, mean_s, n in hits[:5]:
        out.append(
            Finding(
                detector=NAME, category="numerical_inconsistency", strength=strength,
                title=f"GRIM inconsistency: mean {mean_s} is not possible for integer scale with N = {n}",
                location=Location(page=block.page, bbox=block.bbox, source=block.source),
                evidence=snippet(text, span[0], span[1]),
                details={"check": "grim", "mean": float(mean_s), "n": n},
            )
        )
    return out


def _detect_ratio_percentages(blocks: list[tuple[Block, str]]) -> list[Finding]:
    hits: list[tuple[Block, str, tuple[int, int], int, int, float, float]] = []
    for block, text in blocks:
        for m in _RATIO_PCT.finditer(text):
            k_str, n_str = m.group(1), m.group(2)
            # Zero-padded tokens (e.g. '01/2010', '03/2021') are trial codes or dates, not counts
            if (len(k_str) > 1 and k_str.startswith("0")) or (len(n_str) > 1 and n_str.startswith("0")):
                continue
            k, n = int(k_str), int(n_str)
            p_str = m.group(3)
            pct = float(p_str)
            if n < 5 or k < 0:
                continue
            # Calendar month/year or day/year codes (e.g. '1/2010 (100%)', '12/2023 (100%)')
            if 1900 <= n <= 2099 and 1 <= k <= 31:
                continue
            prefix = text[max(0, m.start() - 32) : m.start()]
            if _ACRONYM_PREFIX.search(prefix) or _TRIAL_CODE_PREFIX.search(prefix):
                continue
            if k > n and pct <= 100.0:
                hits.append((block, text, m.span(), k, n, pct, 100.0 * k / n))
                continue
            if k > n:
                continue
            expected = 100.0 * k / n
            tol = max(2.0, 0.5 * (10.0 ** (-_decimals(p_str))) + 0.5)
            if abs(pct - expected) > tol:
                hits.append((block, text, m.span(), k, n, pct, expected))
    if not hits:
        return []
    strength = Strength.STRONG if len(hits) >= 2 else Strength.MODERATE
    return [
        Finding(
            detector=NAME, category="numerical_inconsistency", strength=strength,
            title=f"Percentage mismatch: {k}/{n} is {expected:.1f}%, reported as {pct:g}%",
            location=Location(page=block.page, bbox=block.bbox, source=block.source),
            evidence=snippet(text, span[0], span[1]),
            details={"check": "ratio_percentage", "numerator": k, "denominator": n,
                     "reported_pct": pct, "expected_pct": round(expected, 2)},
        )
        for block, text, span, k, n, pct, expected in hits[:5]
    ]


def _detect_duplicate_table_rows(blocks: list[tuple[Block, str]]) -> list[Finding]:
    """Flag identical rows of >= 4 non-trivial decimal numbers repeated across separate tables/sections."""
    seen: dict[tuple[str, ...], tuple[int, Block, str]] = {}
    out: list[Finding] = []
    reported: set[tuple[str, ...]] = set()
    for idx, (block, text) in enumerate(blocks):
        sig = extract_numeric_row(text)
        if sig is None:
            continue
        if sig in seen:
            prev_idx, prev_block, _prev_text = seen[sig]
            # Must be in a different table or separated by >= 3 blocks
            same_table = (
                block.source and prev_block.source
                and block.source.startswith("table ") and prev_block.source.startswith("table ")
                and block.source.split(",", 1)[0] == prev_block.source.split(",", 1)[0]
            )
            if not same_table and (idx - prev_idx >= 3 or (block.source and prev_block.source and block.source.split(",", 1)[0] != prev_block.source.split(",", 1)[0])):
                if sig not in reported:
                    reported.add(sig)
                    first_loc = Location(page=prev_block.page, bbox=prev_block.bbox, source=prev_block.source)
                    second_loc = Location(page=block.page, bbox=block.bbox, source=block.source)
                    out.append(
                        Finding(
                            detector=NAME, category="numerical_inconsistency", strength=Strength.MODERATE,
                            title=f"Identical numeric row ({len(sig)} decimal values) repeated in multiple places",
                            location=second_loc,
                            evidence=f"{first_loc.describe()} and {second_loc.describe()}: {', '.join(sig)}",
                            details={"check": "duplicate_numeric_row", "values": list(sig),
                                     "first": first_loc.to_dict(), "second": second_loc.to_dict()},
                        )
                    )
        else:
            seen[sig] = (idx, block, text)
    return out[:5]


def detect(doc: Document, rules: Rules) -> list[Finding]:
    body_blocks = [(b, normalize(b.text)) for b in doc.blocks if b.section != "references"]
    if not body_blocks:
        return []
    findings: list[Finding] = []
    findings.extend(_detect_statcheck(body_blocks))
    findings.extend(_detect_grim(body_blocks))
    findings.extend(_detect_ratio_percentages(body_blocks))
    findings.extend(_detect_duplicate_table_rows(body_blocks))
    findings.sort(key=lambda f: -f.strength.rank)
    return findings[:MAX_FINDINGS]
