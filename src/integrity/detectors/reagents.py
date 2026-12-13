# SPDX-License-Identifier: AGPL-3.0-or-later
"""Biomedical nucleotide reagent consistency checks (PCR primers, siRNA, shRNA).

Extracts explicit 18-35 nt nucleotide sequences in biomedical primer/siRNA/shRNA context
and checks offline for high-precision copy-paste and validity errors:
1. Identical sequence (or exact reverse complement) assigned to two different target labels.
2. Identical Forward and Reverse primers assigned to the same target.
3. Invalid nucleotide letters or long homopolymer runs (>= 10 identical bases) inside
   explicit 5'-...-3' oligonucleotide declarations.
"""
from __future__ import annotations

import re

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize, snippet

NAME = "reagents"
MAX_SEQUENCES_REPORTED = 40

_REAGENT_CONTEXT = re.compile(
    r"\b(?:primers?|RT[\-\s]?q?PCR|qRT[\-\s]?PCR|PCR|siRNAs?|shRNAs?|sgRNAs?|gRNAs?|"
    r"oligonucleotides?|oligos?|forward|reverse|sense|antisense|amplif\w+|"
    r"knockdown|transfect\w+|sequence[sd]?)\b",
    re.I,
)
# Explicit 5'-...-3' nucleotide string (allows spaces/hyphens inside formatting, 18-35 bases)
_PRIME_SEQ = re.compile(
    r"5\s*['′’]?\s*[-–]?\s*([ACGTUacgtu\s\-]{18,45}?)\s*[-–]?\s*3\s*['′’]"
)
# Explicit 5'-...-3' string containing an impossible letter (e.g. X, O, J, E, L) for typo detection
_BAD_PRIME_SEQ = re.compile(
    r"5\s*['′’]\s*[-–]\s*([A-Za-z]{18,35})\s*[-–]\s*3\s*['′’]"
)
# Bare nucleotide sequence of 18-35 uppercase A/C/G/T/U letters (used in tables / primer lines)
_BARE_SEQ = re.compile(r"(?<![A-Za-z0-9])([ACGTU]{18,35})(?![A-Za-z0-9])")

_DIRECTION = re.compile(r"\b(forward|fwd|reverse|rev|sense|antisense|shRNA|siRNA|sgRNA|gRNA)\b", re.I)
# Label preceding a primer: e.g. "GAPDH forward:", "TP53-F:", "Table: Bcl-2 | Forward | 5'-..."
_TARGET_LABEL = re.compile(
    r"(?:^|[|;,(\n])\s*([A-Za-z][A-Za-z0-9_\-]{1,18})"
    r"(?:\s*(?:[-–:/|]\s*)?(?:forward|fwd|reverse|rev|sense|antisense|F|R|shRNA|siRNA|sgRNA|primer))?\s*[:|,\-–]?\s*$",
    re.I,
)
_GENERIC_LABELS = frozenset({
    "forward", "fwd", "reverse", "rev", "sense", "antisense", "primer", "primers",
    "sequence", "sequences", "target", "gene", "genes", "name", "table", "strand",
    "shrna", "sirna", "sgrna", "grna", "oligo", "oligos", "control", "nc", "negative",
    "scramble", "scrambled", "for", "and", "the", "with", "from", "using", "were",
    "was", "are", "used", "listed", "below", "human", "mouse", "rat", "dna", "rna",
})
_COMP = str.maketrans("ACGTU", "TGCAA")
_VALID_BASES = frozenset("ACGTU")
# IUPAC degenerate bases (R, Y, S, W, K, M, B, D, H, V, N) are legal in degenerate primers;
# only truly impossible alphabet letters (E, F, I, J, L, O, P, Q, X, Z) are invalid!
_IMPOSSIBLE_BASES = frozenset("EFIJLOPQXZ")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _gc_pct(seq: str) -> float:
    if not seq:
        return 0.0
    return round(100.0 * sum(1 for c in seq if c in ("G", "C")) / len(seq), 1)


def _extract_label(prefix: str) -> tuple[str | None, str | None]:
    """Extract (target_label, direction) from text immediately before a nucleotide sequence."""
    window = prefix[-90:]
    dir_m = None
    for m in _DIRECTION.finditer(window):
        dir_m = m
    direction = dir_m.group(1).lower() if dir_m else None
    if direction in ("fwd",):
        direction = "forward"
    elif direction in ("rev",):
        direction = "reverse"

    # Try table cell splitting first (`Gene | Forward | 5'-... | Reverse | 5'-...`)
    if "|" in window:
        cells = [c.strip() for c in window.split("|") if c.strip()]
        for cell in reversed(cells[-5:]):
            if "5'" in cell or "3'" in cell or "5′" in cell or _BARE_SEQ.search(cell):
                continue
            tok = re.sub(r"[^A-Za-z0-9_\-]", "", cell.split()[0]) if cell.split() else ""
            if 2 <= len(tok) <= 18 and tok.lower() not in _GENERIC_LABELS and any(ch.isalpha() for ch in tok):
                return tok, direction

    # Otherwise inspect prefix before the direction word (if present) or sequence
    cut = window[: dir_m.start()] if dir_m else window
    m_lbl = _TARGET_LABEL.search(cut)
    if m_lbl:
        tok = m_lbl.group(1).strip("-_:")
        if 2 <= len(tok) <= 18 and tok.lower() not in _GENERIC_LABELS:
            return tok, direction
    return None, direction


def _canonical_target(label: str) -> str:
    """Normalize gene/target label for collision comparison (strip -F/-R/-s/-a/_fwd/_rev suffixes)."""
    s = re.sub(
        r"(?i)(?:[_\-\s]?(?:forward|fwd|reverse|rev|sense|antisense|f|r|1|2)|[_\-\s](?:s|a))$",
        "",
        label.strip(),
    )
    return (s or label.strip()).upper()


def detect(doc: Document, rules: Rules) -> list[Finding]:
    body_blocks = [(b, normalize(b.text)) for b in doc.blocks if b.section != "references"]
    if not body_blocks:
        return []
    if not any(_REAGENT_CONTEXT.search(text) for _, text in body_blocks):
        return []

    extracted: list[dict] = []
    invalid_hits: list[tuple[Location, str, str, str]] = []

    for block, text in body_blocks:
        has_local_ctx = bool(_REAGENT_CONTEXT.search(text)) or ("5'" in text and "3'" in text) or ("5′" in text and "3′" in text)
        if not has_local_ctx:
            continue
        loc = Location(page=block.page, bbox=block.bbox, source=block.source)

        # 1. Check explicit 5'-...-3' declarations for impossible letters
        for m in _BAD_PRIME_SEQ.finditer(text):
            raw_seq = m.group(1).upper()
            bad_chars = sorted(set(raw_seq) & _IMPOSSIBLE_BASES)
            if bad_chars and sum(1 for c in raw_seq if c in _VALID_BASES) >= len(raw_seq) * 0.7:
                invalid_hits.append((
                    loc,
                    f"invalid base letter(s) {', '.join(bad_chars)} in 5'-3' sequence",
                    raw_seq,
                    snippet(text, m.start(), m.end()),
                ))

        # 2. Extract valid 18-35 nt sequences (explicit 5'-3' first, then bare uppercase)
        used_spans: list[tuple[int, int]] = []
        for pat in (_PRIME_SEQ, _BARE_SEQ):
            for m in pat.finditer(text):
                if any(not (m.end() <= s or m.start() >= e) for s, e in used_spans):
                    continue
                seq = re.sub(r"[\s\-]", "", m.group(1)).upper()
                if not (18 <= len(seq) <= 35) or not set(seq).issubset(_VALID_BASES):
                    continue
                used_spans.append(m.span())
                # Homopolymer run >= 10 identical bases (e.g. AAAAAAAAAAAA)
                if re.search(r"([ACGTU])\1{9,}", seq):
                    if pat is _PRIME_SEQ:
                        invalid_hits.append((
                            loc,
                            "homopolymer run of >= 10 identical bases in 5'-3' sequence",
                            seq,
                            snippet(text, m.start(), m.end()),
                        ))
                    continue
                if len(set(seq)) < 3:
                    continue  # low-complexity repeat, skip
                label, direction = _extract_label(text[: m.start()])
                extracted.append({
                    "sequence": seq,
                    "dna": seq.replace("U", "T"),
                    "label": label,
                    "canon_label": _canonical_target(label) if label else None,
                    "direction": direction,
                    "gc_pct": _gc_pct(seq),
                    "location": loc,
                    "evidence": snippet(text, m.start(), m.end()),
                })

    findings: list[Finding] = []

    # Check A: Invalid 5'-3' nucleotide sequences
    if invalid_hits:
        loc, issue, seq, ev = invalid_hits[0]
        findings.append(Finding(
            detector=NAME,
            category="reagent_sequence_error",
            strength=Strength.STRONG if len(invalid_hits) >= 2 else Strength.MODERATE,
            title=f"Invalid nucleotide reagent sequence ({len(invalid_hits)} issue{'s' if len(invalid_hits) != 1 else ''}: {issue})",
            evidence="; ".join(h[3] for h in invalid_hits[:3]),
            location=loc,
            explanation="A 5'-to-3' oligonucleotide sequence contains non-nucleotide alphabet letters or a "
                        "non-functional homopolymer run, which may indicate transcription errors or unverified sequences.",
            details={"issues": [{"issue": h[1], "sequence": h[2], "location": h[0].to_dict()} for h in invalid_hits[:10]]},
        ))

    # Check B: Same sequence (or exact reverse complement) assigned to two different targets,
    #          OR identical sequence used as both Forward and Reverse primer for the same target.
    by_canonical_seq: dict[str, list[dict]] = {}
    for item in extracted:
        dna = item["dna"]
        rc = _revcomp(dna)
        key = min(dna, rc)
        by_canonical_seq.setdefault(key, []).append(item)

    target_collisions: list[dict] = []
    same_target_fr: list[dict] = []
    for _key, group in by_canonical_seq.items():
        if len(group) < 2:
            continue
        # Distinct target labels sharing exact sequence or reverse complement
        by_target: dict[str, dict] = {}
        for g in group:
            if g["canon_label"]:
                by_target.setdefault(g["canon_label"], g)
        if len(by_target) >= 2:
            labels = [v["label"] for v in by_target.values()]
            first = group[0]
            target_collisions.append({
                "sequence": first["sequence"],
                "targets": labels,
                "locations": [v["location"].to_dict() for v in by_target.values()],
                "evidence": first["evidence"],
            })
        # Same target having identical Forward and Reverse sequence
        for tgt in {g["canon_label"] for g in group if g["canon_label"]}:
            t_items = [g for g in group if g["canon_label"] == tgt]
            dirs = {g["direction"] for g in t_items if g["direction"] in ("forward", "reverse")}
            if dirs == {"forward", "reverse"} and len({g["dna"] for g in t_items if g["direction"] in ("forward", "reverse")}) == 1:
                same_target_fr.append({
                    "target": t_items[0]["label"],
                    "sequence": t_items[0]["sequence"],
                    "location": t_items[0]["location"].to_dict(),
                    "evidence": t_items[0]["evidence"],
                })

    if target_collisions:
        first_loc = Location.from_dict(target_collisions[0]["locations"][0])
        findings.append(Finding(
            detector=NAME,
            category="reagent_sequence_error",
            strength=Strength.STRONG if len(target_collisions) >= 2 else Strength.MODERATE,
            title=f"Identical nucleotide sequence assigned to different targets ({len(target_collisions)} collision{'s' if len(target_collisions) != 1 else ''})",
            evidence="; ".join(f"{' vs '.join(c['targets'][:3])}: {c['sequence']}" for c in target_collisions[:3]),
            location=first_loc,
            explanation="The exact same 18–35 nt primer or RNAi sequence (or its reverse complement) is listed "
                        "under two different gene/target names. Verify the reagent table against NCBI BLAST.",
            details={
                "collisions": target_collisions[:10],
                "sequences_extracted": len(extracted),
            },
        ))

    if same_target_fr:
        first_loc = Location.from_dict(same_target_fr[0]["location"])
        findings.append(Finding(
            detector=NAME,
            category="reagent_sequence_error",
            strength=Strength.MODERATE,
            title=f"Identical Forward and Reverse primer sequence listed for '{same_target_fr[0]['target']}'",
            evidence="; ".join(f"{c['target']}: {c['sequence']}" for c in same_target_fr[:3]),
            location=first_loc,
            explanation="The Forward and Reverse PCR primers for the same gene are identical, which cannot "
                        "amplify a double-stranded amplicon.",
            details={"same_target_fr": same_target_fr[:10], "sequences_extracted": len(extracted)},
        ))

    return findings
