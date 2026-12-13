# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-contained offline HTML verification casebook (`REPORT.html`).

Zero external dependencies (pure HTML, CSS, vanilla JS). Features:
- Two-column desktop layout with collapsible Case Navigator Sidebar + Single-Case Focus Mode
- Unmistakable per-case dark header banners and generous card separation
- Clean human-centric Confirmed Issue filters (exact paper counts) + separate Automated Signals bar
- Side-by-side Plate ↔ Exact Referenced Figure Legend pairing with color-coded [A] (red) / [B] (blue) tags
  matching the red & blue boxes on each comparison plate, with auto-bolded subpanel labels
- Hover magnifying loupe (2.5×/4×/6×) + fullscreen pan/zoom inspection lightbox
- Scannable finding blocks with highlighted AI passages, chatbot placeholders, primer sequences, and cell-line chips
"""
from __future__ import annotations

import html
import json
import re
from typing import Any

# Primary confirmed-issue filter groups (exact matching paper count per pill)
_PRIMARY_GROUPS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    # (group_id, display_label, member_categories, is_visual)
    ("image_duplication", "Image Duplication", ("image_duplication",), True),
    ("cross_paper_image", "Cross-Paper Image Reuse", ("image_reuse_across_papers",), True),
    (
        "background_edit",
        "Blot Splice / Edit",
        ("background_edit", "blot_background_painted", "blot_background_cloned", "blot_background_reuse"),
        True,
    ),
    ("cell_lines", "Misidentified Cell Lines", ("misidentified_cell_line",), False),
    ("reagent_error", "Primer / Reagent Errors", ("reagent_sequence_error",), False),
    (
        "num_stat",
        "Numerical & Statistical",
        ("numerical_inconsistency", "statistical_inconsistency", "prng_generated_data"),
        False,
    ),
    ("chatbot_leftover", "AI / Chatbot Leftovers", ("leftover_chatbot_text", "chatbot_leftover"), False),
    ("value_reuse", "Results of Other Papers", ("values_reused_across_papers",), False),
    ("study_approval", "Approval & Trial Numbers", ("approval_number_reuse", "trial_registration_mismatch"), False),
    ("pubpeer_paper", "Active PubPeer", ("pubpeer_comment_on_paper",), False),
)

# Secondary corroborating automated signals (kept cleanly separate from confirmed issues)
_CORROBORATING_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("ai_prose", "LLM-Style Prose", ("ai_text",)),
    (
        "ref_issues",
        "Reference Issues",
        (
            "reference_retracted",
            "reference_expression_of_concern",
            "reference_mismatch",
            "reference_identifier_error",
            "reference_not_found",
            "reference_citation_concentration",
        ),
    ),
    ("pubpeer_refs", "PubPeer on Refs", ("pubpeer_comment_on_reference",)),
    ("hidden_adv", "Hidden / Prompt Text", ("hidden_text", "visible_instruction", "prompt_injection")),
    ("text_reuse", "Text Reuse", ("text_reuse", "text_reuse_across_papers", "tortured_phrase")),
)

_CAT_TO_PRIMARY: dict[str, str] = {cat: gid for gid, _, cats, _ in _PRIMARY_GROUPS for cat in cats}
_CAT_TO_CORR: dict[str, str] = {cat: gid for gid, _, cats in _CORROBORATING_GROUPS for cat in cats}

_CAT_HUMAN: dict[str, str] = {
    "image_duplication": "Within-Paper Image Duplication",
    "image_reuse_across_papers": "Cross-Paper Image Reuse",
    "background_edit": "Unmarked Blot Splice / Background Edit",
    "blot_background_painted": "Painted Blot Background",
    "blot_background_cloned": "Cloned Blot Background",
    "blot_background_reuse": "Reused Blot Background",
    "misidentified_cell_line": "ICLAC Misidentified Cell Line",
    "reagent_sequence_error": "Primer / Probe Sequence Error",
    "numerical_inconsistency": "Numerical Inconsistency",
    "statistical_inconsistency": "Statistical p-Value Mismatch",
    "prng_generated_data": "PRNG-Generated Data",
    "leftover_chatbot_text": "AI / Chatbot Leftover Text",
    "chatbot_leftover": "AI / Chatbot Leftover Text",
    "pubpeer_comment_on_paper": "Active PubPeer Thread on Paper",
    "publication_notice": "Retraction / Correction Notice",
    "approval_number_reuse": "Reused Ethics Approval Number",
    "values_reused_across_papers": "Measured Values of Another Paper",
    "trial_registration_mismatch": "Trial Registration Mismatch",
    "pubpeer_comment_on_reference": "Cited Reference Discussed on PubPeer",
    "ai_text": "LLM-Style Prose (Automated Signal)",
    "reference_not_found": "Unverified Reference",
    "reference_identifier_error": "Broken Reference Identifier",
    "reference_mismatch": "Reference DOI / Title Mismatch",
    "reference_retracted": "Retracted Cited Reference",
    "reference_expression_of_concern": "Cited Reference w/ Expression of Concern",
    "hidden_text": "Hidden Text Layer",
    "visible_instruction": "Visible Prompt Instruction",
}

_FIG_NUM_RE = re.compile(r"\b(?:fig(?:ure)?\.?)\s*(s?\d+)\b", re.I)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _clean_title(val: Any) -> str:
    s = html.unescape("" if val is None else str(val))
    s = re.sub(r"</?(?:italic|bold|sup|sub|i|b|em|strong)\b[^>]*>", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def _finding_group(cat: str) -> str:
    return _CAT_TO_PRIMARY.get(cat) or _CAT_TO_CORR.get(cat) or cat or "other"


def _norm_fig_key(raw: str | None) -> str:
    if scheme := re.match(r"\s*scheme\s*(\d+)\b", str(raw or ""), re.I):
        return f"scheme {scheme.group(1)}"
    m = _FIG_NUM_RE.search(str(raw or ""))
    return f"fig {m.group(1).lower()}" if m else ""


def _symmetry_symbol(tf: str) -> str:
    t = (tf or "").lower()
    if "mirror" in t and "180" in t or "upside down" in t or "vertical flip" in t:
        return "⇅ Vertical Flip"
    if "mirror" in t and ("90" in t or "270" in t):
        deg = "90°" if "90" in t else "270°"
        return f"⇄↻ Mirror + {deg}"
    if "mirror" in t:
        return "⇄ Horizontal Mirror"
    if "rotated 180" in t:
        return "↻ Rotated 180°"
    if "rotated 90" in t:
        return "↻ Rotated 90°"
    if "rotated 270" in t:
        return "↺ Rotated 270°"
    if "turned" in t:
        return f"↻ {tf}"
    if "splice" in t or "background" in t:
        return "✂ Unmarked Splice"
    return "≡ Identical Copy"


def _loc_label(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return "Figure"
    parts: list[str] = []
    if loc.get("figure"):
        parts.append(str(loc["figure"]))
    if loc.get("page"):
        parts.append(f"p. {loc['page']}")
    return ", ".join(parts) if parts else "Figure"


def _format_legend_text(raw: str) -> str:
    """HTML-escape legend text and bold sub-panel designators like (A), (B), (C-D), A:, B: for rapid scanning."""
    escaped = _esc(raw.strip())
    # Bold parenthesized panel markers e.g. (A), (B, C), (D-F)
    escaped = re.sub(
        r"(\([A-Za-z](?:\s*[,–—-]\s*[A-Za-z])?\))",
        r'<strong class="panel-ref">\1</strong>',
        escaped,
    )
    # Bold leading letter-colon markers e.g. " A: ", " B: "
    escaped = re.sub(
        r"(^|[.;]\s+)([A-Z]:\s+)",
        r'\1<strong class="panel-ref">\2</strong>',
        escaped,
    )
    return escaped


def _highlight_words(text: str, words: list[str]) -> str:
    escaped = _esc(text)
    clean_words = sorted({w.strip() for w in words if w and len(w.strip()) >= 3}, key=len, reverse=True)
    if not clean_words:
        return escaped
    pat = re.compile(r"\b(" + "|".join(re.escape(_esc(w)) for w in clean_words) + r")\b", re.I)
    return pat.sub(r'<mark class="ai-mark">\1</mark>', escaped)


def _highlight_chatbot_evidence(text: str) -> str:
    escaped = _esc(text)
    escaped = re.sub(r"(\[[^\]]{3,45}\])", r'<mark class="bot-mark">\1</mark>', escaped)
    escaped = re.sub(r"(\*\*[^*]{1,80}\*\*)", r'<mark class="bot-mark">\1</mark>', escaped)
    return escaped


def _pubpeer_badge(r: dict[str, Any]) -> str:
    st = r.get("pubpeer_status") or "not_checked"
    comments = r.get("pubpeer_comments")
    url = r.get("pubpeer_url")
    if st == "unreported":
        return '<span class="pill pill-emerald">PubPeer: Unreported (0)</span>'
    if st == "already_on_pubpeer":
        txt = f"PubPeer: {comments} comment{'s' if comments != 1 else ''}"
        if url:
            return f'<a class="pill pill-amber" href="{_esc(url)}" target="_blank" rel="noopener">{_esc(txt)} &#8599;</a>'
        return f'<span class="pill pill-amber">{_esc(txt)}</span>'
    if st == "no_doi":
        return '<span class="pill pill-slate">PubPeer: No DOI</span>'
    return f'<span class="pill pill-slate">PubPeer: {_esc(st)}</span>'


def _metrics_badges(r: dict[str, Any]) -> list[str]:
    out: list[str] = []
    cites = r.get("citation_count")
    if cites is not None:
        out.append(f'<span class="pill pill-indigo">Citations: {_esc(cites)}</span>')
    jif = r.get("journal_impact_2yr")
    if jif is not None:
        h_idx = r.get("journal_h_index")
        title_attr = (
            ' title="OpenAlex 2-year mean citedness'
            + (f"; journal h-index: {h_idx}" if h_idx is not None else "")
            + '"'
        )
        out.append(f'<span class="pill pill-sky"{title_attr}>2-yr Impact: {float(jif):.2f}</span>')
    return out


def _refs_badge(r: dict[str, Any]) -> str:
    if not r.get("references_checked"):
        return ""
    total = int(r.get("references_total") or 0)
    found = int(r.get("references_found") or 0)
    retracted = int(r.get("references_retracted") or 0)
    eoc = int(r.get("references_eoc") or 0)
    mismatch = int(r.get("references_mismatch") or 0)
    not_found = int(r.get("references_not_found") or 0)
    parts = [f"{found}/{total} verified"]
    if retracted:
        parts.append(f"{retracted} retracted")
    if eoc:
        parts.append(f"{eoc} EoC")
    if mismatch:
        parts.append(f"{mismatch} ID mismatch")
    if not_found:
        parts.append(f"{not_found} not found")
    cls = "pill-rose" if (retracted or mismatch) else ("pill-amber" if (eoc or not_found) else "pill-sky")
    return f'<span class="pill {cls}">Refs: {_esc(", ".join(parts))}</span>'


_NOTE_PAGES_RE = re.compile(r"\bp(?:p|ages?)?\.?\s?(\d+(?:\s*(?:,|and|&|-|–|vs\.?)\s*\d+)*)", re.I)


def _noted_pairs_first(pairs: list[dict[str, Any]], note: str | None, shown: int = 3) -> list[dict[str, Any]]:
    """The pairs of a finding, with those on the pages its review note names moved to the front when none
    of the first `shown` is on them, so the plates include the match the note describes."""
    said = {int(n) for m in _NOTE_PAGES_RE.finditer(str(note or "")) for n in re.findall(r"\d+", m.group(1))}

    def noted(pair: dict[str, Any]) -> bool:
        pages = {(pair.get(side) or {}).get("page") for side in ("first", "second")}
        return pages <= said

    if not said or any(noted(p) for p in pairs[:shown]):
        return pairs
    return sorted(pairs, key=lambda p: not noted(p))


def _extract_ordered_plate_pairs(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror `dossier.curate_issues` exact plate-pair ordering so plate `i` maps 1-to-1 to pair `i`."""
    dup_fs = [
        f for f in findings
        if f.get("category") == "image_duplication"
        and f.get("status") == "confirmed"
        and (f.get("details") or {}).get("pairs")
    ]
    if not dup_fs:
        dup_fs = [
            f for f in findings
            if f.get("category") == "image_duplication"
            and f.get("strength") in ("strong", "moderate")
            and (f.get("details") or {}).get("pairs")
        ]
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for df in dup_fs:
        for pr in _noted_pairs_first((df.get("details") or {}).get("pairs") or [], df.get("note")):
            if len(out) >= 3:
                break
            pa, pb = pr.get("first") or {}, pr.get("second") or {}
            sig = (
                pa.get("page"),
                tuple(round(float(v), 1) for v in (pa.get("bbox") or [])),
                pb.get("page"),
                tuple(round(float(v), 1) for v in (pb.get("bbox") or [])),
            )
            if sig in seen:
                continue
            seen.add(sig)
            out.append(pr)
    return out


def _match_legend(
    legends: list[dict[str, Any]],
    loc: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The legend of the figure a panel belongs to: by the panel's figure name, else by the legend's own
    list of pictures. Sharing a page is not enough, as a page can hold a picture of one figure and the
    caption of another."""
    if not legends or not isinstance(loc, dict):
        return None
    want_key = _norm_fig_key(loc.get("figure"))
    if want_key:
        return next((lg for lg in legends if _norm_fig_key(lg.get("label")) == want_key), None)
    here = [loc.get("page"), list(loc.get("bbox") or [])]
    return next((lg for lg in legends if here in (lg.get("regions") or [])), None)


def _pictured_locations(r: dict[str, Any], findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where the picture of a background edit or of a match with another paper was taken in this paper."""
    peers = {str(p.get("peer_title") or "").strip() for p in r.get("cross_paper_peers") or []} - {""}
    out: list[dict[str, Any]] = []
    for f in findings:
        if f.get("status") != "confirmed":
            continue
        if f.get("category") == "background_edit":
            return [{"figure": f.get("location_text")}]
        if f.get("category") == "image_reuse_across_papers":
            pairs = [p for p in (f.get("details") or {}).get("pairs") or [] if isinstance(p, dict)]
            shown = [p for p in pairs if str((p.get("other") or {}).get("title") or "").strip() in peers]
            out.extend(p["first"] for p in shown or pairs if isinstance(p.get("first"), dict))
    return out


def _pair_legend_cards(
    pair: dict[str, Any] | None,
    legends: list[dict[str, Any]],
    *,
    is_bg_edit: bool = False,
    is_cross: bool = False,
    pictured: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Build explicit `[A]` / `[B]` color-coded legend HTML paired directly to a specific plate.

    `pictured` says where a plate without a pair was taken. A panel whose legend is not known is named
    as such; no other legend stands in for it.

    Returns `(html_str, serialized_legend_entries_for_lightbox)`.
    """
    missing: list[str] = []
    if not legends:
        return (
            '<div class="no-legend">No verbatim figure legend was extracted for this figure '
            '(open the archived PDF / Source link in the case header to inspect the full caption).</div>',
            [],
        )

    entries: list[tuple[str, str, str, dict[str, Any]]] = []  # (tag_cls, tag_text, sub_loc, legend_obj)
    if pair is not None:
        pa, pb = pair.get("first") or {}, pair.get("second") or {}
        lg_a = _match_legend(legends, pa)
        lg_b = _match_legend(legends, pb)
        if lg_a and lg_b and lg_a is lg_b:
            entries.append(("tag-ab", "Panels A & B", f"{_loc_label(pa)} vs. {_loc_label(pb)}", lg_a))
        else:
            if lg_a:
                entries.append(("tag-a", "Panel A (Red box)", _loc_label(pa), lg_a))
            if lg_b:
                entries.append(("tag-b", "Panel B (Blue box)", _loc_label(pb), lg_b))
            missing = [f"panel {n} ({_loc_label(q)})" for n, q, lg in (("A", pa, lg_a), ("B", pb, lg_b)) if not lg]
    elif pictured:
        for loc in pictured:
            lg = _match_legend(legends, loc)
            if lg and all(lg is not e[3] for e in entries):
                entries.append(("tag-ab", "Inspected Figure", f"p. {lg['page']}" if lg.get("page") else "", lg))
        if not entries:
            missing = ["this picture"]

    # A plate that does not say where it was taken: the legends of the figures the findings name
    if not entries and not missing:
        tag_cls = "tag-ab"
        tag_lbl = "Inspected Figure" if (is_bg_edit or is_cross) else "Referenced Figure"
        for lg in legends[:2]:
            entries.append((tag_cls, tag_lbl, f"p. {lg['page']}" if lg.get("page") else "", lg))

    html_parts: list[str] = []
    lb_list: list[dict[str, str]] = []
    for tag_cls, tag_txt, sub_loc, lg in entries:
        fig_lbl = str(lg.get("label") or "Figure")
        pno = lg.get("page")
        page_s = f"p. {pno}" if pno else ""
        meta_s = sub_loc or page_s
        txt = str(lg.get("text") or "").strip()
        html_parts.append(
            f'<div class="lg-card {tag_cls}">'
            f'<div class="lg-card-head">'
            f'<span class="lg-tag {tag_cls}">{_esc(tag_txt)}</span>'
            f'<span class="lg-fig">{_esc(fig_lbl)}</span>'
            + (f'<span class="lg-loc">{_esc(meta_s)}</span>' if meta_s else "")
            + f'</div>'
            f'<div class="lg-body">{_format_legend_text(txt)}</div>'
            f'</div>'
        )
        lb_list.append({"tag": tag_txt, "label": fig_lbl, "meta": meta_s, "text": txt})

    if missing:
        html_parts.append(
            f'<div class="no-legend">No figure legend was found for {_esc(" and ".join(missing))} '
            '(open the archived PDF / Source link in the case header to inspect the full caption).</div>'
        )
    return "".join(html_parts), lb_list


def _web_legend_cards(web: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Legend cards for two pictures of saved web pages: the page title and the caption of each."""
    parts: list[str] = []
    entries: list[dict[str, str]] = []
    for side, box, name, text in zip("AB", ("Red", "Blue"), web["names"], web["legends"]):
        tag = f"Panel {side} ({box} box)"
        body = _format_legend_text(text) if text else "No caption was found on the page."
        parts.append(
            f'<div class="lg-card tag-{side.lower()}"><div class="lg-card-head">'
            f'<span class="lg-tag tag-{side.lower()}">{tag}</span><span class="lg-fig">{_esc(name)}</span></div>'
            f'<div class="lg-body">{body}</div></div>'
        )
        entries.append({"tag": tag, "label": name, "meta": "", "text": text})
    return "".join(parts), entries


def _ai_passages_html(details: dict[str, Any]) -> str:
    passages = details.get("passages") or []
    if not isinstance(passages, list) or not passages:
        return ""
    ranked = sorted(
        [p for p in passages if isinstance(p, dict) and p.get("text")],
        key=lambda p: float(p.get("score") or 0.0),
        reverse=True,
    )[:3]
    if not ranked:
        return ""
    blocks: list[str] = []
    for i, p in enumerate(ranked, 1):
        score = p.get("score")
        words = [str(w) for w in (p.get("words") or []) if w]
        txt = str(p.get("text") or "").strip()
        if len(txt) > 900:
            txt = txt[:900].rstrip() + "…"
        hl = _highlight_words(txt, words)
        sc_badge = f'<span class="ai-score">Score {float(score):.1f}</span>' if score is not None else ""
        w_list = f'<span class="ai-wcnt">{len(words)} LLM marker words highlighted</span>' if words else ""
        blocks.append(
            f'<div class="ai-passage">'
            f'<div class="ai-passage-head"><strong>Flagged Passage #{i}</strong> {sc_badge} {w_list}</div>'
            f'<p class="ai-passage-txt">{hl}</p>'
            f'</div>'
        )
    return f'<div class="ai-passages-wrap">{"".join(blocks)}</div>'


def _finding_block(f: dict[str, Any]) -> str:
    """Clean, scannable finding block replacing the cramped 5-column table row."""
    status = str(f.get("status") or "automated")
    cat = str(f.get("category") or "")
    grp = _finding_group(cat)
    strength = str(f.get("strength") or "")
    operator = str(f.get("operator") or "")
    location = str(f.get("location_text") or "")
    title = str(f.get("title") or "")
    evidence = str(f.get("evidence") or "")
    note = str(f.get("note") or "")
    specifics: list[str] = list(f.get("specifics") or [])
    raw_details = f.get("details")
    details: dict[str, Any] = raw_details if isinstance(raw_details, dict) else {}

    human_cat = _CAT_HUMAN.get(cat, cat.replace("_", " ").title())
    st_pill = (
        '<span class="pill pill-confirmed">Confirmed</span>'
        if status == "confirmed"
        else '<span class="pill pill-auto">Automated</span>'
    )
    str_cls = {"strong": "str-strong", "moderate": "str-moderate", "weak": "str-weak", "info": "str-info"}.get(strength, "str-info")

    op_html = f'<span class="op-chip">{_esc(operator)}</span>' if operator else ""
    loc_html = f'<span class="loc-chip">{_esc(location)}</span>' if location and location != "paper" else ""

    note_html = (
        f'<div class="rev-note"><strong>Verification summary:</strong> {_esc(note)}</div>'
        if note
        else ""
    )

    spec_html = ""
    if specifics:
        items = "".join(f"<li>{_esc(s)}</li>" for s in specifics[:8])
        spec_html = f'<ul class="spec-list">{items}</ul>'

    ai_html = _ai_passages_html(details) if cat == "ai_text" else ""
    if cat in ("leftover_chatbot_text", "chatbot_leftover") and evidence:
        ev_html = f'<div class="ev-quote ev-chatbot">{_highlight_chatbot_evidence(evidence)}</div>'
    elif evidence and not ai_html:
        ev_html = f'<div class="ev-quote">{_esc(evidence)}</div>'
    else:
        ev_html = ""

    return (
        f'<div class="finding-block status-{_esc(status)}" data-cat="{_esc(cat)}" '
        f'data-group="{_esc(grp)}" data-status="{_esc(status)}">'
        f'<div class="fb-head">'
        f'{st_pill}'
        f'<span class="fb-cat">{_esc(human_cat)}</span>'
        f'<span class="str-tag {str_cls}">{_esc(strength)}</span>'
        f'{op_html}{loc_html}'
        f'</div>'
        f'<div class="fb-title">{_esc(title)}</div>'
        f'{note_html}{ai_html}{spec_html}{ev_html}'
        f'</div>'
    )


def _cross_paper_overlap_box(r: dict[str, Any]) -> tuple[str, str]:
    """Render prominent author-overlap callout + badge for cross-paper image reuse cases.

    Returns `(badge_pill_html, callout_section_html)`.
    """
    peers: list[dict[str, Any]] = list(r.get("cross_paper_peers") or [])
    if not peers:
        return "", ""

    any_zero = any(int(p.get("shared_author_count") or 0) == 0 for p in peers)
    max_shared = max(int(p.get("shared_author_count") or 0) for p in peers)
    if any_zero:
        badge = '<span class="pill pill-crit-solid">0 Shared Authors &middot; Independent Labs</span>'
    else:
        badge = f'<span class="pill pill-amber-solid">{max_shared} Shared Authors &middot; Same Group</span>'

    cards: list[str] = []
    for p in peers:
        n_sh = int(p.get("shared_author_count") or 0)
        sh_list: list[str] = list(p.get("shared_authors") or [])
        pslug = str(p.get("peer_slug") or "")
        ptitle = _clean_title(p.get("peer_title") or pslug)
        pjour = str(p.get("peer_journal") or "")
        pyear = str(p.get("peer_year") or "")
        pauth = str(p.get("peer_authors") or "")
        pinst = str(p.get("peer_institutions") or "")
        j_s = f" ({pjour} {pyear})".strip() if (pjour or pyear) else ""
        peer_link = f'<a class="xp-jump" href="#paper-{_esc(pslug)}">{_esc(pslug)}</a>'

        if n_sh == 0:
            cls = "xp-none"
            headline = "No Shared Authors &mdash; Distinct Author Groups"
            overlap_body = (
                f'<div class="xp-grid">'
                f'<div><span class="xp-k">This paper authors</span><div class="xp-v">{_esc(r.get("authors") or "—")}</div>'
                f'<div class="xp-inst">{_esc(r.get("institutions") or "—")}</div></div>'
                f'<div><span class="xp-k">Linked paper ({peer_link}) authors</span><div class="xp-v">{_esc(pauth or "—")}</div>'
                f'<div class="xp-inst">{_esc(pinst or "—")}</div></div>'
                f'</div>'
            )
        else:
            cls = "xp-shared"
            headline = f"SHARED AUTHORS ({n_sh} in common &mdash; Same Research Group)"
            chips = "".join(f'<span class="xp-author-chip">{_esc(a)}</span>' for a in sh_list)
            overlap_body = (
                f'<div class="xp-chips-wrap"><span class="xp-k">Authors in common:</span> {chips}</div>'
                f'<div class="xp-inst-line"><strong>Linked paper institutions:</strong> {_esc(pinst or "—")}</div>'
            )

        cards.append(
            f'<div class="xp-card {cls}">'
            f'<div class="xp-head">{headline}</div>'
            f'<div class="xp-peer">Linked case: {peer_link} &mdash; <em>{_esc(ptitle)}</em>{_esc(j_s)}</div>'
            f'{overlap_body}'
            f'</div>'
        )
    return badge, f'<section class="xp-wrap">{"".join(cards)}</section>'


def _paper_card(idx: int, r: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    slug = str(r.get("slug") or "")
    title = _clean_title(r.get("title") or slug)
    authors = str(r.get("authors") or "")
    author_count = r.get("author_count")
    institutions = str(r.get("institutions") or "")
    journal = str(r.get("journal") or "")
    publisher = str(r.get("publisher") or "")
    issn = str(r.get("issn") or "")
    year = str(r.get("published_year") or "")
    pub_date = str(r.get("published_date") or "")
    review_days = r.get("review_days")
    oa_status = str(r.get("open_access_status") or "")
    lic = str(r.get("license") or "")
    field = str(r.get("field") or "")
    countries = str(r.get("countries") or "")
    funder_count = r.get("funder_count")
    doi = r.get("doi")
    doi_url = r.get("doi_url")
    pmcid = r.get("pmcid")
    pmc_url = r.get("pmc_url")
    pp_search = r.get("pubpeer_search_url")
    prio = str(r.get("priority") or "none")
    pp_status = str(r.get("pubpeer_status") or "not_checked")
    findings: list[dict[str, Any]] = list(r.get("findings") or [])

    all_cats = sorted({str(f.get("category") or "") for f in findings if f.get("category")})
    conf_findings = [f for f in findings if f.get("status") == "confirmed"]
    auto_findings = [f for f in findings if f.get("status") != "confirmed"]

    conf_groups = sorted({_finding_group(str(f.get("category") or "")) for f in conf_findings if f.get("category")})
    all_groups = sorted({_finding_group(str(f.get("category") or "")) for f in findings if f.get("category")})

    plates: list[str] = list(r.get("comparison_plates") or [])
    if not plates and r.get("comparison_plate"):
        plates = [str(r["comparison_plate"])]
    legends: list[dict[str, Any]] = list(r.get("figure_legends") or [])
    ordered_pairs = _extract_ordered_plate_pairs(findings)

    # Primary confirmed issue label for the dark case banner
    primary_labels = list(dict.fromkeys(_CAT_HUMAN.get(str(f.get("category") or ""), str(f.get("category") or "")) for f in conf_findings))
    case_type_tag = primary_labels[0] if primary_labels else "Flagged Case"
    extra_types = f" +{len(primary_labels) - 1}" if len(primary_labels) > 1 else ""

    # Resource links inside dark banner
    res_links: list[str] = []
    if r.get("file_relpath"):
        res_links.append(f'<a class="banner-btn" href="{_esc(r["file_relpath"])}" target="_blank" rel="noopener">PDF / Source</a>')
    if r.get("evidence_md"):
        res_links.append(f'<a class="banner-btn" href="{_esc(r["evidence_md"])}" target="_blank" rel="noopener">Markdown</a>')
    if r.get("evidence_zip"):
        res_links.append(f'<a class="banner-btn" href="{_esc(r["evidence_zip"])}">ZIP</a>')
    res_html = f'<div class="banner-actions">{"".join(res_links)}</div>' if res_links else ""

    # Bibliographic line
    bib_parts: list[str] = []
    if journal:
        bib_parts.append(f"<em>{_esc(journal)}</em>")
    if publisher:
        bib_parts.append(_esc(publisher))
    if pub_date or year:
        bib_parts.append(f"<strong>{_esc(pub_date or year)}</strong>")
    if issn:
        bib_parts.append(f"ISSN {_esc(issn)}")
    if pmcid:
        bib_parts.append(
            f'<a href="{_esc(pmc_url)}" target="_blank" rel="noopener">{_esc(pmcid)} &#8599;</a>'
            if pmc_url
            else _esc(pmcid)
        )
    if doi and doi_url:
        bib_parts.append(f'DOI: <a href="{_esc(doi_url)}" target="_blank" rel="noopener">{_esc(doi)} &#8599;</a>')
    elif doi:
        bib_parts.append(f"DOI: {_esc(doi)}")
    if pp_search:
        bib_parts.append(f'<a href="{_esc(pp_search)}" target="_blank" rel="noopener">PubPeer &#8599;</a>')
    bib_line = " &middot; ".join(bib_parts)

    ac_txt = f" ({author_count} authors)" if author_count and "authors)" not in authors else ""
    authors_row = (
        f'<div class="meta-item"><span class="meta-k">Authors</span><span class="meta-v">{_esc(authors)}{_esc(ac_txt)}</span></div>'
        if authors
        else ""
    )
    inst_row = (
        f'<div class="meta-item"><span class="meta-k">Institutions</span><span class="meta-v inst-v">{_esc(institutions)}</span></div>'
        if institutions
        else ""
    )
    pub_row = f'<div class="meta-item"><span class="meta-k">Publication</span><span class="meta-v">{bib_line}</span></div>' if bib_line else ""

    long_parts: list[str] = []
    if field:
        long_parts.append(f"<strong>Field:</strong> {_esc(field)}")
    if oa_status:
        lic_txt = f" ({_esc(lic)})" if lic else ""
        long_parts.append(f"<strong>OA:</strong> {_esc(oa_status)}{lic_txt}")
    if review_days is not None:
        long_parts.append(
            f"<strong>Review time:</strong> {_esc(review_days)} days "
            f"({_esc(r.get('received_date') or '?')} &rarr; {_esc(r.get('accepted_date') or '?')})"
        )
    if countries:
        long_parts.append(f"<strong>Countries:</strong> {_esc(countries)}")
    if funder_count:
        long_parts.append(f"<strong>Funders:</strong> {_esc(funder_count)}")
    long_line = f'<div class="long-strip">{" &middot; ".join(long_parts)}</div>' if long_parts else ""

    tf_badge = f'<span class="pill pill-rose">Operator: {_esc(r["transformation"])}</span>' if r.get("transformation") else ""
    xp_badge, xp_section = _cross_paper_overlap_box(r)
    badges = " ".join(filter(None, [xp_badge, tf_badge, *_metrics_badges(r), _pubpeer_badge(r), _refs_badge(r)]))

    # Side-by-side Plate ↔ Exact Paired Figure Legend blocks
    visual_section = ""
    reg_entry: dict[str, Any] | None = None
    if plates:
        plate_blocks: list[str] = []
        reg_plates: list[dict[str, Any]] = []
        is_bg_only = any(f.get("category") == "background_edit" for f in conf_findings) and not ordered_pairs
        is_cross_only = any(f.get("category") == "image_reuse_across_papers" for f in conf_findings) and not ordered_pairs

        web_pairs: list[dict[str, Any]] = list(r.get("plate_pairs") or [])
        for pi, pl in enumerate(plates):
            web = web_pairs[pi] if pi < len(web_pairs) else None
            pair = ordered_pairs[pi] if web is None and pi < len(ordered_pairs) else None
            if web is not None:
                how = ", ".join(web["changes"]) or "identical copy"
                sim_s = f" · sim {web['similarity']}" if web.get("similarity") is not None else ""
                plate_heading = " ".join(
                    f'<span class="ph-badge tag-{t.lower()}">{t}: {_esc(n)}</span>' for t, n in zip("AB", web["names"])
                ) + f' <span class="ph-tf">{_esc(how + sim_s)}</span>'
                cap_plain = f"{slug} — {' vs. '.join(web['names'])} | {how}{sim_s}"
            elif pair is not None:
                pa, pb = pair.get("first") or {}, pair.get("second") or {}
                tf = str(pair.get("transform") or "identical")
                sim = pair.get("similarity")
                sim_s = f" · sim {sim}" if sim is not None else ""
                plate_heading = (
                    f'<span class="ph-badge tag-a">A: {_esc(_loc_label(pa))}</span> '
                    f'<span class="ph-sym">{_esc(_symmetry_symbol(tf))}</span> '
                    f'<span class="ph-badge tag-b">B: {_esc(_loc_label(pb))}</span> '
                    f'<span class="ph-tf">{_esc(sim_s.lstrip(" ·"))}</span>'
                )
                cap_plain = f"{slug} — A ({_loc_label(pa)}) vs. B ({_loc_label(pb)}) | {tf}{sim_s}"
            elif is_cross_only:
                plate_heading = f'<span class="ph-badge tag-ab">Cross-Paper Comparison</span> <span class="ph-tf">{_esc(slug)}</span>'
                cap_plain = f"{slug} — Cross-paper visual comparison"
            elif is_bg_only:
                plate_heading = '<span class="ph-badge tag-ab">Original vs. Contrast-Stretched Splice Check</span>'
                cap_plain = f"{slug} — Background discontinuity inspection"
            else:
                plate_heading = f'<span class="ph-badge tag-ab">Comparison Plate {pi + 1}</span>'
                cap_plain = f"{slug} — Side-by-side comparison ({pi + 1}/{len(plates)})"

            lg_html, lb_lgs = _web_legend_cards(web) if web is not None else _pair_legend_cards(
                pair, legends, is_bg_edit=is_bg_only, is_cross=is_cross_only,
                pictured=_pictured_locations(r, conf_findings) if pair is None and (is_bg_only or is_cross_only) else None,
            )
            reg_plates.append({"src": pl, "cap": cap_plain, "legends": lb_lgs})

            plate_blocks.append(
                f'<div class="plate-pair-row">'
                f'<div class="plate-col">'
                f'<div class="plate-col-head">'
                f'<div class="plate-title-group">{plate_heading}</div>'
                f'<div class="plate-actions">'
                f'<button type="button" class="mini-btn js-open-lb" data-slug="{_esc(slug)}" data-idx="{pi}">Fullscreen</button>'
                f'<a class="mini-btn" href="{_esc(pl)}" target="_blank" rel="noopener">PNG &#8599;</a>'
                f'</div>'
                f'</div>'
                f'<div class="mag-stage" data-slug="{_esc(slug)}" data-plate-idx="{pi}">'
                f'<img class="plate-img" src="{_esc(pl)}" alt="{_esc(cap_plain)}" loading="lazy" '
                f'data-slug="{_esc(slug)}" data-idx="{pi}">'
                f'</div>'
                f'</div>'
                f'<div class="legend-col">'
                f'<div class="legend-col-head">Exact Figure Legend &mdash; Verify Allowed vs. Disallowed Reuse</div>'
                f'{lg_html}'
                f'</div>'
                f'</div>'
            )

        reg_entry = {"title": title, "plates": reg_plates}
        visual_section = (
            f'<details class="visual-zone" open>'
            f'<summary class="visual-bar">'
            f'<span>Visual Evidence ({len(plates)} comparison plate{"s" if len(plates) != 1 else ""}) &mdash; '
            f'Hover plate to magnify &middot; Click to open pan/zoom lightbox</span>'
            f'</summary>'
            f'<div class="visual-inner">{"".join(plate_blocks)}</div>'
            f'</details>'
        )

    conf_html = "".join(_finding_block(f) for f in conf_findings)
    auto_html = "".join(_finding_block(f) for f in auto_findings)
    auto_section = (
        f'<details class="auto-box"{"" if conf_findings else " open"}>'
        f'<summary class="auto-summary">{"Corroborating automated signals on this paper" if conf_findings else "Open findings, not confirmed"}'
        f' ({len(auto_findings)})</summary>'
        f'<div class="auto-inner">{auto_html}</div>'
        f'</details>'
        if auto_findings
        else ""
    )

    legend_blob = " ".join(str(lg.get("text") or "") for lg in legends)
    xp_blob = " ".join(
        str(p.get("author_overlap_status") or "") + " " + str(p.get("peer_slug") or "") + " " + " ".join(p.get("shared_authors") or [])
        for p in (r.get("cross_paper_peers") or [])
    )
    search_blob = " ".join([
        slug, title, authors, institutions, journal, publisher, year, field, oa_status, lic, countries,
        str(doi or ""), str(pmcid or ""), str(r.get("transformation") or ""), xp_blob,
        " ".join(all_cats), " ".join(all_groups), " ".join(r.get("error_types") or []), legend_blob[:800],
        " ".join(
            str(f.get("operator") or "") + " " + str(f.get("title") or "") + " " + str(f.get("note") or "") + " " + str(f.get("evidence") or "")
            for f in findings
        ),
    ]).lower()

    cites_num = int(r["citation_count"]) if r.get("citation_count") is not None else -1
    jif_num = float(r["journal_impact_2yr"]) if r.get("journal_impact_2yr") is not None else -1.0
    yr_num = int(year[:4]) if year[:4].isdigit() else 0

    card_html = (
        f'<article class="paper-card prio-card-{_esc(prio)}" id="paper-{_esc(slug)}" '
        f'data-slug="{_esc(slug)}" '
        f'data-idx="{idx}" '
        f'data-cats="{_esc(",".join(all_cats))}" '
        f'data-conf-groups="{_esc(",".join(conf_groups))}" '
        f'data-all-groups="{_esc(",".join(all_groups))}" '
        f'data-field="{_esc(field)}" '
        f'data-year="{_esc(year)}" '
        f'data-pubpeer="{_esc(pp_status)}" '
        f'data-has-plate="{"1" if plates else "0"}" '
        f'data-cites="{cites_num}" '
        f'data-jif="{jif_num:.3f}" '
        f'data-conf="{len(conf_findings)}" '
        f'data-yrnum="{yr_num}" '
        f'data-search="{_esc(search_blob)}">'
        # Bold dark case header banner for unmistakable separation between papers
        f'<div class="case-banner">'
        f'<div class="case-banner-left">'
        f'<span class="case-num">CASE #{idx:02d}</span>'
        f'<span class="case-slug">{_esc(slug)}</span>'
        f'<span class="case-type-pill">{_esc(case_type_tag)}{_esc(extra_types)}</span>'
        f'</div>'
        f'{res_html}'
        f'</div>'
        f'<header class="card-head">'
        f'<h2 class="paper-title">{_esc(title)}</h2>'
        f'<div class="meta-grid">{authors_row}{inst_row}{pub_row}</div>'
        f'{long_line}'
        f'<div class="badge-row">{badges}</div>'
        f'</header>'
        f'{xp_section}'
        f'{visual_section}'
        f'<section class="findings-section">'
        f'<div class="section-label">Confirmed Findings ({len(conf_findings)})</div>'
        f'<div class="findings-list">{conf_html}</div>'
        f'{auto_section}'
        f'</section>'
        f'</article>'
    )
    return card_html, reg_entry


def format_report_html(catalog: dict[str, Any]) -> str:
    """Render a complete, self-contained offline HTML forensic verification casebook (`REPORT.html`)."""
    counts = catalog.get("counts") or {}
    issues: list[dict[str, Any]] = list(catalog.get("issues") or [])
    total_findings = int(counts.get("total_findings") or sum(len(r.get("findings") or []) for r in issues))
    confirmed_findings = int(
        counts.get("confirmed_findings")
        or sum(sum(1 for f in (r.get("findings") or []) if f.get("status") == "confirmed") for r in issues)
    )
    plates_papers = sum(1 for r in issues if r.get("comparison_plates") or r.get("comparison_plate"))
    inst_papers = sum(1 for r in issues if r.get("institutions"))

    prim_paper_counts: dict[str, int] = {}
    corr_paper_counts: dict[str, int] = {}
    for r in issues:
        fs = r.get("findings") or []
        c_grps = {_finding_group(str(f.get("category") or "")) for f in fs if f.get("status") == "confirmed"}
        a_grps = {_finding_group(str(f.get("category") or "")) for f in fs if f.get("category")}
        for g in c_grps:
            prim_paper_counts[g] = prim_paper_counts.get(g, 0) + 1
        for g in a_grps:
            corr_paper_counts[g] = corr_paper_counts.get(g, 0) + 1

    primary_buttons = [
        f'<button type="button" class="filter-btn active" data-group="all" data-mode="confirmed" data-visual="1">'
        f'All Cases <span class="cnt">{len(issues)}</span></button>'
    ]
    for gid, label, cats, is_vis in _PRIMARY_GROUPS:
        n_papers = prim_paper_counts.get(gid, 0)
        if n_papers <= 0:
            continue
        primary_buttons.append(
            f'<button type="button" class="filter-btn" data-group="{_esc(gid)}" data-cat="{_esc(cats[0])}" '
            f'data-mode="confirmed" data-visual="{"1" if is_vis else "0"}">'
            f'{_esc(label)} <span class="cnt">{n_papers}</span></button>'
        )

    corr_buttons: list[str] = []
    for gid, label, cats in _CORROBORATING_GROUPS:
        n_papers = corr_paper_counts.get(gid, 0)
        if n_papers <= 0:
            continue
        corr_buttons.append(
            f'<button type="button" class="filter-btn filter-btn-corr" data-group="{_esc(gid)}" data-cat="{_esc(cats[0])}" '
            f'data-mode="all" data-visual="0">'
            f'{_esc(label)} <span class="cnt">{n_papers}</span></button>'
        )

    corr_row_html = (
        f'<div class="controls-row filter-pills corr-pills" id="corrPills">'
        f'<span class="pill-row-lbl">Automated Signals:</span>'
        f'{"".join(corr_buttons)}'
        f'</div>'
        if corr_buttons
        else ""
    )

    fields_avail = sorted({str(r.get("field") or "") for r in issues if r.get("field")})
    field_opts = ['<option value="all">Field: All</option>'] + [
        f'<option value="{_esc(fld)}">{_esc(fld)}</option>' for fld in fields_avail
    ]
    years_avail = sorted({str(r.get("published_year") or "") for r in issues if r.get("published_year")}, reverse=True)
    year_opts = ['<option value="all">Year: All</option>'] + [
        f'<option value="{_esc(yr)}">{_esc(yr)}</option>' for yr in years_avail
    ]

    nav_items: list[str] = []
    cards_html_list: list[str] = []
    plate_registry: dict[str, dict[str, Any]] = {}

    for i, r in enumerate(issues, 1):
        slug = str(r.get("slug") or "")
        card_html, reg_entry = _paper_card(i, r)
        cards_html_list.append(card_html)
        if reg_entry is not None:
            plate_registry[slug] = reg_entry

        conf_fs = [f for f in (r.get("findings") or []) if f.get("status") == "confirmed"]
        first_cat = str(conf_fs[0].get("category") or "") if conf_fs else ""
        short_cat = _CAT_HUMAN.get(first_cat, first_cat.replace("_", " ").title()) or "Not confirmed"
        t_short = _clean_title(r.get("title") or slug)
        if len(t_short) > 64:
            t_short = t_short[:64].rstrip() + "…"
        j_yr = f"{r.get('journal') or ''} ({r.get('published_year') or ''})".strip(" ()")
        nav_items.append(
            f'<button type="button" class="nav-item" data-slug="{_esc(slug)}">'
            f'<div class="nav-top"><span class="nav-num">#{i:02d}</span><span class="nav-slug">{_esc(slug)}</span></div>'
            f'<div class="nav-title">{_esc(t_short)}</div>'
            f'<div class="nav-meta">{_esc(short_cat)}' + (f' &middot; {_esc(j_yr[:28])}' if j_yr else "") + '</div>'
            '</button>'
        )

    gen_at = _esc(catalog.get("generated_at") or "")
    ver = _esc(catalog.get("tool_version") or "")
    reg_json = json.dumps(plate_registry, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research-Integrity Verification Casebook (integrity v{ver})</title>
<style>
  :root {{
    --canvas: #dfe5ee;
    --surface: #ffffff;
    --surface-soft: #f8fafc;
    --border: #cbd5e1;
    --border-light: #e2e8f0;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --navy: #0f172a;
    --navy-2: #1e293b;
    --accent: #2563eb;
    --red-ink: #b91c1c; --red-bg: #fef2f2; --red-bd: #fca5a5;
    --blue-ink: #1d4ed8; --blue-bg: #eff6ff; --blue-bd: #93c5fd;
    --purple-ink: #6d28d9; --purple-bg: #f5f3ff; --purple-bd: #c4b5fd;
    --emerald-bg: #dcfce7; --emerald-ink: #166534;
    --amber-bg: #fef3c7; --amber-ink: #92400e;
    --rose-bg: #ffe4e6; --rose-ink: #9f1239;
    --indigo-bg: #eef2ff; --indigo-ink: #3730a3;
    --sky-bg: #e0f2fe; --sky-ink: #075985;
    --slate-bg: #f1f5f9; --slate-ink: #475569;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--canvas);
    color: var(--ink);
    line-height: 1.5;
    font-size: 14px;
    -webkit-font-smoothing: antialiased;
  }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}

  /* Hero */
  .hero {{
    background: linear-gradient(135deg, #0b1120 0%, #172554 60%, #1e293b 100%);
    color: #f8fafc;
    padding: 20px 28px;
    border-bottom: 2px solid #2563eb;
  }}
  .hero-inner {{ max-width: 1620px; margin: 0 auto; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; }}
  .hero h1 {{ margin: 0 0 4px; font-size: 21px; font-weight: 800; letter-spacing: -.02em; }}
  .hero-sub {{ color: #cbd5e1; font-size: 12.5px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .kpi-inline {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }}
  .kpi-chip {{
    background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.16);
    padding: 3px 10px; border-radius: 999px; font-size: 12px; color: #f1f5f9;
  }}
  .kpi-chip strong {{ color: #fff; font-weight: 800; }}
  .data-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .data-chip {{
    font-size: 12px; font-weight: 600; color: #e2e8f0; background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.16); padding: 5px 10px; border-radius: 8px;
  }}
  .data-chip:hover {{ background: rgba(255,255,255,.18); color: #fff; text-decoration: none; }}

  /* Sticky Control Bar */
  .controls-shell {{
    position: sticky; top: 0; z-index: 40;
    background: rgba(255, 255, 255, .97);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    box-shadow: 0 4px 16px rgba(15, 23, 42, .08);
    padding: 10px 24px;
  }}
  .controls-inner {{ max-width: 1620px; margin: 0 auto; }}
  .controls-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }}
  .controls-row:last-child {{ margin-bottom: 0; }}
  .search-wrap {{ position: relative; flex: 1 1 260px; min-width: 200px; }}
  .search-input {{
    width: 100%; padding: 7px 10px 7px 32px; border: 1px solid var(--border);
    border-radius: 8px; font-size: 13px; background: #fff; color: var(--ink);
  }}
  .search-input:focus {{ outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, .14); }}
  .search-ico {{ position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: var(--muted); font-size: 13px; pointer-events: none; }}
  select.filter-select {{
    padding: 7px 9px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 12.5px; background: #fff; color: var(--ink); cursor: pointer;
  }}
  .seg-ctrl {{
    display: inline-flex; align-items: center; gap: 3px; padding: 3px 6px;
    background: var(--navy); color: #cbd5e1; border-radius: 8px; font-size: 11.5px; font-weight: 600;
  }}
  .seg-ctrl button {{
    border: none; background: transparent; color: #94a3b8; font-size: 11.5px; font-weight: 700;
    padding: 3px 7px; border-radius: 5px; cursor: pointer;
  }}
  .seg-ctrl button.active {{ background: #2563eb; color: #fff; }}
  .seg-ctrl button:hover:not(.active) {{ color: #fff; background: rgba(255,255,255,.12); }}
  .reset-btn {{
    padding: 7px 11px; border: 1px solid var(--border); border-radius: 8px;
    background: #fff; color: var(--ink-2); font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  .reset-btn:hover {{ background: #fee2e2; border-color: #fca5a5; color: #991b1b; }}

  .filter-pills {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .pill-row-lbl {{ font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin-right: 4px; }}
  .filter-btn {{
    border: 1px solid var(--border); background: #fff; color: var(--ink);
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px; transition: all .12s;
  }}
  .filter-btn:hover {{ background: #eff6ff; border-color: #93c5fd; color: #1d4ed8; }}
  .filter-btn.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
  .filter-btn-corr {{ border-style: dashed; background: #f8fafc; color: #475569; font-weight: 500; }}
  .filter-btn-corr.active {{ background: #92400e; color: #fff; border-color: #92400e; border-style: solid; }}
  .filter-btn .cnt {{
    background: rgba(100, 116, 139, .16); color: inherit; padding: 1px 6px;
    border-radius: 999px; font-size: 11px; font-weight: 700;
  }}
  .filter-btn.active .cnt {{ background: rgba(255, 255, 255, .24); }}
  .corr-pills {{ padding-top: 6px; border-top: 1px dashed var(--border-light); }}
  .visible-count {{ font-size: 12.5px; font-weight: 700; color: var(--ink); margin-left: auto; white-space: nowrap; }}

  /* Workspace: Left Case Navigator Sidebar + Main Case Feed */
  .workspace {{
    max-width: 1620px; margin: 0 auto; padding: 22px 24px 72px;
    display: grid; grid-template-columns: 280px minmax(0, 1fr); gap: 24px; align-items: start;
  }}
  .sidebar {{
    position: sticky; top: 138px; max-height: calc(100vh - 156px);
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, .06);
    display: flex; flex-direction: column; overflow: hidden;
  }}
  .sidebar-head {{
    padding: 11px 14px; background: var(--navy); color: #f8fafc;
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .sidebar-list {{ overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 4px; }}
  .nav-item {{
    width: 100%; text-align: left; border: 1px solid transparent; background: #fff;
    padding: 8px 10px; border-radius: 8px; cursor: pointer; transition: all .12s;
  }}
  .nav-item:hover {{ background: #f1f5f9; border-color: var(--border-light); }}
  .nav-item.active {{ background: #eff6ff; border-color: #93c5fd; }}
  .nav-top {{ display: flex; align-items: center; gap: 6px; margin-bottom: 2px; }}
  .nav-num {{ font-size: 11px; font-weight: 800; color: var(--muted); }}
  .nav-slug {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; font-weight: 700; color: var(--accent); }}
  .nav-title {{ font-size: 12px; font-weight: 600; color: var(--ink); line-height: 1.3; }}
  .nav-meta {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}

  /* Focus-mode pager bar */
  .focus-bar {{
    display: none; align-items: center; justify-content: space-between; gap: 12px;
    background: var(--navy); color: #f8fafc; padding: 10px 16px; border-radius: 10px;
    margin-bottom: 18px;
  }}
  .focus-bar.show {{ display: flex; }}
  .focus-btn {{
    padding: 6px 14px; border-radius: 7px; border: 1px solid rgba(255,255,255,.22);
    background: rgba(255,255,255,.1); color: #fff; font-size: 12.5px; font-weight: 700; cursor: pointer;
  }}
  .focus-btn:hover:not(:disabled) {{ background: #2563eb; border-color: #2563eb; }}
  .focus-btn:disabled {{ opacity: .4; cursor: default; }}

  /* Paper Case Cards — Strong, unmistakable separation */
  .paper-card {{
    background: var(--surface);
    border: 2px solid #94a3b8;
    border-radius: 14px;
    margin-bottom: 38px;
    overflow: hidden;
    box-shadow: 0 10px 28px -6px rgba(15, 23, 42, .14), 0 4px 10px -2px rgba(15, 23, 42, .06);
    scroll-margin-top: 145px;
  }}
  .case-banner {{
    background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
    color: #fff;
    padding: 11px 20px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
    border-bottom: 3px solid #dc2626;
  }}
  .prio-card-medium .case-banner {{ border-bottom-color: #d97706; }}
  .prio-card-low .case-banner {{ border-bottom-color: #2563eb; }}
  .case-banner-left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .case-num {{
    background: #dc2626; color: #fff; font-size: 11.5px; font-weight: 800;
    padding: 3px 9px; border-radius: 6px; letter-spacing: .04em;
  }}
  .prio-card-medium .case-num {{ background: #d97706; }}
  .prio-card-low .case-num {{ background: #2563eb; }}
  .case-slug {{ font-family: ui-monospace, Consolas, monospace; font-size: 14px; font-weight: 700; color: #93c5fd; }}
  .case-type-pill {{
    background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22);
    color: #f8fafc; font-size: 12px; font-weight: 600; padding: 2px 10px; border-radius: 999px;
  }}
  .banner-actions {{ display: flex; gap: 6px; }}
  .banner-btn {{
    font-size: 11.5px; font-weight: 600; padding: 4px 10px; border-radius: 6px;
    background: rgba(255,255,255,.1); color: #f8fafc; border: 1px solid rgba(255,255,255,.2);
  }}
  .banner-btn:hover {{ background: #2563eb; border-color: #2563eb; color: #fff; text-decoration: none; }}

  .card-head {{ padding: 18px 22px 16px; border-bottom: 1px solid var(--border-light); background: #fff; }}
  .paper-title {{ margin: 0 0 12px; font-size: 18px; line-height: 1.35; font-weight: 800; color: var(--ink); }}
  .meta-grid {{ display: flex; flex-direction: column; gap: 5px; }}
  .meta-item {{ display: flex; gap: 10px; align-items: baseline; font-size: 13px; color: var(--ink-2); }}
  .meta-k {{
    flex: 0 0 88px; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: .05em; color: var(--muted);
  }}
  .inst-v {{ color: var(--ink); font-weight: 600; }}
  .long-strip {{
    margin-top: 10px; font-size: 12px; color: var(--ink-2); background: var(--surface-soft);
    border: 1px solid var(--border-light); padding: 5px 10px; border-radius: 7px; display: inline-block;
  }}
  .badge-row {{ margin-top: 12px; display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }}

  .pill {{ display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; white-space: nowrap; }}
  .pill-emerald {{ background: var(--emerald-bg); color: var(--emerald-ink); }}
  .pill-amber {{ background: var(--amber-bg); color: var(--amber-ink); }}
  .pill-rose {{ background: var(--rose-bg); color: var(--rose-ink); }}
  .pill-indigo {{ background: var(--indigo-bg); color: var(--indigo-ink); }}
  .pill-sky {{ background: var(--sky-bg); color: var(--sky-ink); }}
  .pill-slate {{ background: var(--slate-bg); color: var(--slate-ink); }}
  .pill-confirmed {{ background: #15803d; color: #fff; }}
  .pill-auto {{ background: #e2e8f0; color: #475569; }}
  .pill-crit-solid {{ background: #dc2626; color: #fff; }}
  .pill-amber-solid {{ background: #d97706; color: #fff; }}

  /* Cross-Paper Author Overlap Callout */
  .xp-wrap {{ padding: 14px 22px; background: #fff; border-bottom: 1px solid var(--border-light); display: flex; flex-direction: column; gap: 10px; }}
  .xp-card {{ border-radius: 10px; padding: 12px 15px; border: 1.5px solid; }}
  .xp-card.xp-none {{ background: #fef2f2; border-color: #f87171; border-left: 5px solid #dc2626; }}
  .xp-card.xp-shared {{ background: #fffbeb; border-color: #fbbf24; border-left: 5px solid #d97706; }}
  .xp-head {{ font-size: 12.5px; font-weight: 800; letter-spacing: .02em; margin-bottom: 5px; }}
  .xp-card.xp-none .xp-head {{ color: #991b1b; }}
  .xp-card.xp-shared .xp-head {{ color: #92400e; }}
  .xp-peer {{ font-size: 13px; color: var(--ink); margin-bottom: 8px; }}
  .xp-jump {{ font-family: ui-monospace, Consolas, monospace; font-weight: 800; background: #fff; border: 1px solid var(--border); padding: 1px 6px; border-radius: 5px; }}
  .xp-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; background: rgba(255,255,255,.75); border: 1px solid rgba(15,23,42,.08); border-radius: 8px; padding: 9px 12px; }}
  .xp-k {{ font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); display: block; margin-bottom: 3px; }}
  .xp-v {{ font-size: 12.5px; font-weight: 600; color: var(--ink); }}
  .xp-inst {{ font-size: 11.5px; color: var(--ink-2); margin-top: 3px; }}
  .xp-chips-wrap {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; margin-bottom: 6px; }}
  .xp-chips-wrap .xp-k {{ display: inline; margin: 0 4px 0 0; }}
  .xp-author-chip {{ background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
  .xp-inst-line {{ font-size: 12px; color: var(--ink-2); }}

  /* Paired Plate ↔ Exact Legend Inspection Zone */
  details.visual-zone {{ background: #f8fafc; border-bottom: 1px solid var(--border); }}
  details.visual-zone summary.visual-bar {{
    padding: 10px 22px; background: #eef2f7; border-bottom: 1px solid var(--border-light);
    cursor: pointer; list-style: none; display: flex; align-items: center; gap: 8px;
    font-size: 12.5px; font-weight: 700; color: var(--ink-2); user-select: none;
  }}
  details.visual-zone summary.visual-bar::-webkit-details-marker {{ display: none; }}
  details.visual-zone summary.visual-bar::before {{
    content: "▸"; color: var(--accent); font-size: 13px; display: inline-block; transition: transform .15s;
  }}
  details.visual-zone[open] summary.visual-bar::before {{ transform: rotate(90deg); }}
  .visual-inner {{ padding: 16px 22px 20px; display: flex; flex-direction: column; gap: 18px; }}

  .plate-pair-row {{
    display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(300px, .85fr); gap: 16px;
    background: #fff; border: 1px solid var(--border); border-radius: 12px; padding: 14px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, .05);
  }}
  .plate-col-head {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .plate-title-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ph-badge {{ font-size: 11.5px; font-weight: 800; padding: 2px 8px; border-radius: 6px; border: 1px solid; }}
  .ph-badge.tag-a, .lg-tag.tag-a {{ background: var(--red-bg); color: var(--red-ink); border-color: var(--red-bd); }}
  .ph-badge.tag-b, .lg-tag.tag-b {{ background: var(--blue-bg); color: var(--blue-ink); border-color: var(--blue-bd); }}
  .ph-badge.tag-ab, .lg-tag.tag-ab {{ background: var(--purple-bg); color: var(--purple-ink); border-color: var(--purple-bd); }}
  .ph-vs {{ font-size: 11.5px; font-weight: 700; color: var(--muted); }}
  .ph-sym {{ font-size: 11.5px; font-weight: 800; color: #fff; background: #0f172a; padding: 2px 8px; border-radius: 6px; }}
  .ph-tf {{ font-size: 12px; font-weight: 600; color: var(--ink-2); }}
  .plate-actions {{ display: inline-flex; gap: 6px; }}
  .mini-btn {{
    font-size: 11.5px; font-weight: 600; padding: 4px 9px; border-radius: 6px;
    background: #f1f5f9; color: var(--ink); border: 1px solid var(--border); cursor: pointer;
  }}
  .mini-btn:hover {{ background: var(--navy); color: #fff; border-color: var(--navy); text-decoration: none; }}
  .mag-stage {{
    position: relative; overflow: hidden; border: 1px solid var(--border); border-radius: 8px;
    background: #fff; cursor: crosshair;
  }}
  .mag-stage img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; user-select: none; }}

  /* Paired Legend Column */
  .legend-col {{
    display: flex; flex-direction: column; gap: 10px; border-left: 1px solid var(--border-light); padding-left: 14px;
  }}
  .legend-col-head {{
    font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em; color: var(--muted);
  }}
  .lg-card {{
    background: var(--surface-soft); border: 1px solid var(--border-light); border-left: 4px solid #6d28d9;
    border-radius: 8px; padding: 10px 12px;
  }}
  .lg-card.tag-a {{ border-left-color: #dc2626; }}
  .lg-card.tag-b {{ border-left-color: #2563eb; }}
  .lg-card-head {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 6px; }}
  .lg-tag {{ font-size: 10.5px; font-weight: 800; padding: 1px 7px; border-radius: 5px; border: 1px solid; }}
  .lg-fig {{ font-size: 12.5px; font-weight: 800; color: var(--ink); }}
  .lg-loc {{ font-size: 11.5px; color: var(--muted); font-weight: 600; }}
  .lg-body {{ font-size: 12.5px; line-height: 1.55; color: var(--ink-2); max-height: 290px; overflow-y: auto; }}
  .panel-ref {{ color: #0f172a; background: #e2e8f0; padding: 0 4px; border-radius: 3px; font-weight: 800; }}
  .no-legend {{ font-size: 12.5px; color: var(--muted); background: var(--surface-soft); padding: 12px; border-radius: 8px; border: 1px dashed var(--border); }}

  /* Clean Finding Blocks (No cramped 5-column table!) */
  .findings-section {{ padding: 16px 22px 20px; background: #fff; }}
  .section-label {{
    font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: .05em;
    color: var(--muted); margin-bottom: 10px;
  }}
  .findings-list {{ display: flex; flex-direction: column; gap: 12px; }}
  .finding-block {{
    border: 1px solid var(--border-light); border-left: 4px solid #15803d;
    border-radius: 10px; padding: 12px 15px; background: #f8fff9;
  }}
  .finding-block.status-automated {{ border-left-color: #94a3b8; background: #f8fafc; }}
  .fb-head {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }}
  .fb-cat {{ font-size: 13px; font-weight: 800; color: var(--ink); }}
  .str-tag {{ font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: .04em; }}
  .str-strong {{ color: #be123c; }} .str-moderate {{ color: #b45309; }} .str-weak {{ color: #0369a1; }} .str-info {{ color: #64748b; }}
  .op-chip {{
    background: #fff1f2; border: 1px solid #fecdd3; color: #9f1239; padding: 2px 8px;
    border-radius: 6px; font-size: 12px; font-weight: 700;
  }}
  .loc-chip {{
    background: #f1f5f9; border: 1px solid var(--border); color: var(--ink-2);
    padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 600;
  }}
  .fb-title {{ font-size: 13.5px; font-weight: 700; color: var(--ink); margin-bottom: 6px; }}
  .rev-note {{
    background: #eff6ff; border-left: 3px solid #2563eb; padding: 8px 12px;
    font-size: 13px; color: #1e293b; border-radius: 6px; margin-bottom: 7px;
  }}
  .spec-list {{ margin: 4px 0 7px 18px; padding: 0; font-size: 12.5px; color: var(--ink-2); }}
  .spec-list li {{ margin-bottom: 3px; }}
  .ev-quote {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; color: #334155;
    background: #f1f5f9; border-left: 3px solid #94a3b8; padding: 7px 10px;
    white-space: pre-wrap; word-break: break-word; max-height: 160px; overflow-y: auto; border-radius: 5px;
  }}
  .ev-chatbot {{ background: #fff1f2; border-left: 4px solid #e11d48; font-size: 13px; }}
  mark.bot-mark {{ background: #fecdd3; color: #881337; padding: 1px 4px; border-radius: 4px; font-weight: 800; }}

  /* Highlighted AI Passages */
  .ai-passages-wrap {{ display: flex; flex-direction: column; gap: 8px; margin: 8px 0; }}
  .ai-passage {{
    background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #d97706;
    border-radius: 8px; padding: 10px 13px;
  }}
  .ai-passage-head {{ display: flex; align-items: center; gap: 8px; font-size: 12px; color: #92400e; margin-bottom: 5px; }}
  .ai-score {{ background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; font-weight: 800; padding: 1px 7px; border-radius: 999px; font-size: 11px; }}
  .ai-wcnt {{ font-size: 11px; color: #b45309; font-weight: 600; }}
  .ai-passage-txt {{ margin: 0; font-size: 13px; line-height: 1.55; color: #1e293b; }}
  mark.ai-mark {{ background: #fde047; color: #713f12; padding: 1px 3px; border-radius: 3px; font-weight: 700; }}

  /* Collapsible Corroborating Automated Notes */
  details.auto-box {{
    margin-top: 14px; border: 1px dashed var(--border); border-radius: 10px; background: var(--surface-soft);
  }}
  details.auto-box summary.auto-summary {{
    padding: 9px 14px; cursor: pointer; font-size: 12.5px; font-weight: 700; color: var(--muted);
    list-style: none; display: flex; align-items: center; gap: 6px;
  }}
  details.auto-box summary.auto-summary::-webkit-details-marker {{ display: none; }}
  details.auto-box summary.auto-summary::before {{ content: "▸"; color: var(--muted); transition: transform .15s; display: inline-block; }}
  details.auto-box[open] summary.auto-summary::before {{ transform: rotate(90deg); }}
  .auto-inner {{ padding: 0 12px 12px; display: flex; flex-direction: column; gap: 10px; }}

  .empty-state {{
    display: none; text-align: center; padding: 54px 20px; background: var(--surface);
    border: 2px dashed var(--border); border-radius: 14px; color: var(--muted);
  }}
  .empty-state.show {{ display: block; }}

  /* Floating Hover Magnifying Loupe */
  .mag-loupe {{
    display: none; position: fixed; width: 270px; height: 270px; border-radius: 14px;
    border: 3px solid #38bdf8;
    box-shadow: 0 22px 54px rgba(0, 0, 0, .55), inset 0 0 0 1px rgba(255,255,255,.35);
    pointer-events: none; z-index: 95; background-repeat: no-repeat; background-color: #fff;
  }}
  .mag-loupe::before, .mag-loupe::after {{
    content: ""; position: absolute; background: rgba(56, 189, 248, .55); pointer-events: none;
  }}
  .mag-loupe::before {{ left: 50%; top: 50%; width: 18px; height: 1px; transform: translate(-50%, -50%); }}
  .mag-loupe::after {{ left: 50%; top: 50%; width: 1px; height: 18px; transform: translate(-50%, -50%); }}
  .mag-loupe-tag {{
    position: absolute; bottom: 6px; right: 8px; background: rgba(15, 23, 42, .85);
    color: #e0f2fe; font-size: 10.5px; font-weight: 700; padding: 2px 6px; border-radius: 5px;
  }}

  /* Full-Screen Pan/Zoom Inspection Lightbox */
  .lightbox {{
    display: none; position: fixed; inset: 0; z-index: 120; background: rgba(7, 11, 20, .95); flex-direction: column;
  }}
  .lightbox.open {{ display: flex; }}
  .lb-toolbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 10px 18px; background: #0f172a; border-bottom: 1px solid rgba(255,255,255,.12); color: #f8fafc;
  }}
  .lb-title {{ font-size: 13px; font-weight: 700; color: #e2e8f0; flex: 1 1 260px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .lb-btns {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
  .lb-btn {{
    padding: 5px 10px; border-radius: 7px; border: 1px solid rgba(255,255,255,.18);
    background: rgba(255,255,255,.08); color: #f8fafc; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .lb-btn:hover, .lb-btn.active {{ background: #2563eb; border-color: #2563eb; }}
  .lb-body {{ flex: 1; display: flex; min-height: 0; overflow: hidden; }}
  .lb-viewport {{
    flex: 1; overflow: hidden; position: relative; display: flex; align-items: center; justify-content: center;
    cursor: grab; user-select: none;
  }}
  .lb-viewport.dragging {{ cursor: grabbing; }}
  .lb-viewport img {{
    max-width: 94%; max-height: 92%; transform-origin: center center; transition: transform .08s ease-out;
    border-radius: 6px; box-shadow: 0 18px 50px rgba(0,0,0,.6); pointer-events: none;
  }}
  .lb-side {{
    width: 390px; max-width: 38vw; background: #111827; border-left: 1px solid rgba(255,255,255,.12);
    padding: 14px 16px; overflow-y: auto; color: #e2e8f0; font-size: 12.5px;
  }}
  .lb-side.hidden {{ display: none; }}
  .lb-side h4 {{ margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: #93c5fd; }}
  .lb-lg-card {{ background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; }}
  .lb-lg-card strong {{ color: #60a5fa; display: block; margin-bottom: 4px; }}
  .lb-lg-card p {{ margin: 0; color: #cbd5e1; line-height: 1.5; }}

  .hidden {{ display: none !important; }}
  @media (max-width: 1120px) {{
    .workspace {{ grid-template-columns: 1fr; }}
    .sidebar {{ display: none; }}
    .plate-pair-row {{ grid-template-columns: 1fr; }}
    .legend-col {{ border-left: none; border-top: 1px solid var(--border-light); padding-left: 0; padding-top: 12px; }}
  }}
  @media print {{
    .controls-shell, .sidebar, .focus-bar, .lightbox, .mag-loupe {{ display: none !important; }}
    .workspace {{ display: block; padding: 0; }}
    .paper-card {{ break-inside: avoid; box-shadow: none; }}
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="hero-inner">
    <div>
      <h1>Research-Integrity Verification Casebook</h1>
      <div class="hero-sub">
        <span>integrity v{ver}</span><span>&middot;</span><span>Generated {gen_at}</span>
      </div>
      <div class="kpi-inline">
        <span class="kpi-chip"><strong>{int(counts.get("total_papers") or len(issues))}</strong> Curated Cases</span>
        <span class="kpi-chip"><strong>{confirmed_findings}</strong> Confirmed Findings ({total_findings} total)</span>
        <span class="kpi-chip"><strong>{plates_papers}</strong> Visual Plates</span>
        <span class="kpi-chip"><strong>{int(counts.get("unreported_on_pubpeer") or 0)}</strong> Unreported on PubPeer</span>
        <span class="kpi-chip"><strong>{int(counts.get("already_on_pubpeer") or 0)}</strong> On PubPeer</span>
        <span class="kpi-chip"><strong>{inst_papers}/{len(issues)}</strong> w/ Institutions</span>
      </div>
    </div>
    <div class="data-chips">
      <a class="data-chip" href="issues.sqlite">issues.sqlite</a>
      <a class="data-chip" href="issues_papers.csv">issues_papers.csv</a>
      <a class="data-chip" href="issues_findings.csv">issues_findings.csv</a>
      <a class="data-chip" href="issues_index.json">issues_index.json</a>
      <a class="data-chip" href="CATALOG.md">CATALOG.md</a>
    </div>
  </div>
</header>

<div class="controls-shell" role="region" aria-label="Case filters and inspection tools">
  <div class="controls-inner">
    <div class="controls-row">
      <div class="search-wrap">
        <span class="search-ico" aria-hidden="true">&#128269;</span>
        <input id="searchBox" class="search-input" type="search" placeholder="Search PMC ID, DOI, title, author, institution, journal, operator, legend...">
      </div>
      <select id="fieldFilter" class="filter-select" aria-label="Filter by field">{"".join(field_opts)}</select>
      <select id="yearFilter" class="filter-select" aria-label="Filter by year">{"".join(year_opts)}</select>
      <select id="ppFilter" class="filter-select" aria-label="Filter by PubPeer">
        <option value="all">PubPeer: All</option>
        <option value="unreported">PubPeer: Unreported (0)</option>
        <option value="already_on_pubpeer">PubPeer: Discussed</option>
      </select>
      <select id="sortOrder" class="filter-select" aria-label="Sort cases">
        <option value="default">Sort: Default</option>
        <option value="cites_desc">Sort: Most Cited</option>
        <option value="jif_desc">Sort: Highest 2-yr IF</option>
        <option value="conf_desc">Sort: Most Confirmed</option>
        <option value="year_desc">Sort: Newest First</option>
      </select>
      <div class="seg-ctrl" title="Switch between stacked list and single-case focus view">
        <span>View</span>
        <button type="button" class="js-view-mode active" data-view="list">All</button>
        <button type="button" class="js-view-mode" data-view="focus">Focus (1)</button>
      </div>
      <div class="seg-ctrl" title="Hover magnifying glass over comparison plates">
        <span>&#128270; Loupe</span>
        <button type="button" class="js-loupe-zoom" data-zoom="0">Off</button>
        <button type="button" class="js-loupe-zoom active" data-zoom="2.5">2.5&times;</button>
        <button type="button" class="js-loupe-zoom" data-zoom="4">4&times;</button>
        <button type="button" class="js-loupe-zoom" data-zoom="6">6&times;</button>
      </div>
      <button type="button" id="resetFiltersBtn" class="reset-btn">Reset</button>
    </div>
    <div class="controls-row filter-pills" id="catPills">
      <span class="pill-row-lbl">Confirmed Issues:</span>
      {"".join(primary_buttons)}
      <span id="visCount" class="visible-count"></span>
    </div>
    {corr_row_html}
  </div>
</div>

<div class="workspace">
  <aside class="sidebar" aria-label="Case navigator">
    <div class="sidebar-head">
      <span>Case Index</span>
      <span id="navCount">{len(issues)}</span>
    </div>
    <div class="sidebar-list" id="navList">
      {"".join(nav_items)}
    </div>
  </aside>

  <div>
    <div id="focusBar" class="focus-bar">
      <button type="button" id="focusPrev" class="focus-btn">&larr; Previous Case</button>
      <span id="focusLabel" style="font-size:13px;font-weight:700"></span>
      <button type="button" id="focusNext" class="focus-btn">Next Case &rarr;</button>
    </div>
    <main id="cards">
      {"".join(cards_html_list)}
    </main>
    <div id="emptyState" class="empty-state">
      <strong>No cases match the current filter combination.</strong><br>
      Try clearing the search box or clicking <em>Reset</em>.
    </div>
  </div>
</div>

<div id="magLoupe" class="mag-loupe" aria-hidden="true"><span id="magLoupeTag" class="mag-loupe-tag">2.5&times;</span></div>

<div id="lightbox" class="lightbox" role="dialog" aria-modal="true" aria-label="Full-screen plate inspector">
  <div class="lb-toolbar">
    <div id="lbTitle" class="lb-title"></div>
    <div class="lb-btns">
      <button type="button" class="lb-btn" id="lbPrev">&larr; Prev</button>
      <button type="button" class="lb-btn" id="lbNext">Next &rarr;</button>
      <button type="button" class="lb-btn" id="lbZoomOut">&minus;</button>
      <button type="button" class="lb-btn" id="lbZoomFit">Fit</button>
      <button type="button" class="lb-btn" id="lbZoom2">2&times;</button>
      <button type="button" class="lb-btn" id="lbZoom4">4&times;</button>
      <button type="button" class="lb-btn" id="lbZoomIn">+</button>
      <button type="button" class="lb-btn active" id="lbToggleLegend">Legends</button>
      <button type="button" class="lb-btn" id="lbClose">Close (Esc)</button>
    </div>
  </div>
  <div class="lb-body">
    <div id="lbViewport" class="lb-viewport">
      <img id="lbImg" src="" alt="">
    </div>
    <aside id="lbSide" class="lb-side">
      <h4>Exact Paired Figure Legend(s)</h4>
      <div id="lbLegends"></div>
    </aside>
  </div>
</div>

<script>
(() => {{
  const PLATE_REG = {reg_json};
  let activeGroup = 'all';
  let activeMode = 'confirmed';
  let activeIsVisual = true;
  let viewMode = 'list';          // 'list' | 'focus'
  let focusIndex = 0;
  let matchedCards = [];
  let loupeZoom = 2.5;

  const cardsContainer = document.getElementById('cards');
  const navList = document.getElementById('navList');
  const navCount = document.getElementById('navCount');
  const searchBox = document.getElementById('searchBox');
  const fieldFilter = document.getElementById('fieldFilter');
  const yearFilter = document.getElementById('yearFilter');
  const ppFilter = document.getElementById('ppFilter');
  const sortOrder = document.getElementById('sortOrder');
  const visCount = document.getElementById('visCount');
  const emptyState = document.getElementById('emptyState');
  const focusBar = document.getElementById('focusBar');
  const focusLabel = document.getElementById('focusLabel');
  const focusPrev = document.getElementById('focusPrev');
  const focusNext = document.getElementById('focusNext');

  function applySort() {{
    const mode = sortOrder.value;
    const cards = Array.from(cardsContainer.querySelectorAll('.paper-card'));
    cards.sort((a, b) => {{
      if (mode === 'cites_desc') return Number(b.dataset.cites) - Number(a.dataset.cites) || Number(a.dataset.idx) - Number(b.dataset.idx);
      if (mode === 'jif_desc') return Number(b.dataset.jif) - Number(a.dataset.jif) || Number(a.dataset.idx) - Number(b.dataset.idx);
      if (mode === 'conf_desc') return Number(b.dataset.conf) - Number(a.dataset.conf) || Number(a.dataset.idx) - Number(b.dataset.idx);
      if (mode === 'year_desc') return Number(b.dataset.yrnum) - Number(a.dataset.yrnum) || Number(a.dataset.idx) - Number(b.dataset.idx);
      return Number(a.dataset.idx) - Number(b.dataset.idx);
    }});
    const frag = document.createDocumentFragment();
    const navBySlug = {{}};
    navList.querySelectorAll('.nav-item').forEach(n => {{ navBySlug[n.dataset.slug] = n; }});
    const navFrag = document.createDocumentFragment();
    cards.forEach(c => {{
      frag.appendChild(c);
      if (navBySlug[c.dataset.slug]) navFrag.appendChild(navBySlug[c.dataset.slug]);
    }});
    cardsContainer.appendChild(frag);
    navList.appendChild(navFrag);
  }}

  function renderViewVisibility() {{
    const isFocus = viewMode === 'focus' && matchedCards.length > 0;
    focusBar.classList.toggle('show', isFocus);
    if (isFocus) {{
      focusIndex = Math.max(0, Math.min(matchedCards.length - 1, focusIndex));
      matchedCards.forEach((c, idx) => c.classList.toggle('hidden', idx !== focusIndex));
      const curSlug = matchedCards[focusIndex].dataset.slug;
      focusLabel.textContent = `Case ${{focusIndex + 1}} of ${{matchedCards.length}} (${{curSlug}})`;
      focusPrev.disabled = focusIndex <= 0;
      focusNext.disabled = focusIndex >= matchedCards.length - 1;
      navList.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.slug === curSlug));
    }} else {{
      matchedCards.forEach(c => c.classList.remove('hidden'));
      navList.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    }}
  }}

  function applyFilters() {{
    const q = (searchBox.value || '').trim().toLowerCase();
    const pp = ppFilter.value;
    const fld = fieldFilter.value;
    const yr = yearFilter.value;
    const showingAutoGroup = activeMode === 'all' && activeGroup !== 'all';

    let total = 0;
    matchedCards = [];
    const visibleSlugs = new Set();

    document.querySelectorAll('.paper-card').forEach(card => {{
      total++;
      const groupList = (activeMode === 'confirmed' && activeGroup !== 'all')
        ? (card.dataset.confGroups || '').split(',').filter(Boolean)
        : (card.dataset.allGroups || '').split(',').filter(Boolean);
      const matchesGroup = activeGroup === 'all' || groupList.includes(activeGroup);
      const matchesPP = pp === 'all' || card.dataset.pubpeer === pp;
      const matchesField = fld === 'all' || card.dataset.field === fld;
      const matchesYear = yr === 'all' || card.dataset.year === yr;
      const matchesQ = !q || (card.dataset.search || '').includes(q);

      const onlyOpen = activeGroup === 'all' && !card.dataset.confGroups;  // nothing confirmed for this paper
      let confVisible = 0;
      let autoVisible = 0;
      card.querySelectorAll('.finding-block').forEach(blk => {{
        const grpOk = activeGroup === 'all' || blk.dataset.group === activeGroup;
        if (blk.dataset.status === 'confirmed') {{
          const show = grpOk && !showingAutoGroup;
          blk.classList.toggle('hidden', !show);
          if (show) confVisible++;
        }} else {{
          const show = activeGroup === 'all' || grpOk;
          blk.classList.toggle('hidden', !show);
          if (show) autoVisible++;
        }}
      }});

      // Show/open corroborating automated drawer automatically when filtering by an automated signal (e.g. LLM-Style Prose)
      const autoBox = card.querySelector('details.auto-box');
      if (autoBox) {{
        autoBox.classList.toggle('hidden', autoVisible === 0);
        autoBox.open = showingAutoGroup || onlyOpen;
      }}
      const confLbl = card.querySelector('.section-label');
      if (confLbl) confLbl.classList.toggle('hidden', confVisible === 0);

      // Collapse unrelated image plates automatically when filtering by a non-visual category
      const visZone = card.querySelector('details.visual-zone');
      if (visZone) visZone.open = activeIsVisual;

      const hasMatchingFinding = showingAutoGroup || onlyOpen ? autoVisible > 0 : confVisible > 0;
      const showCard = matchesGroup && matchesPP && matchesField && matchesYear && matchesQ && hasMatchingFinding;
      card.classList.toggle('hidden', !showCard);
      if (showCard) {{
        matchedCards.push(card);
        visibleSlugs.add(card.dataset.slug);
      }}
    }});

    navList.querySelectorAll('.nav-item').forEach(btn => {{
      btn.classList.toggle('hidden', !visibleSlugs.has(btn.dataset.slug));
    }});

    visCount.textContent = `Showing ${{matchedCards.length}} of ${{total}} cases`;
    navCount.textContent = String(matchedCards.length);
    emptyState.classList.toggle('show', matchedCards.length === 0);
    focusIndex = 0;
    renderViewVisibility();
  }}

  function handlePillClick(ev) {{
    const btn = ev.target.closest('.filter-btn');
    if (!btn) return;
    activeGroup = btn.dataset.group || 'all';
    activeMode = btn.dataset.mode || 'confirmed';
    activeIsVisual = btn.dataset.visual !== '0';
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.toggle('active', b === btn));
    applyFilters();
  }}

  document.getElementById('catPills').addEventListener('click', handlePillClick);
  const corrEl = document.getElementById('corrPills');
  if (corrEl) corrEl.addEventListener('click', handlePillClick);

  searchBox.addEventListener('input', applyFilters);
  [fieldFilter, yearFilter, ppFilter].forEach(el => el.addEventListener('change', applyFilters));
  sortOrder.addEventListener('change', () => {{ applySort(); applyFilters(); }});

  document.querySelectorAll('.js-view-mode').forEach(btn => {{
    btn.addEventListener('click', () => {{
      viewMode = btn.dataset.view || 'list';
      document.querySelectorAll('.js-view-mode').forEach(b => b.classList.toggle('active', b === btn));
      renderViewVisibility();
    }});
  }});

  focusPrev.addEventListener('click', () => {{ if (focusIndex > 0) {{ focusIndex--; renderViewVisibility(); window.scrollTo(0, 0); }} }});
  focusNext.addEventListener('click', () => {{ if (focusIndex < matchedCards.length - 1) {{ focusIndex++; renderViewVisibility(); window.scrollTo(0, 0); }} }});

  navList.addEventListener('click', ev => {{
    const btn = ev.target.closest('.nav-item');
    if (!btn) return;
    const slug = btn.dataset.slug;
    const idx = matchedCards.findIndex(c => c.dataset.slug === slug);
    if (idx < 0) return;
    if (viewMode === 'focus') {{
      focusIndex = idx;
      renderViewVisibility();
      window.scrollTo({{ top: 0, behavior: 'smooth' }});
    }} else {{
      navList.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n === btn));
      matchedCards[idx].scrollIntoView({{ behavior: 'smooth', block: 'start' }});
    }}
  }});

  document.getElementById('resetFiltersBtn').addEventListener('click', () => {{
    searchBox.value = '';
    fieldFilter.value = 'all';
    yearFilter.value = 'all';
    ppFilter.value = 'all';
    sortOrder.value = 'default';
    activeGroup = 'all';
    activeMode = 'confirmed';
    activeIsVisual = true;
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.toggle('active', b.dataset.group === 'all'));
    applySort();
    applyFilters();
  }});

  // Hover Magnifier Loupe
  const loupe = document.getElementById('magLoupe');
  const loupeTag = document.getElementById('magLoupeTag');

  document.querySelectorAll('.js-loupe-zoom').forEach(btn => {{
    btn.addEventListener('click', () => {{
      loupeZoom = parseFloat(btn.dataset.zoom || '0');
      document.querySelectorAll('.js-loupe-zoom').forEach(b => b.classList.toggle('active', b === btn));
      loupeTag.textContent = `${{loupeZoom}}×`;
      if (loupeZoom <= 0) loupe.style.display = 'none';
    }});
  }});

  function positionLoupe(img, ev) {{
    if (loupeZoom <= 0) {{ loupe.style.display = 'none'; return; }}
    const rect = img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (x < 0 || y < 0 || x > rect.width || y > rect.height) {{ loupe.style.display = 'none'; return; }}
    const lw = 270, lh = 270;
    loupe.style.backgroundImage = `url("${{img.src}}")`;
    loupe.style.backgroundSize = `${{rect.width * loupeZoom}}px ${{rect.height * loupeZoom}}px`;
    loupe.style.backgroundPosition = `${{-(x * loupeZoom - lw / 2)}}px ${{-(y * loupeZoom - lh / 2)}}px`;
    loupeTag.textContent = `${{loupeZoom}}×`;
    let left = ev.clientX + 24;
    let top = ev.clientY - lh / 2;
    if (left + lw + 12 > window.innerWidth) left = ev.clientX - lw - 24;
    if (top < 12) top = 12;
    if (top + lh + 12 > window.innerHeight) top = window.innerHeight - lh - 12;
    loupe.style.left = `${{left}}px`;
    loupe.style.top = `${{top}}px`;
    loupe.style.display = 'block';
  }}

  cardsContainer.addEventListener('mousemove', ev => {{
    const img = ev.target.closest('.plate-img');
    if (img) positionLoupe(img, ev);
    else loupe.style.display = 'none';
  }});
  cardsContainer.addEventListener('mouseleave', () => {{ loupe.style.display = 'none'; }});
  window.addEventListener('scroll', () => {{ loupe.style.display = 'none'; }}, {{ passive: true }});

  // Fullscreen Pan/Zoom Lightbox
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lbImg');
  const lbTitle = document.getElementById('lbTitle');
  const lbViewport = document.getElementById('lbViewport');
  const lbSide = document.getElementById('lbSide');
  const lbLegends = document.getElementById('lbLegends');
  const lbPrev = document.getElementById('lbPrev');
  const lbNext = document.getElementById('lbNext');

  let lbSlug = null, lbIdx = 0, lbScale = 1, lbTx = 0, lbTy = 0;
  let dragging = false, dragStartX = 0, dragStartY = 0, startTx = 0, startTy = 0;

  function updateLbTransform() {{
    lbImg.style.transform = `translate(${{lbTx}}px, ${{lbTy}}px) scale(${{lbScale}})`;
  }}
  function setLbZoom(z) {{
    lbScale = Math.max(0.5, Math.min(8, z));
    if (lbScale <= 1.01) {{ lbTx = 0; lbTy = 0; }}
    updateLbTransform();
  }}
  function renderLightbox() {{
    const rec = PLATE_REG[lbSlug];
    if (!rec || !rec.plates.length) return;
    lbIdx = (lbIdx + rec.plates.length) % rec.plates.length;
    const item = rec.plates[lbIdx];
    lbImg.src = item.src;
    lbImg.alt = item.cap;
    lbTitle.textContent = `${{item.cap}} — ${{rec.title}}`;
    lbPrev.disabled = rec.plates.length <= 1;
    lbNext.disabled = rec.plates.length <= 1;
    lbScale = 1; lbTx = 0; lbTy = 0;
    updateLbTransform();

    lbLegends.innerHTML = '';
    const lgs = item.legends || [];
    if (lgs.length) {{
      lgs.forEach(lg => {{
        const div = document.createElement('div');
        div.className = 'lb-lg-card';
        const st = document.createElement('strong');
        st.textContent = `[${{lg.tag}}] ${{lg.label}}` + (lg.meta ? ` (${{lg.meta}})` : '');
        const p = document.createElement('p');
        p.textContent = lg.text || '';
        div.appendChild(st);
        div.appendChild(p);
        lbLegends.appendChild(div);
      }});
    }} else {{
      const p = document.createElement('p');
      p.textContent = 'No extracted figure legend available for this plate.';
      lbLegends.appendChild(p);
    }}
  }}
  function openLightbox(slug, idx) {{
    loupe.style.display = 'none';
    lbSlug = slug;
    lbIdx = Number(idx) || 0;
    renderLightbox();
    lb.classList.add('open');
  }}
  function closeLightbox() {{
    lb.classList.remove('open');
    lbSlug = null;
  }}

  cardsContainer.addEventListener('click', ev => {{
    const btn = ev.target.closest('.js-open-lb');
    if (btn) {{ openLightbox(btn.dataset.slug, btn.dataset.idx); return; }}
    const img = ev.target.closest('.plate-img');
    if (img) openLightbox(img.dataset.slug, img.dataset.idx);
  }});

  document.getElementById('lbClose').addEventListener('click', closeLightbox);
  lbPrev.addEventListener('click', () => {{ lbIdx--; renderLightbox(); }});
  lbNext.addEventListener('click', () => {{ lbIdx++; renderLightbox(); }});
  document.getElementById('lbZoomIn').addEventListener('click', () => setLbZoom(lbScale * 1.4));
  document.getElementById('lbZoomOut').addEventListener('click', () => setLbZoom(lbScale / 1.4));
  document.getElementById('lbZoomFit').addEventListener('click', () => setLbZoom(1));
  document.getElementById('lbZoom2').addEventListener('click', () => setLbZoom(2));
  document.getElementById('lbZoom4').addEventListener('click', () => setLbZoom(4));
  document.getElementById('lbToggleLegend').addEventListener('click', ev => {{
    lbSide.classList.toggle('hidden');
    ev.currentTarget.classList.toggle('active', !lbSide.classList.contains('hidden'));
  }});

  lbViewport.addEventListener('wheel', ev => {{
    ev.preventDefault();
    setLbZoom(lbScale * (ev.deltaY < 0 ? 1.2 : 0.84));
  }}, {{ passive: false }});
  lbViewport.addEventListener('mousedown', ev => {{
    dragging = true; dragStartX = ev.clientX; dragStartY = ev.clientY; startTx = lbTx; startTy = lbTy;
    lbViewport.classList.add('dragging');
  }});
  window.addEventListener('mousemove', ev => {{
    if (!dragging) return;
    lbTx = startTx + (ev.clientX - dragStartX);
    lbTy = startTy + (ev.clientY - dragStartY);
    updateLbTransform();
  }});
  window.addEventListener('mouseup', () => {{ dragging = false; lbViewport.classList.remove('dragging'); }});

  document.addEventListener('keydown', ev => {{
    if (lb.classList.contains('open')) {{
      if (ev.key === 'Escape') closeLightbox();
      else if (ev.key === 'ArrowLeft') {{ lbIdx--; renderLightbox(); }}
      else if (ev.key === 'ArrowRight') {{ lbIdx++; renderLightbox(); }}
      else if (ev.key === '+' || ev.key === '=') setLbZoom(lbScale * 1.3);
      else if (ev.key === '-') setLbZoom(lbScale / 1.3);
      else if (ev.key === '0') setLbZoom(1);
    }} else if (viewMode === 'focus' && document.activeElement !== searchBox) {{
      if (ev.key === 'ArrowLeft' && focusIndex > 0) {{ focusIndex--; renderViewVisibility(); window.scrollTo(0, 0); }}
      else if (ev.key === 'ArrowRight' && focusIndex < matchedCards.length - 1) {{ focusIndex++; renderViewVisibility(); window.scrollTo(0, 0); }}
    }}
  }});

  applyFilters();
}})();
</script>
</body>
</html>
"""
