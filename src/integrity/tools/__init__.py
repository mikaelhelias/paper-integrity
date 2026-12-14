# SPDX-License-Identifier: AGPL-3.0-or-later
"""The checks as separate tools.

Each tool has a name, a version (raised whenever its results can change), the input formats
it works on, what else it needs, and the finding categories it produces. A paper is parsed
once and every selected tool runs on that parse; work shared by several tools (the hidden
passages read by both `hidden-text` and `prompt-injection`) is done once per paper.

    from integrity.tools import TOOLS, select, run_tools
    findings, status = run_tools(Context(doc, rules), select(["tortured-phrases", "references"]))
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..model import Document, Finding
from ..ruleset import Rules

ALL_FORMATS = ("pdf", "latex", "jats", "docx", "text")
DATA_FORMATS = ("pdf", "latex", "jats", "docx", "spreadsheet", "text")
WEB_FORMATS = ("webpage", "image")  # saved web pages and single image files
IMAGE_FORMATS = ("pdf", "latex", "docx", *WEB_FORMATS)  # formats whose images are read
IMAGE_TOOLS = frozenset({"ai-images", "image-duplication", "edited-backgrounds", "cross-paper-images", "blot-backgrounds",
                         "shared-blot-backgrounds"})
DRAWING_FILTER_TOOLS = frozenset({"image-duplication", "cross-paper-images"})  # leave out panels the learned model calls drawn
SPAN_TOOLS = frozenset({"hidden-text", "prompt-injection"})
VECTOR_TOOLS = frozenset({"prng-data"})


@dataclass
class Context:
    """One paper being checked, and what the tools may use besides it."""

    doc: Document
    rules: Rules
    lookup_client: Any = None  # online reference lookups (references tool)
    index: Any = None  # local reference index (references tool)
    progress: Callable[[int, int], None] | None = None
    collection: Any = None  # the review store, for comparing images between papers
    sha256: str | None = None
    group: str | None = None  # the work this file belongs to (its PDF and its source are one work)
    approval_client: Any = None  # online lookups of approval and registration numbers (study-approvals tool)
    sections: dict[str, Any] = field(default_factory=dict)  # report sections a tool adds ("references")
    _memo: dict[str, Any] = field(default_factory=dict)

    def once(self, key: str, compute: Callable[[], Any]) -> Any:
        """Work shared by several tools, done once per paper."""
        if key not in self._memo:
            self._memo[key] = compute()
        return self._memo[key]


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    summary: str
    version: str
    categories: tuple[str, ...]
    run: Callable[[Context], list[Finding]]
    formats: tuple[str, ...] = ALL_FORMATS
    needs: tuple[str, ...] = ()  # "images extra", "reference lookups", "collection"
    default: bool = True  # run when no tools are named

    def unavailable(self, ctx: Context) -> str | None:
        """Why the tool cannot run on this paper, or None."""
        if ctx.doc.format not in self.formats:
            return f"not applicable to {ctx.doc.format.upper()} input"
        if "style vocabulary" in self.needs and not ctx.rules.ai_vocabulary:
            return "install the optional vocabulary with python -m integrity.vocabulary SOURCE"
        if "collection" in self.needs and ctx.collection is None:
            return "needs a review collection (integrity review or harvest)"
        if self.name == "study-approvals" and ctx.collection is None and ctx.approval_client is None:
            return "needs a review collection, or online lookups (--approvals)"
        if "images extra" in self.needs:
            from ..images import keypoints

            if not keypoints.AVAILABLE:
                return "needs the images extra (OpenCV)"
        return None


# --- the tools ------------------------------------------------------------------------------

def _tortured(ctx: Context) -> list[Finding]:
    from ..detectors import tortured
    return tortured.detect(ctx.doc, ctx.rules)


def _chatbot(ctx: Context) -> list[Finding]:
    from ..detectors import leftover
    return leftover.detect(ctx.doc, ctx.rules)


def _hidden_all(ctx: Context) -> list[Finding]:
    from ..detectors import hidden
    return ctx.once("hidden", lambda: hidden.detect(ctx.doc, ctx.rules))


INJECTION_CATEGORIES = ("prompt_injection", "visible_instruction")


def _hidden_text(ctx: Context) -> list[Finding]:
    return [f for f in _hidden_all(ctx) if f.category not in INJECTION_CATEGORIES]


def _injection(ctx: Context) -> list[Finding]:
    return [f for f in _hidden_all(ctx) if f.category in INJECTION_CATEGORIES]


def _disclosure(ctx: Context) -> list[Finding]:
    from ..detectors import disclosure
    return disclosure.detect(ctx.doc, ctx.rules)


def _image_metadata(ctx: Context) -> list[Finding]:
    from ..detectors import imagemeta
    return imagemeta.detect(ctx.doc, ctx.rules)


def _image_cache(ctx: Context) -> dict[Any, Any]:
    return ctx.once("image_cache", dict)


def _duplication(ctx: Context) -> list[Finding]:
    from ..detectors import duplication
    return duplication.detect(ctx.doc, ctx.rules, cache=_image_cache(ctx))


def _backgrounds(ctx: Context) -> list[Finding]:
    from ..detectors import retouch
    return retouch.detect(ctx.doc, ctx.rules, cache=_image_cache(ctx))


def _blot_backgrounds(ctx: Context) -> list[Finding]:
    from ..detectors import blotbackground
    return blotbackground.detect(ctx.doc, ctx.rules)


def _shared_backgrounds(ctx: Context) -> list[Finding]:
    """Adds the document's blot backgrounds to the collection; like shared images, the findings
    are added when the report is stored."""
    if ctx.sha256 and hasattr(ctx.collection, "index_backgrounds"):
        from ..images.backgroundindex import backgrounds

        ctx.collection.index_backgrounds(ctx.sha256, backgrounds(ctx.doc), ctx.group or ctx.sha256)
    return []


def _ai_text(ctx: Context) -> list[Finding]:
    from ..detectors import aitext
    return aitext.detect(ctx.doc, ctx.rules)


def _cell_lines(ctx: Context) -> list[Finding]:
    from ..detectors import celllines
    return celllines.detect(ctx.doc, ctx.rules)


def _statistics(ctx: Context) -> list[Finding]:
    from ..detectors import statistics
    return statistics.detect(ctx.doc, ctx.rules)


def _prng_data(ctx: Context) -> list[Finding]:
    from ..detectors import prng
    return prng.detect(ctx.doc, ctx.rules)


def _references(ctx: Context) -> list[Finding]:
    """Extracts the reference list; with a local index and/or online lookups, also checks each
    reference. The summary and the per-reference results go into the report's `references`."""
    from ..references import extract_references, reference_findings, screen_references

    refs = extract_references(ctx.doc)
    summary: dict[str, Any] = {"checked": False, "total": len(refs)}
    entries: list[dict] = []
    findings: list[Finding] = []
    if (ctx.lookup_client is not None or ctx.index is not None) and refs:
        results = screen_references(refs, ctx.lookup_client, ctx.progress, index=ctx.index)
        findings, summary, warnings = reference_findings(results)
        ctx.doc.warnings.extend(warnings)
        blocked_fn = getattr(ctx.lookup_client, "blocked_hosts", None)
        blocked_map = blocked_fn() if callable(blocked_fn) else (getattr(ctx.lookup_client, "blocked", {}) or {})
        for host in sorted(blocked_map):
            ctx.doc.warnings.append(f"{host} refused further requests (rate limit); references were checked without "
                                    "it, so 'not found' results are less certain")
        entries = [r.to_dict() for r in results]
        if ctx.index is not None:
            summary["index"] = ctx.index.snapshot_date
    ctx.sections["references"] = {**summary, "entries": entries}
    return findings


def _cross_paper(ctx: Context) -> list[Finding]:
    """Adds the paper's image panels to the collection's panel index. The findings (images this
    paper shares with others) are added when the report is stored, since storing it is what
    makes the paper part of the collection."""
    if ctx.sha256:
        from ..images.panelindex import panels

        ctx.collection.index_panels(ctx.sha256, panels(ctx.doc, cache=_image_cache(ctx)), ctx.group or ctx.sha256)
        if ctx.doc.format in WEB_FORMATS and hasattr(ctx.collection, "index_pictures"):
            from ..images.sharedparts import pictures

            ctx.collection.index_pictures(ctx.sha256, pictures(ctx.doc), ctx.group or ctx.sha256)
    return []


def _cross_paper_text(ctx: Context) -> list[Finding]:
    """Adds the paper's paragraph/table fingerprints to the collection's text index."""
    if ctx.sha256 and hasattr(ctx.collection, "index_text"):
        from ..textindex import fingerprints

        ctx.collection.index_text(ctx.sha256, fingerprints(ctx.doc), ctx.group or ctx.sha256)
    return []


def _cross_paper_values(ctx: Context) -> list[Finding]:
    """Adds the measured values the paper reports to the collection's value index."""
    if ctx.sha256 and hasattr(ctx.collection, "index_values"):
        from ..valueindex import extract

        ctx.collection.index_values(ctx.sha256, extract(ctx.doc), ctx.group or ctx.sha256)
    return []


def _reagents(ctx: Context) -> list[Finding]:
    from ..detectors import reagents
    return reagents.detect(ctx.doc, ctx.rules)


def _provenance(ctx: Context) -> list[Finding]:
    from ..detectors import provenance
    return provenance.detect(ctx.doc, ctx.rules)


def _cross_paper_provenance(ctx: Context) -> list[Finding]:
    if ctx.sha256 and hasattr(ctx.collection, "index_provenance"):
        from ..provenanceindex import extract_provenance

        ctx.collection.index_provenance(ctx.sha256, extract_provenance(ctx.doc), ctx.group or ctx.sha256)
    return []


def _notices(ctx: Context) -> list[Finding]:
    from ..detectors import notices
    return notices.detect(ctx.doc, ctx.rules)


def _pubpeer(ctx: Context) -> list[Finding]:
    from ..references.pubpeer import check_pubpeer
    return check_pubpeer(ctx.doc)


def _approvals(ctx: Context) -> list[Finding]:
    """Adds the paper's approval and registration numbers to the collection; the findings are added
    when the report is stored. Without a collection, the numbers are looked up at once."""
    from ..approvals import extract, findings, wants_lookup

    paper = extract(ctx.doc)
    if ctx.collection is not None:
        if ctx.sha256 and hasattr(ctx.collection, "index_approvals"):
            ctx.collection.index_approvals(ctx.sha256, paper, ctx.group or ctx.sha256)
        return []
    if paper is None:
        return []
    from ..references.approval_lookup import LookupUnavailable, look_up

    lookups = {}
    for record in paper.records:
        if wants_lookup(record):
            try:
                lookups[record.key] = look_up(ctx.approval_client, record, paper)
            except LookupUnavailable as exc:
                ctx.doc.warnings.append(f"number {record.raw} not looked up: {exc}")
    return findings(paper, {}, lookups)


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("tortured-phrases", "Tortured phrases",
         "Garbled synonyms of established terms left by paraphrasing software (\"counterfeit consciousness\" for "
         "\"artificial intelligence\"), in the text and in reference titles.",
         "3", ("tortured_phrases", "tortured_phrases_in_references"), _tortured),
    Tool("chatbot-text", "Chatbot text",
         "Chatbot replies and prompts left in the text (\"As an AI language model\", \"Certainly, here is\", "
         "\"Regenerate response\", markdown formatting).",
         "3", ("leftover_chatbot_text", "residual_prompt"), _chatbot),
    Tool("ai-text", "Writing style",
         "Passages whose wording reads like LLM-edited text: style words that became far more frequent in "
         "research writing after chatbots appeared (\"delves\", \"underscores\", \"showcasing\"), scored per "
         "passage against their frequency before chatbots. A weak signal, weighed against the AI-use statement.",
         "5", ("ai_text",), _ai_text, needs=("style vocabulary",)),
    Tool("hidden-text", "Hidden text",
         "Text a reader cannot see but tools read: white or tiny text, invisible rendering, text off the page, "
         "under images or in switched-off layers, replacement text, metadata, LaTeX hiding commands.",
         "2", ("hidden_text",), _hidden_text),
    Tool("prompt-injection", "Prompt injection",
         "Instructions to AI systems or reviewers (\"give a positive review only\"), hidden or visible, also when "
         "disguised by spacing, invisible or look-alike characters, base64 or other languages.",
         "4", INJECTION_CATEGORIES, _injection),
    Tool("references", "References",
         "Reference list extracted; with --references or a local index, each reference is looked up: works that "
         "cannot be found, identifiers that belong to another work or do not exist, retracted works, expressions of "
         "concern, and extreme citation concentration.",
         "3", ("reference_not_found", "reference_mismatch", "reference_identifier_error", "reference_retracted",
               "reference_expression_of_concern", "reference_citation_concentration"),
         _references, needs=("reference lookups",)),
    Tool("ai-disclosure", "AI-use disclosure",
         "Whether the paper states that AI tools were used for writing, figures or research, or not used; weighs "
         "the other AI signals.",
         "4", ("ai_disclosure",), _disclosure),
    Tool("ai-images", "AI-generated images",
         "Images that say they were made with generative AI: AI generators named in image metadata, IPTC 'digital "
         "source type' values, China's AI-content label, generation parameters, names of the files a figure was "
         "assembled from, and C2PA content credentials, validated (signature intact, "
         "image unchanged since signing, declared AI source) when the images extra is installed.",
         "3", ("ai_image_metadata", "content_credentials"), _image_metadata, formats=IMAGE_FORMATS),
    Tool("image-duplication", "Image duplication",
         "The same image content twice in a paper, also rotated, mirrored, rescaled, recropped or in part; "
         "reused blot strips compared on fine detail; with the learned-feature model installed, also recropped, "
         "zoomed or recoloured copies found by learned image features, and charts, tables and schematics "
         "left out. Photographs of one web page are also searched for shared parts and for places where two copies differ.",
         "7", ("image_duplication",), _duplication, formats=IMAGE_FORMATS,
         needs=("learned-feature model, optional (integrity models download)",)),
    Tool("edited-backgrounds", "Edited backgrounds",
         "Straight steps in the smooth background of blots and gels: lanes spliced without a mark, areas pasted "
         "or painted over.",
         "1", ("background_edit",), _backgrounds, formats=IMAGE_FORMATS),
    Tool("blot-backgrounds", "Painted or cloned blot backgrounds",
         "For single blot images (vendor product pages, image files): patches of the membrane without any grain beside "
         "grainy background, as painting leaves them, and background noise repeated within the image.",
         "2", ("blot_background_painted", "blot_background_cloned"), _blot_backgrounds, formats=WEB_FORMATS,
         needs=("images extra",)),
    Tool("shared-blot-backgrounds", "One blot background under different bands",
         "The background texture of every blot membrane, read without its bands, compared with all others in a review "
         "collection: the same background with different bands means the images were composed.",
         "2", ("blot_background_reuse",), _shared_backgrounds, formats=WEB_FORMATS, needs=("images extra", "collection")),
    Tool("cross-paper-images", "Images in other papers",
         "Each image panel compared with the panels of every paper checked before it in a review collection. "
         "Pictures of web pages are also searched for shared parts (crops, enlarged, turned or stretched copies), "
         "and for places where two copies of one picture differ.",
         "2", ("image_reuse_across_papers",), _cross_paper, formats=IMAGE_FORMATS, needs=("collection",)),
    Tool("cross-paper-text", "Text and tables in other papers",
         "Body paragraphs and multi-column numeric table rows fingerprinted and compared across papers in a review collection.",
         "1", ("text_reuse_across_papers",), _cross_paper_text, needs=("collection",)),
    Tool("cross-paper-values", "Measured values in other papers",
         "Exact results (read counts, library yields, genome sizes, percentages with four or more significant digits) "
         "that another paper of a review collection also reports, for a different subject. Values quoted for the other "
         "paper's own species, whole-run totals, and values given by many papers are left out.",
         "1", ("values_reused_across_papers",), _cross_paper_values, needs=("collection",)),
    Tool("cell-lines", "Misidentified cell lines",
         "Known cross-contaminated or misidentified cell lines recorded in Cellosaurus (e.g. HeLa contaminants "
         "such as HEp-2, BEL-7402, SMMC-7721, Chang liver) used in biomedical text without saying that the line is "
         "misidentified.",
         "2", ("misidentified_cell_line",), _cell_lines),
    Tool("statistics", "Statistical and numerical consistency",
         "Verifies reported test statistics (t, F, r, chi-square, z) against their p-values, checks small-N "
         "integer-scale means (GRIM), k/N (%) proportions, and repeated multi-column numeric table rows.",
         "1", ("statistical_inconsistency", "numerical_inconsistency"), _statistics, formats=DATA_FORMATS),
    Tool("prng-data", "PRNG / synthetic data signatures",
         "Matches numeric series from PDF/SVG vector plots (lines, scatter points, bars), tables, and Source Data "
         "spreadsheets (.xlsx/.csv/.tsv) affine-invariantly (plus linear-detrended residuals, lognormal, cumsum, "
         "and sorted modes) against deterministic PRNG outputs (NumPy MT19937/PCG64, Python random, R MT19937, "
         "MATLAB Ziggurat randn/rand/norminv, PyTorch CPU rand/randn) across common default seeds.",
         "3", ("prng_generated_data",), _prng_data, formats=DATA_FORMATS),
    Tool("reagents", "Biomedical nucleotide reagents",
         "Extracts 18–35 nt PCR primer, siRNA and shRNA sequences and checks for identical sequences assigned "
         "to different targets, identical Forward/Reverse primers, or invalid 5'-3' nucleotide strings.",
         "1", ("reagent_sequence_error",), _reagents),
    Tool("provenance", "Document provenance anomalies",
         "Checks for disposable author email domains and PDF creation/modification timestamp paradoxes.",
         "1", ("provenance_anomaly",), _provenance),
    Tool("cross-paper-provenance", "Shared hidden metadata author",
         "Flags unrelated papers in a review collection that share the exact same non-generic hidden file "
         "metadata author absent from their visible author lists.",
         "1", ("provenance_cluster",), _cross_paper_provenance, needs=("collection",)),
    Tool("publication-notices", "Retraction and correction notices",
         "Whether the paper's own file records that it was retracted, corrected or given an expression of concern: "
         "the notices linked in publishers' XML, and a title marked as retracted.",
         "1", ("publication_notice",), _notices, formats=("pdf", "jats", "docx")),
    Tool("pubpeer", "PubPeer comments (opt-in online)",
         "Checks the paper's own DOI and cited DOIs against PubPeer's public API for active comment threads "
         "(off by default; enable with --pubpeer). Reports a warning when PubPeer does not answer.",
         "2", ("pubpeer_comment_on_paper", "pubpeer_comment_on_reference"), _pubpeer,
         needs=("online PubPeer lookup (--pubpeer)",), default=False),
    Tool("study-approvals", "Reused approval and trial numbers (opt-in)",
         "Ethics approval numbers given by many papers, with the sample types, people, countries and diseases those "
         "papers cover: within a review collection, and across Europe PMC's full texts; and ClinicalTrials.gov numbers "
         "that do not exist or belong to a study on another subject (off by default; enable with --approvals).",
         "1", ("approval_number_reuse", "trial_registration_mismatch"), _approvals,
         needs=("a review collection or online lookups (--approvals)",), default=False),
]}

TOOL_OF_CATEGORY = {c: t.name for t in TOOLS.values() for c in t.categories}
ALIASES = {"image-metadata": "ai-images"}  # earlier names, still accepted


def select(names: list[str] | None = None, skip: list[str] | None = None) -> list[Tool]:
    """Tools by name (all default tools when none are named), in registry order, without `skip`."""
    names = [ALIASES.get(n, n) for n in names] if names else names
    skip = [ALIASES.get(n, n) for n in skip] if skip else skip
    unknown = [n for n in (names or []) + (skip or []) if n not in TOOLS]
    if unknown:
        raise ValueError(f"unknown tool: {', '.join(unknown)} (known: {', '.join(TOOLS)})")
    chosen = [t for t in TOOLS.values() if (t.name in names if names else t.default)]
    return [t for t in chosen if t.name not in (skip or [])]


def parse_names(text: str | None) -> list[str]:
    """'a,b c' -> ['a', 'b', 'c']."""
    return [n for n in (text or "").replace(",", " ").split() if n]


def run_tools(ctx: Context, tools: list[Tool]) -> tuple[list[Finding], dict[str, dict[str, Any]]]:
    """Runs the tools on one paper: their findings (each marked with its tool) and the status of
    each tool. A failing tool is reported, not raised: it must not hide the other tools' results."""
    findings: list[Finding] = []
    status: dict[str, dict[str, Any]] = {}
    for tool in tools:
        entry: dict[str, Any] = {"version": tool.version}
        reason = tool.unavailable(ctx)
        if reason:
            status[tool.name] = {**entry, "status": "not run", "reason": reason}
            continue
        started = time.perf_counter()
        try:
            found = tool.run(ctx)
        except Exception as exc:
            ctx.doc.warnings.append(f"tool {tool.name} failed: {exc!r}")
            status[tool.name] = {**entry, "status": "failed", "reason": repr(exc),
                                 "seconds": round(time.perf_counter() - started, 2)}
            continue
        for f in found:
            f.tool = tool.name
        findings.extend(found)
        status[tool.name] = {**entry, "status": "ok", "findings": len(found),
                             "seconds": round(time.perf_counter() - started, 2)}
        if tool.name in DRAWING_FILTER_TOOLS:
            status[tool.name]["drawing_filter"] = "on" if drawing_filter_on() else "off"
    return findings, status


def drawing_filter_on() -> bool:
    """Whether the image comparison leaves out charts, plots and schematics: only when the
    learned-feature model and onnxruntime are installed (`images.panel_types`)."""
    from ..images import embeddings

    return embeddings.available()


def drawing_filter_warning(tools: list[Tool]) -> str | None:
    """A warning when the chosen tools compare images while the drawing filter is off."""
    if not DRAWING_FILTER_TOOLS & {t.name for t in tools} or drawing_filter_on():
        return None
    from ..images import embeddings

    info = embeddings.status()
    missing = " and ".join(([] if info["model"] else [f"the learned-feature model (looked in {info['folder']})"])
                           + ([] if info["runtime"] else ["onnxruntime"])) or "a working image library (OpenCV)"
    return ("warning: the drawing filter is off, so charts, plots, heat maps and schematics are compared as "
            f"images and may be reported as duplicates. Missing: {missing}. Install the model with "
            "`integrity models download`, or set INTEGRITY_MODELS to the folder that holds it; "
            "onnxruntime comes with the `learned` extra.")
