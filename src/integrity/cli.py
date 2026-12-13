# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command line.

    integrity tools                       list the tools (one per check)
    integrity check PAPER [PAPER ...]     report on papers or folders of papers (--tools to choose checks)
    integrity run TOOLS PAPER [PAPER ...] run some tools only
    integrity review [PAPER ...]          check papers into a review database and open the review screen
    integrity export --db DB --paper ID   export confirmed findings as Markdown or a ZIP evidence bundle
    integrity calibrate --db DB           precision metrics and allowlist suggestions from reviewer verdicts
    integrity eval MANIFEST               evaluate precision, recall and FPR on a labeled benchmark manifest
    integrity curate --db DB --out DIR    curate confirmed issues into a standalone database with PubPeer check
    integrity scan-bulk [TARGETS ...]     high-throughput sharded multi-core PRNG scan (folders, tarballs, manifests)
    integrity harvest arxiv|pmc|biorxiv|medrxiv|issn|doi ...  find, download and check papers in batches
    integrity harvest web --site SITE     crawl a company's web site: product images, posters, application notes
    integrity harvest company --company C open-access papers by a company's researchers
    integrity index status|update         the local reference index
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from pathlib import Path

from . import __version__
from .check import _sha256, check_file
from .opinion import DEFAULT_MODEL
from .parse import ParseError, detect_format
from .report import to_text
from .ruleset import load_rules

# kinds of files that come one per document, whatever else is in their folder
SINGLE_KINDS = ("webpage", "image")
PAPER_SUFFIXES = {".pdf", ".tex", ".gz", ".tgz", ".tar", ".txt", ".docx", ".xlsx"}
def _max_workers() -> int:
    from .harvest.run import max_workers

    return max_workers()


def _clamp_workers(n: int) -> int:
    cap = _max_workers()
    if n < 1:
        print(f"warning: --workers {n} clamped to 1", file=sys.stderr)
        return 1
    if n > cap:
        print(f"warning: --workers {n} clamped to {cap}", file=sys.stderr)
        return cap
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="integrity",
        description="Screen research papers for signs that need a closer look by a person.",
    )
    p.add_argument("--version", action="version", version=f"integrity {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--phrases", action="append", default=[], metavar="FILE",
                        help="extra tortured-phrase list: phrase<TAB>expected term, or a .csv with FINGERPRINT "
                             "and EXPECTED columns (Problematic Paper Screener export); may be repeated")
    shared.add_argument("--allowlist", action="append", default=[], metavar="FILE",
                        help="JSON allowlist suppressing venue-specific benign phrases, patterns, cell lines, "
                             "or categories (can be generated with `integrity calibrate --write-allowlist`)")
    shared.add_argument("--references", action="store_true",
                        help="check every reference: in the local reference index when there is one, and online "
                             "(Crossref, OpenAlex, arXiv, doi.org, PubMed) for what the index cannot settle; online "
                             "lookups send the reference text, nothing else, to these services")
    shared.add_argument("--offline", action="store_true",
                        help="with --references: use only the local reference index, never the network")
    shared.add_argument("--pubpeer", action="store_true",
                        help="check the paper's DOI and cited DOIs against PubPeer (off by default; sends DOIs only)")
    shared.add_argument("--approvals", action="store_true",
                        help="compare ethics approval and trial registration numbers between papers (off by default): "
                             "within the review database, and online in Europe PMC and ClinicalTrials.gov, which are sent "
                             "the number and the institution's town; with --offline, the database only")
    shared.add_argument("--approval-lookups", type=int, default=50, metavar="N",
                        help="with --approvals on a review database: at most N ethics approval numbers looked up in Europe "
                             "PMC per run, those most papers share first (default: 50; a search can take half a minute)")
    shared.add_argument("--index", metavar="DIR",
                        help="local reference index folder (default: INTEGRITY_INDEX, or the user data folder)")
    shared.add_argument("--cache", metavar="DIR", help="folder for the lookup cache (default: the user cache "
                                                       "folder, or INTEGRITY_CACHE)")
    shared.add_argument("--contact", metavar="EMAIL",
                        help="contact address sent to Crossref and OpenAlex (gives access to their faster 'polite' pools)")
    shared.add_argument("--openalex-key", metavar="KEY",
                        help="OpenAlex API key (free; without one, OpenAlex allows only a small daily budget per "
                             "network). The INTEGRITY_OPENALEX_KEY environment variable also works and keeps the key "
                             "out of the process list")
    shared.add_argument("--tools", metavar="LIST",
                        help="run only these tools, comma-separated (default: all; `integrity tools` lists them)")
    shared.add_argument("--skip", metavar="LIST", help="leave these tools out, comma-separated")

    sub.add_parser("tools", help="list the tools (one per check) with what each needs")

    c = sub.add_parser("check", parents=[shared],
                       help="check papers (PDF, Word .docx, LaTeX source or archive, JATS XML, Source Data .xlsx/.csv/.tsv, plain text; files or folders)")
    c.add_argument("papers", nargs="+", help="paper files, LaTeX source folders, or folders of papers")
    c.add_argument("--images", action="store_true", help="also take the image files found in folders, each as a document of its own")
    _check_options(c)

    u = sub.add_parser("run", parents=[shared], help="run one or more tools on papers: integrity run TOOLS PAPER...")
    u.add_argument("run_tools", metavar="TOOLS", help="tools to run, comma-separated (e.g. references,hidden-text)")
    u.add_argument("papers", nargs="+", help="paper files, LaTeX source folders, or folders of papers")
    u.add_argument("--images", action="store_true", help="also take the image files found in folders, each as a document of its own")
    _check_options(u)

    r = sub.add_parser("review", parents=[shared], help="check papers into a review database and open the review screen")
    r.add_argument("papers", nargs="*", help="papers or folders of papers to add (already checked files are skipped)")
    r.add_argument("--db", default="integrity-review.sqlite", help="review database (default: integrity-review.sqlite)")
    r.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default: 8765; 0 picks a free one)")
    r.add_argument("--rescan", action="store_true",
                   help="check papers again even if already in the database; with --tools, only those tools are "
                        "run again and the other tools' results are kept")
    r.add_argument("--workers", type=int, default=1, help="papers checked at the same time (default: 1; capped by INTEGRITY_MAX_WORKERS when set)")
    r.add_argument("--images", action="store_true",
                   help="also take the image files found in folders, each as a document of its own (for images saved by hand)")
    r.add_argument("--no-browser", action="store_true", help="do not open the browser")
    r.add_argument("--no-serve", action="store_true", help="only add papers to the database")

    h = sub.add_parser("harvest", parents=[shared],
                       help="find papers on arXiv, PMC, bioRxiv, medRxiv, by journal ISSN, by DOI/PMID (via fetchpdf) or by company, or crawl company web sites; download and check them")
    h.add_argument("source", nargs="?", choices=["arxiv", "pmc", "biorxiv", "medrxiv", "issn", "doi", "web", "company"],
                   help="where to search; leave out to finish the jobs already queued in the database")
    h.add_argument("--issn", help="journal ISSN (NNNN-NNNX) when source is `issn`")
    h.add_argument("--id", "--doi", action="append", default=[], dest="ids", metavar="DOI_OR_PMID",
                   help="DOI or PMID to fetch when source is `doi` (requires optional `fetchpdf`; may be repeated)")
    h.add_argument("--from-file", metavar="FILE",
                   help="file (.txt, .csv, .tsv, or .jsonl) listing DOIs/PMIDs when source is `doi`")
    h.add_argument("--company", help="company name, OpenAlex ID or ROR ID when source is `company`")
    w = h.add_argument_group("company web sites (source `web`; needs the 'web' extra)")
    w.add_argument("--site", action="append", default=[], dest="sites", metavar="SITE",
                   help="a known vendor (see --list-sites), a host name or the address of a page to start from; may be repeated")
    w.add_argument("--list-sites", action="store_true", help="list the known vendor sites and whether they permit automated access")
    w.add_argument("--match", metavar="REGEX", help="only pages whose address matches")
    w.add_argument("--random", nargs="?", type=int, const=0, default=None, metavar="SEED",
                   help="take pages at random from the site's sitemaps instead of in order")
    w.add_argument("--depth", type=int, default=3, help="how far to follow links on a site without sitemaps (default: 3)")
    w.add_argument("--delay", type=float, default=None, metavar="SECONDS",
                   help="seconds between requests (default: 2, or more where the site asks for it)")
    w.add_argument("--max-images", type=int, default=30, help="most images kept per page (default: 30)")
    w.add_argument("--no-documents", action="store_true", help="leave out linked posters, application notes and white papers (PDF)")
    w.add_argument("--have-permission", action="store_true",
                   help="crawl a site whose terms forbid automated access because the company has given permission")
    h.add_argument("--query", help="words to search for (all required), or the source's own query syntax")
    h.add_argument("--category", action="append", default=[], metavar="CAT",
                   help="arXiv category, e.g. cs.CL or q-bio.GN; may be repeated")
    h.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD",
                   help="earliest date (arXiv: submitted; PMC: added to PMC)")
    h.add_argument("--to", dest="date_to", metavar="YYYY-MM-DD", help="latest date")
    h.add_argument("--limit", type=int, default=100, help="most papers to queue from this search, or pages to read per web site (default: 100)")
    h.add_argument("--db", default="integrity-review.sqlite", help="review database (default: integrity-review.sqlite)")
    h.add_argument("--dir", metavar="DIR", help="folder for downloaded papers (default: 'papers' next to the database)")
    h.add_argument("--keep", choices=["flagged", "all", "none"], default="flagged",
                   help="which downloaded files to keep: flagged (papers with any finding, the default), all, none")
    h.add_argument("--files", default="pdf,source,xml",
                   help="file kinds to download: pdf, source (arXiv LaTeX), xml (JATS), supplement (PMC/fetchpdf SI PDF/DOCX/XLSX/CSV/TSV), data (fetchpdf linked datasets); default: pdf,source,xml")
    h.add_argument("--workers", type=int, default=2, help="papers processed at the same time (default: 2; capped by INTEGRITY_MAX_WORKERS when set)")

    fa = sub.add_parser(
        "follow-authors",
        parents=[shared],
        help="follow up on other open-access papers by corresponding/first/last authors of confirmed flagged papers in an isolated database",
    )
    fa.add_argument("--from-db", required=True, metavar="SQLITE",
                    help="source review or curated database containing confirmed seed papers")
    fa.add_argument("--out-db", required=True, metavar="SQLITE",
                    help="separate follow-up review database (must differ from --from-db to keep the data branch isolated)")
    fa.add_argument("--include", default="confirmed",
                    help="comma-separated verdicts selecting seed papers from --from-db (default: confirmed)")
    fa.add_argument("--paper", type=int, action="append", dest="papers",
                    help="specific seed paper ID(s) from --from-db (may be repeated)")
    fa.add_argument("--roles", default="corresponding,first,last",
                    help="author roles to follow: comma-separated subset of corresponding,first,last,middle, or 'all' (default: corresponding,first,last)")
    fa.add_argument("--max-per-author", type=int, default=25,
                    help="maximum follow-up papers to queue per author, those most closely linked to the seed paper first (default: 25)")
    fa.add_argument("--include-unlinked", action="store_true",
                    help="also queue papers of the same OpenAlex profile that nothing ties to the seed paper; "
                         "they may be by other people with the same name")
    fa.add_argument("--limit", type=int, default=None,
                    help="optional global cap on total follow-up papers queued across all authors")
    fa.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD",
                    help="earliest publication date for follow-up papers")
    fa.add_argument("--to", dest="date_to", metavar="YYYY-MM-DD",
                    help="latest publication date for follow-up papers")
    fa.add_argument("--dir", metavar="DIR",
                    help="folder for downloaded follow-up papers (default: 'papers' next to --out-db)")
    fa.add_argument("--keep", choices=["flagged", "all", "none"], default="flagged",
                    help="which downloaded files to keep (default: flagged)")
    fa.add_argument("--files", default="pdf,xml",
                    help="file kinds to download: pdf, xml, supplement (default: pdf,xml)")
    fa.add_argument("--workers", type=int, default=2,
                    help="papers processed at the same time (default: 2; capped by INTEGRITY_MAX_WORKERS when set)")
    fa.add_argument("--no-seed-originals", action="store_true",
                    help="do not seed the original confirmed papers into --out-db for cross-paper image/text matching")
    fa.add_argument("--dry-run", action="store_true",
                    help="resolve authors and list follow-up papers without downloading or checking")
    fa.add_argument("--format", choices=["text", "json"], default="text",
                    help="output format for --dry-run (default: text)")

    x = sub.add_parser("index", help="build, update or inspect the local reference index (OpenAlex snapshot)")
    x.add_argument("action", choices=["status", "check", "update", "auto-on", "auto-off"],
                   help="status: show the index; check: what an update would download; update: build or update it "
                        "(resumes an interrupted run); auto-on/auto-off: let the review screen update it weekly")
    x.add_argument("--index", metavar="DIR", help="index folder (default: INTEGRITY_INDEX, or the user data folder)")
    x.add_argument("--workers", type=int, default=2, help="parts read at the same time, 1 to 4 (default: 2)")

    m = sub.add_parser("models", help="the optional learned-feature model for the image-duplication check")
    m.add_argument("action", choices=["status", "download"],
                   help="status: whether the model is installed; download: fetch it (about 85 MB, from Hugging Face)")
    m.add_argument("--models", metavar="DIR", help="models folder (default: INTEGRITY_MODELS, or the user data folder)")

    e = sub.add_parser("export", help="export confirmed findings as Markdown or a self-contained ZIP evidence bundle")
    e.add_argument("--db", default="integrity-review.sqlite", help="review database (default: integrity-review.sqlite)")
    e.add_argument("--paper", type=int, required=True, help="paper ID from the review database")
    e.add_argument("--format", choices=["md", "zip"], default="md", help="export format: md (default) or zip")
    e.add_argument("--include", default="confirmed",
                   help="comma-separated verdicts to include (default: confirmed)")
    e.add_argument("--out", metavar="FILE", help="write output to this file (required for --format zip)")

    cal = sub.add_parser("calibrate", help="report per-tool/rule precision from stored reviewer verdicts")
    cal.add_argument("--db", default="integrity-review.sqlite", help="review database (default: integrity-review.sqlite)")
    cal.add_argument("--format", choices=["text", "json"], default="text", help="output format (default: text)")
    cal.add_argument("--min-reviewed", type=int, default=3,
                     help="minimum confirmed+FP verdicts before flagging a rule as noisy (default: 3)")
    cal.add_argument("--max-precision", type=float, default=0.5,
                     help="rules below this precision are suggested for the allowlist (default: 0.5)")
    cal.add_argument("--write-allowlist", metavar="FILE",
                     help="write the suggested domain allowlist to this JSON file")

    ev = sub.add_parser("eval", parents=[shared],
                        help="evaluate precision, recall, FPR and precision@top-K against a labeled manifest")
    ev.add_argument("manifest", help="path to a .json or .jsonl evaluation manifest")
    ev.add_argument("--min-priority", choices=["low", "medium", "high"], default="medium",
                    help="minimum priority counted as flagged (default: medium)")
    ev.add_argument("--top-k", type=int, default=10, help="K for precision@K (default: 10)")
    ev.add_argument("--baseline", metavar="FILE", help="previous eval JSON file to diff against")
    ev.add_argument("--format", choices=["text", "json"], default="text", help="console output format")
    ev.add_argument("--out", metavar="FILE", help="save full evaluation JSON to this file")

    cu = sub.add_parser(
        "curate",
        help="curate confirmed/flagged findings into a separate documented issues database with optional PubPeer cross-validation",
    )
    cu.add_argument("--db", default="integrity-review.sqlite",
                    help="source review database (default: integrity-review.sqlite)")
    cu.add_argument("--out", required=True, metavar="DIR",
                    help="output directory for the standalone issues database (issues.sqlite, CATALOG.md, issues_index.json, papers/, bundles/, crops/)")
    cu.add_argument("--include", default="confirmed",
                    help="comma-separated verdicts to curate (default: confirmed)")
    cu.add_argument("--min-priority", choices=["low", "medium", "high"], default=None,
                    help="also include unreviewed papers at or above this priority")
    cu.add_argument("--paper", type=int, action="append", dest="papers",
                    help="specific paper ID(s) from the source database to curate (may be repeated)")
    cu.add_argument("--pubpeer", action="store_true",
                    help="cross-validate curated paper DOIs against PubPeer (sends DOIs only)")
    cu.add_argument("--metrics", action="store_true",
                    help="enrich curated papers with OpenAlex citation count and 2-year journal impact metric (sends DOIs/ISSNs only)")
    cu.add_argument("--offline", action="store_true",
                    help="forbid network calls (rejects --pubpeer and --metrics)")
    cu.add_argument("--no-copy-files", action="store_true",
                    help="do not archive local copies of source PDF/XML files into <out>/papers/")
    cu.add_argument("--workers", type=int, default=1,
                    help="parallel workers for comparison plate rendering (default: 1; capped by INTEGRITY_MAX_WORKERS)")
    cu.add_argument("--format", choices=["text", "json"], default="text",
                    help="console summary format (default: text)")

    op = sub.add_parser(
        "opinion",
        help="run multimodal second-opinion triage directly on flagged papers in a review SQLite database",
    )
    op.add_argument("--db", default="integrity-review.sqlite",
                    help="review SQLite database to triage (default: integrity-review.sqlite)")
    op.add_argument("--min-priority", choices=["low", "medium", "high"], default="medium",
                    help="minimum paper priority to send for a second opinion (default: medium)")
    op.add_argument("--direct", action="store_true",
                    help="send papers synchronously one by one instead of using the 50%%-cheaper Message Batches API")
    op.add_argument("--model", default=DEFAULT_MODEL, help=f"Anthropic model (default: {DEFAULT_MODEL})")
    op.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                    help="reasoning effort per paper (default: medium)")
    op.add_argument("--workers", type=int, default=2,
                    help="parallel workers for PDF crop/evidence extraction (default: 2; capped by INTEGRITY_MAX_WORKERS)")
    op.add_argument("--limit", type=int, default=None, help="maximum papers to process in this run")
    op.add_argument("--force", action="store_true", help="re-run even on papers that already have a second opinion")
    op.add_argument("--include-reviewed", action="store_true", help="also include papers already marked reviewed")
    op.add_argument("--format", choices=["text", "json"], default="text", help="console summary format (default: text)")

    tp = sub.add_parser(
        "triage-pack",
        help="batch-render a visual triage contact sheet (TRIAGE.html + comparison plates) for flagged papers",
    )
    tp.add_argument("--db", default="integrity-review.sqlite",
                    help="review SQLite database (default: integrity-review.sqlite)")
    tp.add_argument("--out", required=True, metavar="DIR",
                    help="output directory for TRIAGE.html, triage_index.json, and plates/")
    tp.add_argument("--min-priority", choices=["low", "medium", "high"], default="medium",
                    help="minimum paper priority to include (default: medium)")
    tp.add_argument("--include-reviewed", action="store_true", help="also include already-reviewed papers")
    tp.add_argument("--limit", type=int, default=None, help="maximum papers to render")
    tp.add_argument("--workers", type=int, default=2,
                    help="parallel workers for plate rendering (default: 2; capped by INTEGRITY_MAX_WORKERS)")
    tp.add_argument("--format", choices=["text", "json"], default="text", help="console summary format (default: text)")

    sb = sub.add_parser(
        "scan-bulk",
        help="high-throughput sharded multi-core scan across folders, bulk tarballs, or S3/PMC manifests (hits-only JSONL)",
    )
    sb.add_argument("targets", nargs="*", help="files, folders, bulk .tar.gz archives, PMCIDs, s3:// URIs, or https:// URLs")
    sb.add_argument("--manifest", metavar="FILE",
                    help="manifest file (.txt, .csv, .tsv, or .jsonl) listing local paths, PMCIDs, s3:// URIs, or URLs")
    sb.add_argument("--out", required=True, metavar="FILE", help="output hits-only JSONL file")
    sb.add_argument("--preset", choices=["prng", "fast", "full"], default="prng",
                    help="tool preset: prng (default, lazy vector fast-path), fast (all non-image local tools), or full (all single-paper local tools)")
    sb.add_argument("--tools", metavar="LIST",
                    help="explicit comma-separated tools to run (overrides --preset)")
    sb.add_argument("--skip", metavar="LIST", help="comma-separated tools to leave out of the preset")
    sb.add_argument("--phrases", action="append", default=[], metavar="FILE",
                    help="extra tortured-phrase TSV/CSV list (when tortured-phrases is included)")
    sb.add_argument("--allowlist", action="append", default=[], metavar="FILE",
                    help="JSON allowlist suppressing venue-specific benign rules")
    sb.add_argument("--workers", type=int, default=None,
                    help="parallel worker processes (default: all CPU cores, or INTEGRITY_MAX_WORKERS when set)")
    sb.add_argument("--shard", metavar="K/N",
                    help="deterministic shard K of N (1-based, e.g. 1/100) for distributed cluster/Spot scans")
    sb.add_argument("--resume", action="store_true",
                    help="skip already-scanned items recorded in --checkpoint (default: <out>.done)")
    sb.add_argument("--checkpoint", metavar="FILE", help="checkpoint file for --resume (default: <out>.done)")
    sb.add_argument("--import-db", metavar="SQLITE",
                    help="also import hits into a review SQLite database for `integrity review`")
    sb.add_argument("--include-tables", action="store_true",
                    help="in --preset prng: also extract text tables on every PDF page (slower; off by default)")
    sb.add_argument("--supplements", action="store_true",
                    help="for PMCIDs in a manifest, also stream supplementary .xlsx/.csv/.tsv/.pdf/.docx files from PMC S3")
    sb.add_argument("--min-strength", choices=["info", "weak", "moderate", "strong"], default="weak",
                    help="minimum finding strength to emit as a hit (default: weak, skipping INFO-only items)")
    sb.add_argument("--format", choices=["text", "json"], default="text", help="summary output format (default: text)")
    return p


def _check_options(c: argparse.ArgumentParser) -> None:
    """Output, batch and second-opinion options of `check` and `run`."""
    c.add_argument("--format", choices=["text", "json", "jsonl"], default=None,
                   help="output format: text (default on screen), json, or jsonl (one report per line, written as "
                        "each paper is done; the default for an --out file ending in .jsonl)")
    c.add_argument("--out", help="write the reports to this file instead of the screen")
    c.add_argument("--resume", action="store_true",
                   help="with a .jsonl --out file: skip papers already in it (same file, same tools and versions) "
                        "and add the others")
    c.add_argument("--workers", type=int, default=1,
                   help="papers checked at the same time (default: 1; capped by INTEGRITY_MAX_WORKERS when set)")
    o = c.add_argument_group("second opinion (off by default; sends evidence to the Anthropic API)")
    o.add_argument("--second-opinion", action="store_true",
                   help="have a language model judge each finding against its evidence: the findings, crops of "
                        "the image panels they name and the text of the pages they are on are sent to the "
                        "Anthropic API; nothing else of the paper. Needs the 'opinion' extra and an API key")
    o.add_argument("--min-priority", choices=["low", "medium", "high"], default="medium",
                   help="only papers with at least this review priority get a second opinion (default: medium)")
    o.add_argument("--model", default=None, help=f"model for the second opinion (default: {DEFAULT_MODEL})")
    o.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                   help="how much the model reasons per paper (default: medium)")
    o.add_argument("--batch", action="store_true",
                   help="send the papers as one Message Batches job: half the price, results usually within an "
                        "hour; the command waits for them")


def _client(args):
    if not args.references or args.offline:
        return None
    from .references.http import HttpClient

    return HttpClient(cache_dir=args.cache, contact=args.contact, openalex_key=args.openalex_key)


def _approval_client(args):
    """The HTTP client for --approvals, or None when it is off or --offline."""
    if not args.approvals or args.offline:
        return None
    from .references.http import HttpClient

    return HttpClient(cache_dir=args.cache, timeout=90)  # Europe PMC can be slow; the contact address is for Crossref and OpenAlex


def _look_up_approvals(args, store) -> None:
    """Online lookups of the approval and registration numbers in the database, for --approvals."""
    client = _approval_client(args)
    if client is None:
        return

    def progress(n: int, total: int) -> None:
        if n % 10 == 0 or n == total:
            print(f"approval numbers looked up: {n}/{total}", file=sys.stderr, flush=True)

    try:
        result = store.look_up_approvals(client, progress, limit=max(0, args.approval_lookups))
    finally:
        client.close()
    if result["unanswered"]:
        print(f"{result['unanswered']} of {result['numbers']} approval numbers not looked up ({result['reason']}); "
              "run the same command again to continue", file=sys.stderr)
    if result["left"]:
        print(f"{result['left']} approval numbers left to look up; run again, or raise --approval-lookups", file=sys.stderr)


def _index(args):
    """The local reference index for --references, or None. --offline without one is an error."""
    if not args.references:
        return None
    from .references.index import ReferenceIndex, default_index_dir

    index = ReferenceIndex.open(args.index)
    if index is None and args.offline:
        raise SystemExit(f"--offline needs a finished reference index in {args.index or default_index_dir()} "
                         "(build it with: integrity index update)")
    return index


def _progress(done: int, total: int) -> None:
    if sys.stderr.isatty():
        print(f"\r  references {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)


def _paper_file(f: Path, kinds: dict[Path, str] | None = None, images: bool = False) -> bool:
    """Whether a file inside a given folder is a paper: a known paper suffix, or by its content
    a PDF, a JATS XML article or a source archive (harvested files such as article.xml and
    source.bin) or a saved web page; with `images`, an image file that is not part of one. Loose
    .tex files are not papers on their own; their folder is."""
    suffix = f.suffix.lower()
    if suffix == ".tex":
        return False
    if suffix in PAPER_SUFFIXES:
        return True
    try:
        kind = detect_format(f)
        if kinds is not None:
            kinds[f] = kind
        if kind in ("pdf", "jats", "docx", "webpage"):
            return True
        if kind == "image":
            return images and not (f.parent / "page.json").is_file()
        if kind == "latex":
            with f.open("rb") as fh:
                return fh.read(2) == b"\x1f\x8b" or tarfile.is_tarfile(f)
    except OSError:
        pass
    return False


def _expand_with_kinds(paths: list[str], images: bool = False) -> tuple[list[Path], dict[Path, str]]:
    """Files to check and any already-detected formats."""
    out: list[Path] = []
    kinds: dict[Path, str] = {}
    for raw in paths:
        p = Path(raw)
        if not p.is_dir():
            out.append(p)
            continue
        files = sorted(f for f in p.rglob("*") if f.is_file() and _paper_file(f, kinds, images))
        if files:
            out.extend(files)
        elif any(p.rglob("*.tex")):
            out.append(p)
    return out, kinds


def _expand(paths: list[str], images: bool = False) -> list[Path]:
    """Files to check: given files, and paper files inside given folders (a folder of .tex
    files without other papers is one LaTeX source)."""
    files, _ = _expand_with_kinds(paths, images)
    return files


_SUPP_NAME = re.compile(
    r"(?:^|[_\-.])(supp\w*|moesm\d*|esm\d*|sm\d+|s\d{2,3}|extended[_\-]?data|appendix|source[_\-]?data|uncropped)(?:[_\-.]|$)",
    re.I,
)
_FETCHPDF_SIBLING = re.compile(r"^(?P<base>.+)_\d+$")


def _is_supplement_file(f: Path) -> bool:
    return bool(_SUPP_NAME.search(f.stem))


def _single_kind(f: Path, detected: dict[Path, str] | None) -> str | None:
    kind = (detected or {}).get(f)
    if kind is None and f.suffix.lower() not in PAPER_SUFFIXES and f.is_file():
        try:
            kind = detect_format(f)
        except OSError:
            return None
    return kind if kind in SINGLE_KINDS else None


def _groups(files: list[Path], detected: dict[Path, str] | None = None) -> dict[Path, str]:
    """The work each file belongs to, so that one paper's PDF, XML, source, and companion
    supplementary files are not compared with each other. Files share a work when the non-supplement
    files in their folder each have a distinct format (as harvested: paper.pdf, article.xml,
    source.bin, plus any supplementary PDF/DOCX), or when they follow `fetchpdf` sibling naming
    (`<stem>.pdf` + `<stem>_1.pdf` / `<stem>_2.xlsx` / `<stem>_data_artifacts/...`); otherwise each
    file is its own work."""
    single = {f: kind for f in files if (kind := _single_kind(f, detected)) is not None}
    if single:
        from .parse.webpage import page_address

        rest = _groups([f for f in files if f not in single], detected)
        # versions of one page share a work; every loose image is its own
        return {**rest, **{f: (page_address(f) if kind == "webpage" else None) or str(f.resolve()) for f, kind in single.items()}}

    by_folder: dict[Path, list[Path]] = {}
    for f in files:
        by_folder.setdefault(f.resolve().parent, []).append(f)

    # Index main stems per folder so `<parent>/<stem>_data_artifacts/*` links to `<parent>/<stem>`.
    stems_by_folder: dict[Path, set[str]] = {
        folder: {f.stem for f in members if not _is_supplement_file(f)}
        for folder, members in by_folder.items()
    }
    data_artifact_stems: dict[Path, set[str]] = {}
    for folder in by_folder:
        if folder.name.lower().endswith("_data_artifacts"):
            base_stem = folder.name[: -len("_data_artifacts")]
            if base_stem and base_stem in stems_by_folder.get(folder.parent, ()):
                data_artifact_stems.setdefault(folder.parent, set()).add(base_stem)

    out: dict[Path, str] = {}
    for folder, members in by_folder.items():
        if folder.name.lower().endswith("_data_artifacts"):
            base_stem = folder.name[: -len("_data_artifacts")]
            parent = folder.parent
            if base_stem and base_stem in data_artifact_stems.get(parent, ()):
                group_key = str(parent / base_stem)
                for f in members:
                    out[f] = group_key
                continue

        # Detect `fetchpdf`-style flat folders where papers live alongside `<stem>_1`, `<stem>_2`,
        # or `<stem>_data_artifacts/`.
        all_stems = {f.stem for f in members}
        sibling_base: dict[Path, str] = {}
        for f in members:
            m = _FETCHPDF_SIBLING.match(f.stem)
            if m and m.group("base") in all_stems:
                sibling_base[f] = m.group("base")
        if sibling_base or folder in data_artifact_stems:
            for f in members:
                base = sibling_base.get(f) or f.stem
                out[f] = str(folder / base)
            continue

        if len(members) == 1:
            out[members[0]] = str(members[0].resolve())
            continue
        main_members = [f for f in members if not _is_supplement_file(f)]
        if not main_members:
            for f in members:
                out[f] = str(f.resolve())
            continue
        kinds = []
        for f in main_members:
            if detected is not None and f in detected:
                kinds.append(detected[f])
                continue
            try:
                kinds.append(detect_format(f))
            except OSError:
                kinds.append(str(f))
        one_work = len(set(kinds)) == len(kinds)
        for f in members:
            out[f] = str(folder) if one_work else str(f.resolve())
    return out


def _tool_args(args) -> tuple[list[str] | None, list[str] | None]:
    """The tools named on the command line (`run TOOLS` or --tools) and --skip, checked."""
    from .tools import drawing_filter_warning, parse_names, select

    names = parse_names(getattr(args, "run_tools", None)) or parse_names(args.tools) or None
    skip = parse_names(args.skip) or None
    try:
        chosen = select(names, skip)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if warning := drawing_filter_warning(chosen):
        print(warning, file=sys.stderr, flush=True)
    if any(t.name == "ai-text" for t in chosen):
        from .vocabulary import vocabulary_path

        if not vocabulary_path().is_file():
            print("Skipping ai-text. Install the optional vocabulary with python -m integrity.vocabulary SOURCE.",
                  file=sys.stderr)
    return names, skip


def cmd_tools(args) -> int:
    import textwrap

    from .tools import TOOLS

    for t in TOOLS.values():
        print(f"{t.name}  (version {t.version}){'' if t.default else '  [not run unless named]'}")
        print(textwrap.fill(t.summary, width=100, initial_indent="    ", subsequent_indent="    "))
        input_line = "    input: " + ", ".join(t.formats)
        if t.needs:
            input_line += "; uses: " + ", ".join(t.needs)
        print(input_line)
    print("\nRun some of them: integrity check PAPERS --tools a,b   or   integrity run a,b PAPERS")
    return 0


_RULES_CACHE: dict = {}
_INDEX_CACHE: dict = {}


def _check_in_worker(path: str, phrases: list[str], tools, skip,
                     index_dir: str | None = None, sha256: str | None = None,
                     allowlist: list[str] | None = None) -> dict:
    """One paper in a worker process (rules and optional read-only index cached per process)."""
    key = (tuple(phrases), tuple(allowlist or ()))
    if key not in _RULES_CACHE:
        _RULES_CACHE[key] = load_rules(phrases, allowlist)
    idx = None
    if index_dir is not None:
        if index_dir not in _INDEX_CACHE:
            from .references.index import ReferenceIndex

            _INDEX_CACHE[index_dir] = ReferenceIndex.open(index_dir or None)
        idx = _INDEX_CACHE[index_dir]
    return check_file(path, _RULES_CACHE[key], index=idx, tools=tools, skip=skip, sha256=sha256)


def _done_before(out: Path, tools, skip) -> set[tuple[str, str]]:
    """(path, sha256) of the papers an earlier run already wrote to a .jsonl file with the same
    tools at the same versions; papers that failed are tried again."""
    from .tools import select

    wanted = {t.name: t.version for t in select(tools, skip)}
    done: set[tuple[str, str]] = set()
    if not out.exists():
        return done
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            report = json.loads(line)
        except ValueError:
            continue
        status = report.get("tools") or {}
        if "error" in report or any(status.get(n, {}).get("version") != v for n, v in wanted.items()):
            continue
        f = report.get("file") or {}
        done.add((str(Path(f.get("path", "")).resolve()), f.get("sha256") or ""))
    return done


def cmd_check(args) -> int:
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

    tools, skip = _tool_args(args)
    if args.pubpeer and args.offline:
        raise SystemExit("--pubpeer sends DOIs to PubPeer and cannot be used with --offline")
    rules = load_rules(args.phrases, args.allowlist)
    index = _index(args)
    client = _client(args)
    if args.approvals and args.offline:
        raise SystemExit("`check --approvals` looks numbers up online; to compare papers offline, add them to a review "
                         "database: integrity review --approvals --offline PAPERS")
    approval_client = _approval_client(args)
    files = _expand(args.papers, args.images)
    fmt = args.format or ("jsonl" if args.out and args.out.lower().endswith(".jsonl") else "text")
    out = Path(args.out) if args.out else None
    stream = fmt == "jsonl" and out is not None and not args.second_opinion  # write each report as it is done
    if args.resume and not stream:
        raise SystemExit("--resume needs a .jsonl --out file (and no --second-opinion)")
    shas: dict[Path, str | None] = {}
    if stream and args.resume and out is not None:
        done = _done_before(out, tools, skip)
        before = len(files)
        kept_files: list[Path] = []
        for f in files:
            sha = _sha256(f)
            if (str(f.resolve()), sha or "") not in done:
                shas[f] = sha
                kept_files.append(f)
        files = kept_files
        if before - len(files):
            print(f"{before - len(files)} papers already in {out}, {len(files)} to check", file=sys.stderr)
    batch = len(files) > 1
    workers = _clamp_workers(args.workers)
    reports: list[tuple[int, dict]] = []
    failed = 0
    sink = out.open("a" if args.resume else "w", encoding="utf-8") if (stream and out is not None) else None
    started = time.time()

    def finished(n_done: int, i: int, path: Path, report: dict | None, error: str | None) -> None:
        nonlocal failed
        if error is not None or report is None:
            failed += 1
            print(f"{path}: {error}", file=sys.stderr)
            if sink:
                sink.write(json.dumps({"file": {"path": str(path)}, "error": error}, ensure_ascii=False) + "\n")
                sink.flush()
            return
        if sink:
            sink.write(json.dumps(report, ensure_ascii=False) + "\n")
            sink.flush()
        else:
            reports.append((i, report))
        if batch:
            rate = n_done / max(time.time() - started, 1e-6) * 3600
            print(f"[{n_done}/{len(files)}] {path}: priority {report['priority']}  ({rate:.0f} papers/hour)",
                  file=sys.stderr, flush=True)

    try:
        if workers == 1 or len(files) < 2:
            for n, path in enumerate(files, start=1):
                try:
                    report = check_file(path, rules, client, None if batch else _progress, index,
                                        tools=tools, skip=skip, sha256=shas.get(path), pubpeer=args.pubpeer,
                                        approvals=args.approvals, approval_client=approval_client)
                    finished(n, n - 1, path, report, None)
                except (ParseError, OSError) as exc:
                    finished(n, n - 1, path, None, str(exc))
        else:
            # Online reference lookups wait on the network: threads sharing one client.
            # Offline/local-index checks use processes so CPU-heavy parsing runs in parallel.
            pool: ThreadPoolExecutor | ProcessPoolExecutor
            if client is not None or args.pubpeer or approval_client is not None:
                pool = ThreadPoolExecutor(workers)
                jobs = {pool.submit(check_file, p, rules, client, None, index,
                                    tools=tools, skip=skip, sha256=shas.get(p), pubpeer=args.pubpeer,
                                    approvals=args.approvals, approval_client=approval_client): (i, p)
                        for i, p in enumerate(files)}
            else:
                index_dir = (args.index or "") if index is not None else None
                pool = ProcessPoolExecutor(workers)
                jobs = {pool.submit(_check_in_worker, str(p), args.phrases, tools, skip,
                                    index_dir, shas.get(p), args.allowlist): (i, p)
                        for i, p in enumerate(files)}
            interrupted = False
            try:
                for n, job in enumerate(as_completed(jobs), start=1):
                    i, path = jobs[job]
                    try:
                        finished(n, i, path, job.result(), None)
                    except (ParseError, OSError) as exc:
                        finished(n, i, path, None, str(exc))
            except KeyboardInterrupt:
                interrupted = True
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                if not interrupted:
                    pool.shutdown(wait=True)
    finally:
        if sink:
            sink.close()
        if approval_client is not None:
            approval_client.close()
        if client is not None:
            client.close()
        if index is not None:
            index.close()

    if stream:
        print(f"{len(files) - failed} reports written to {out}" + (f", {failed} papers could not be read" if failed else ""),
              file=sys.stderr)
        return 2 if failed and failed == len(files) else (1 if failed else 0)

    ordered = [r for _, r in sorted(reports, key=lambda x: x[0])]
    if args.second_opinion and ordered:
        ordered = _second_opinion(args, ordered)

    if fmt == "json":
        output = json.dumps(ordered[0] if len(ordered) == 1 else ordered, indent=2, ensure_ascii=False)
    elif fmt == "jsonl":
        output = "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered)
    else:
        output = ("\n\n" + "-" * 100 + "\n\n").join(to_text(r) for r in ordered)
    if out:
        out.write_text(output + "\n", encoding="utf-8")
    elif output:
        print(output)
    return 2 if failed and not ordered else (1 if failed else 0)


def _second_opinion(args, reports: list[dict]) -> list[dict]:
    """The reports with a second opinion added to those that reach --min-priority."""
    from . import opinion

    if args.offline:
        raise SystemExit("--second-opinion sends evidence to the Anthropic API and cannot be used with --offline")
    picked = [i for i, r in enumerate(reports) if opinion.wanted(r, args.min_priority)]
    if not picked:
        print(f"second opinion: no paper has priority {args.min_priority} or above", file=sys.stderr)
        return reports
    client = opinion.make_client()
    model = args.model or opinion.DEFAULT_MODEL
    out = list(reports)
    if args.batch:
        done = opinion.review_batch([reports[i] for i in picked], client, model, args.effort)
        for i, report in zip(picked, done):
            out[i] = report
        return out
    for n, i in enumerate(picked, start=1):
        print(f"[second opinion {n}/{len(picked)}] {reports[i]['file']['path']}", file=sys.stderr, flush=True)
        try:
            out[i] = opinion.review_one(reports[i], client, model, args.effort)
        except Exception as exc:  # an API or network error leaves the report as the checks made it
            print(f"  second opinion failed: {exc}", file=sys.stderr)
    return out


def cmd_review(args) -> int:
    from concurrent.futures import as_completed

    from .store import Store
    from .tools import select

    tools, skip = _tool_args(args)
    if args.pubpeer and args.offline:
        raise SystemExit("--pubpeer sends DOIs to PubPeer and cannot be used with --offline")
    rules = load_rules(args.phrases, args.allowlist)
    index = _index(args)
    client = _client(args)
    workers = _clamp_workers(args.workers)
    files, detected = _expand_with_kinds(args.papers, args.images)
    groups = _groups(files, detected)
    added = skipped = failed = 0
    to_reference: list[Path] = []
    lookups = (client or index) and "references" in [t.name for t in select(tools, skip)]
    partial = tools is not None or skip is not None  # some tools only: merged into the stored reports
    server = None

    with Store(args.db) as store:
        try:
            # 1. The fast checks for every paper first, so the queue is complete within minutes.
            todo: list[tuple[int, Path, str | None]] = []
            for i, path in enumerate(files, start=1):
                sha = _sha256(path) if path.is_file() else None
                if not args.rescan and store.has(sha):
                    skipped += 1
                    if lookups and not store.references_checked(sha):
                        to_reference.append(path)
                    continue
                todo.append((i, path, sha))

            if workers == 1 or len(todo) < 2:
                for i, path, sha in todo:
                    print(f"[{i}/{len(files)}] {path}", file=sys.stderr, flush=True)
                    try:
                        report = check_file(path, rules, collection=store, group=groups.get(path),
                                            tools=tools, skip=skip, sha256=sha, pubpeer=args.pubpeer,
                                            approvals=args.approvals)
                        store.add_report(report, merge=partial)
                        added += 1
                        if lookups:
                            to_reference.append(path)
                    except (ParseError, OSError) as exc:
                        failed += 1
                        print(f"  {exc}", file=sys.stderr)
            else:
                from concurrent.futures import ProcessPoolExecutor

                from .harvest.run import replay_captured, worker_check_with_capture

                phrases_t = tuple(args.phrases or ())
                allowlist_t = tuple(args.allowlist or ())
                pool = ProcessPoolExecutor(workers)
                jobs = {
                    pool.submit(
                        worker_check_with_capture,
                        str(path), phrases_t, allowlist_t, groups.get(path),
                        tools, skip, sha, args.pubpeer, args.approvals,
                    ): (i, path)
                    for i, path, sha in todo
                }
                interrupted = False
                try:
                    for done_n, job in enumerate(as_completed(jobs), start=1):
                        _i, path = jobs[job]
                        try:
                            report, captured = job.result()
                            replay_captured(store, captured)
                            store.add_report(report, merge=partial)
                            added += 1
                            if lookups:
                                to_reference.append(path)
                            print(f"[{skipped + done_n}/{len(files)}] {path}", file=sys.stderr, flush=True)
                        except (ParseError, OSError) as exc:
                            failed += 1
                            print(f"  {path}: {exc}", file=sys.stderr)
                except KeyboardInterrupt:
                    interrupted = True
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                finally:
                    if not interrupted:
                        pool.shutdown(wait=True)

            store.refresh_backgrounds()
            store.refresh_shared_parts()
            store.refresh_approvals()
            _look_up_approvals(args, store)
            if files:
                print(f"{added} checked, {skipped} already in the database, {failed} could not be read", file=sys.stderr)

            if not args.no_serve:
                from .references.index import IndexUpdater
                from .review import ReviewServer

                server = ReviewServer(store, port=args.port, updater=IndexUpdater(args.index))
                server.start()
                print(f"Review screen: {server.url}  (Ctrl+C to stop)", file=sys.stderr, flush=True)
                if not args.no_browser:
                    import webbrowser

                    webbrowser.open(server.url)

            # 2. References next, several papers at a time on one shared client (which keeps every
            #    service within its limits); results replace each paper's report as they arrive.
            if to_reference:
                _check_references(store, rules, client, index, to_reference)
            if server is not None:
                while True:
                    time.sleep(3600)
        except KeyboardInterrupt:
            pass
        finally:
            if client is not None:
                client.close()
            if index is not None:
                index.close()
            if server is not None:
                server.stop()
    return 1 if failed else 0


PAPER_WORKERS = 3  # papers whose references are looked up at the same time


def _check_references(store, rules, client, index, paths: list[Path]) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    print(f"checking the references of {len(paths)} papers", file=sys.stderr, flush=True)
    started = time.time()
    pool = ThreadPoolExecutor(PAPER_WORKERS)
    jobs = {pool.submit(check_file, path, rules, client, None, index, tools=["references"]): path for path in paths}
    interrupted = False
    try:
        for n, job in enumerate(as_completed(jobs), start=1):
            path = jobs[job]
            try:
                report = job.result()
            except (ParseError, OSError) as exc:
                print(f"  {path}: {exc}", file=sys.stderr)
                continue
            store.add_report(report, merge=True)
            refs = report.get("references") or {}
            rate = n / max(time.time() - started, 1e-6) * 3600
            print(f"[references {n}/{len(paths)}] {path.name}: {refs.get('total', 0)} references, "
                  f"{refs.get('not_found', 0)} not found  ({rate:.0f} papers/hour)", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        interrupted = True
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not interrupted:
            pool.shutdown(wait=True)


def _list_sites() -> int:
    from .harvest.web import sites

    words = {"open": "terms read, no rule against automated access found", "unread": "terms not read: read them first",
             "forbidden": "terms forbid automated access", "blocked": "turns automated clients away"}
    for key, site in sorted(sites().items()):
        print(f"{key:18} {site['name']:28} {words.get(site.get('access', ''), 'unknown')}")
        if site.get("note"):
            print(f"{'':18} {site['note']}")
    print("\nAny other site works by host name. Its robots.txt is always followed; reading its terms is up to you.")
    return 0


def _web_works(args, folder: Path):
    """Crawl each named site in turn; a site that cannot be read does not stop the others."""
    from .harvest import web

    if not args.sites:
        raise SystemExit("`integrity harvest web` requires --site SITE (see --list-sites)")
    if not web.is_available():
        raise SystemExit("`integrity harvest web` uses the optional Scrapy package: install with `pip install -e .[web]`")
    if args.match:
        try:
            re.compile(args.match)
        except re.error as exc:
            raise SystemExit(f"--match is not a valid pattern: {exc}")
    for name in args.sites:
        try:
            found = web.crawl(name, folder, limit=args.limit, match=args.match, documents=not args.no_documents,
                              max_images=args.max_images, depth=args.depth, delay=args.delay, sample=args.random,
                              have_permission=args.have_permission, log=lambda line: print(f"  {line}", file=sys.stderr))
        except (web.NotAllowed, ValueError, RuntimeError) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            continue
        pages = sum(1 for w in found.works if "page" in w.files)
        print(f"{name}: {pages} pages with images, {len(found.works) - pages} documents", file=sys.stderr, flush=True)
        if found.refused:
            print(f"{name}: stopped, {found.refused}", file=sys.stderr)
        yield from found.works


def cmd_harvest(args) -> int:
    from datetime import date

    from .harvest import Fetcher, run_jobs
    from .store import Store

    def day(text):
        try:
            return date.fromisoformat(text) if text else None
        except ValueError:
            raise SystemExit(f"not a date (YYYY-MM-DD): {text}")

    if args.list_sites:
        return _list_sites()
    tools, skip = _tool_args(args)
    if args.pubpeer and args.offline:
        raise SystemExit("--pubpeer sends DOIs to PubPeer and cannot be used with --offline")
    workers = _clamp_workers(args.workers)
    folder = Path(args.dir) if args.dir else Path(args.db).resolve().parent / "papers"
    fetcher = Fetcher()
    roles = {r.strip() for r in args.files.split(",") if r.strip()}
    with Store(args.db) as store:
        if args.source:
            if args.source == "arxiv":
                from .harvest.arxiv import search as arxiv_search

                found = arxiv_search(fetcher, args.query, args.category, day(args.date_from), day(args.date_to), args.limit)
            elif args.source == "pmc":
                from .harvest.pmc import search as pmc_search

                if args.category:
                    raise SystemExit("--category is for arXiv/bioRxiv/medRxiv; for PMC put subjects in --query")
                found = pmc_search(
                    fetcher, args.query, day(args.date_from), day(args.date_to), args.limit,
                    include_supplements="supplement" in roles,
                )
            elif args.source in ("biorxiv", "medrxiv"):
                from .harvest.biorxiv import search as biorxiv_search

                found = biorxiv_search(fetcher, args.source, args.query, args.category, day(args.date_from), day(args.date_to), args.limit)
            elif args.source == "doi":
                from .harvest import doi as doi_harvest

                if not args.ids and not args.from_file:
                    raise SystemExit("`integrity harvest doi` requires --id DOI_OR_PMID and/or --from-file FILE")
                if not doi_harvest.is_available():
                    raise SystemExit(
                        "`integrity harvest doi` uses the optional `fetchpdf` package: "
                        "install with `pip install fetchpdf` or `pip install -e .[fetch]`"
                    )
                try:
                    idents = doi_harvest.load_identifiers(args.ids, args.from_file, limit=args.limit)
                except ValueError as exc:
                    raise SystemExit(str(exc))
                found = iter(doi_harvest.works_from_identifiers(idents))
            elif args.source == "web":
                found = _web_works(args, folder)
            elif args.source == "company":
                from .harvest import company

                if not args.company:
                    raise SystemExit("`integrity harvest company` requires --company NAME (or an OpenAlex or ROR ID)")
                listed = company.find(fetcher, args.company)
                if not listed:
                    raise SystemExit(f"OpenAlex lists no company named {args.company!r}; small companies are often missing. "
                                     "Give its ROR or OpenAlex ID, or crawl its site with `integrity harvest web --site HOST`.")
                print(f"company: {listed[0].describe()}", file=sys.stderr)
                for other in listed[1:5]:
                    print(f"  also listed: {other.describe()}; choose with --company {other.ident}", file=sys.stderr)
                found = company.search(fetcher, listed[0], args.query, day(args.date_from), day(args.date_to), args.limit)
            else:  # issn
                from .harvest.journal import search as journal_search

                if not args.issn:
                    raise SystemExit("`integrity harvest issn` requires --issn NNNN-NNNX")
                found = journal_search(fetcher, args.issn, args.query, day(args.date_from), day(args.date_to), args.limit)
            batch = " ".join(filter(None, [args.source, args.issn, args.from_file, args.company, *args.sites, *args.ids, args.query, *args.category, args.date_from, args.date_to]))
            print(f"searching {args.source}...", file=sys.stderr, flush=True)
            works = []
            try:
                for work in found:
                    works.append(work.to_dict())
            except Exception as exc:  # network or parse failure: queue what was found
                print(f"search stopped early: {exc}", file=sys.stderr)
            new = store.add_jobs(works, batch)
            print(f"found {len(works)} papers, {new} new", file=sys.stderr, flush=True)

        rules = load_rules(args.phrases, args.allowlist)
        index = _index(args)
        client = _client(args)
        started = time.time()

        def report(n, total, work, status, note):
            rate = n / max(time.time() - started, 1e-6) * 3600
            print(f"[{n}/{total}] {work['key']}: {status}, {note}  ({rate:.0f} papers/hour)", file=sys.stderr, flush=True)

        try:
            counts = run_jobs(store, fetcher, rules, folder, roles, args.keep, client, index,
                              workers=workers + (1 if client else 0), report=report, tools=tools, skip=skip,
                              pubpeer=args.pubpeer, approvals=args.approvals,
                              phrases=tuple(args.phrases or ()), allowlist=tuple(args.allowlist or ()))
            _look_up_approvals(args, store)
        except KeyboardInterrupt:
            print("stopped; run the same command (or `integrity harvest --db ...`) to continue", file=sys.stderr)
            return 1
        finally:
            if client is not None:
                client.close()
            if index is not None:
                index.close()
        jobs = store.job_counts()
    print(f"this run: {counts.get('done', 0)} checked, {counts.get('failed', 0)} failed, "
          f"{fetcher.bytes / 1e6:.0f} MB downloaded. Database: {', '.join(f'{v} {k}' for k, v in sorted(jobs.items()))}",
          file=sys.stderr)
    print(f"review them with: integrity review --db {args.db}", file=sys.stderr)
    return 0


def _size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def cmd_index(args) -> int:
    from .references.index import IndexUpdater

    updater = IndexUpdater(args.index, workers=_clamp_workers(args.workers))
    if args.action in ("auto-on", "auto-off"):
        updater.set_auto_update(args.action == "auto-on")
        print(f"automatic updates {'on' if args.action == 'auto-on' else 'off'} for {updater.folder}")
        return 0
    if args.action == "status":
        info = updater.info()
        print(f"folder:        {info['folder']}")
        print(f"ready:         {'yes' if info['ready'] else 'no'}")
        if info["ready"]:
            print(f"snapshot:      {info['snapshot_date']} ({info['records']:,} works)")
        print(f"auto update:   {'on' if info['auto_update'] else 'off'}")
        s = info["status"]
        print(f"last run:      {s.get('state')}: {s.get('message', '')}")
        if s.get("parts_total"):
            print(f"progress:      {s.get('parts_done', 0)}/{s['parts_total']} parts, "
                  f"{_size(s.get('bytes_done', 0))} of {_size(s.get('bytes_total', 0))}")
        return 0
    if args.action == "check":
        plan = updater.plan()
        if not plan["parts"]:
            print(f"up to date (snapshot {plan['snapshot_date']})")
        else:
            print(f"snapshot {plan['snapshot_date']}: {len(plan['parts'])} parts to read, {_size(plan['bytes'])}, "
                  f"{plan['records']:,} records")
        return 0

    print(f"updating the reference index in {updater.folder} (Ctrl+C stops; the next run resumes)", file=sys.stderr)
    updater.start()
    last = None
    try:
        while updater.running:
            updater.join(5)
            s = updater.status
            line = (f"{s.get('state')}: {s.get('parts_done', 0)}/{s.get('parts_total', 0)} parts, "
                    f"{_size(s.get('bytes_done', 0))}/{_size(s.get('bytes_total', 0))}, "
                    f"{s.get('records_done', 0):,} records"
                    + (f", about {s['eta_s'] // 60} min left" if s.get("eta_s") else "")
                    + (f" - {s['message']}" if s.get("state") != "running" else ""))
            if line != last:
                print(line, file=sys.stderr, flush=True)
                last = line
    except KeyboardInterrupt:
        print("stopping after the parts being read...", file=sys.stderr, flush=True)
        updater.stop()
        updater.join()
    print(f"{updater.status.get('state')}: {updater.status.get('message', '')}", file=sys.stderr)
    return 0 if updater.status.get("state") in ("done", "stopped") else 1


def cmd_models(args) -> int:
    from .images import embeddings

    info = embeddings.status(args.models)
    if args.action == "status":
        print(f"folder:        {info['folder']}")
        print(f"model:         {'installed' if info['model'] else 'not downloaded'} ({info['source']})")
        print(f"onnxruntime:   {'installed' if info['runtime'] else 'missing (pip install -e .[learned])'}")
        print(f"in use:        {'yes' if info['model'] and info['runtime'] else 'no'}")
        return 0
    if info["model"]:
        print(f"already installed in {info['folder']}")
        return 0
    print(f"downloading {embeddings.MODEL_SOURCE} ({_size(embeddings.MODEL_BYTES)}) to {info['folder']}", file=sys.stderr)

    def progress(done, total):
        if sys.stderr.isatty():
            print(f"\r  {_size(done)} of {_size(total)}", end="" if done < total else "\n", file=sys.stderr, flush=True)

    try:
        path = embeddings.download(args.models, progress)
    except OSError as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    print(f"installed: {path}" + ("" if info["runtime"] else "  (also install onnxruntime: pip install -e .[learned])"))
    return 0


def cmd_export(args) -> int:
    from .review.export import export_bundle, export_markdown
    from .store import Store

    include = tuple(v.strip() for v in args.include.split(",") if v.strip()) or ("confirmed",)
    with Store(args.db) as store:
        paper = store.paper(args.paper)
    if paper is None:
        raise SystemExit(f"no such paper id: {args.paper}")
    if args.format == "zip":
        if not args.out:
            raise SystemExit("--format zip requires --out FILE")
        Path(args.out).write_bytes(export_bundle(paper, include=include))
        print(f"wrote evidence bundle to {args.out}", file=sys.stderr)
        return 0
    md = export_markdown(paper, include=include)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    else:
        print(md, end="")
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate_store, format_calibration
    from .store import Store

    with Store(args.db) as store:
        data = calibrate_store(store, min_reviewed=args.min_reviewed, max_precision=args.max_precision)
    if args.write_allowlist:
        Path(args.write_allowlist).write_text(
            json.dumps(data["suggested_allowlist"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote allowlist to {args.write_allowlist}", file=sys.stderr)
    if args.format == "json":
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(format_calibration(data), end="")
    return 0


def cmd_eval(args) -> int:
    from .eval import compare_baseline, evaluate, format_eval

    tools, skip = _tool_args(args)
    if args.pubpeer and args.offline:
        raise SystemExit("--pubpeer sends DOIs to PubPeer and cannot be used with --offline")
    rules = load_rules(args.phrases, args.allowlist)
    result = evaluate(args.manifest, rules=rules, tools=tools, skip=skip,
                      min_priority=args.min_priority, top_k=args.top_k)
    diff = None
    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        diff = compare_baseline(result, base)
        result["baseline_diff"] = diff
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_eval(result, diff), end="")
    return 0


def cmd_curate(args) -> int:
    from .dossier import curate_issues, format_curate_summary

    if args.pubpeer and args.offline:
        raise SystemExit("--pubpeer sends DOIs to PubPeer and cannot be used with --offline")
    if args.metrics and args.offline:
        raise SystemExit("--metrics sends DOIs/ISSNs to OpenAlex and cannot be used with --offline")
    include = tuple(v.strip() for v in args.include.split(",") if v.strip()) or ("confirmed",)
    catalog = curate_issues(
        args.db,
        args.out,
        include=include,
        min_priority=args.min_priority,
        paper_ids=args.papers,
        pubpeer=args.pubpeer,
        metrics=args.metrics,
        copy_files=not args.no_copy_files,
        workers=_clamp_workers(args.workers),
    )
    if args.format == "json":
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
    else:
        print(format_curate_summary(catalog), end="")
    return 0


def cmd_opinion(args) -> int:
    from .opinion import review_store

    db = Path(args.db)
    if not db.is_file():
        raise SystemExit(f"review database not found: {db}")
    summary = review_store(
        db,
        min_priority=args.min_priority,
        batch=not args.direct,
        model=args.model,
        effort=args.effort,
        workers=_clamp_workers(args.workers),
        limit=args.limit,
        force=args.force,
        include_reviewed=args.include_reviewed,
    )
    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        regraded = ", ".join(f"{k}={v}" for k, v in sorted((summary.get("regraded") or {}).items())) or "none"
        verdicts = summary.get("verdicts") or {}
        print(
            f"Second opinion on {summary['db']}: {summary['ok']}/{summary['selected']} ok "
            f"({summary['errors']} errors) | regraded priorities: {regraded} | "
            f"verdicts: confirm={verdicts.get('confirm', 0)}, dismiss={verdicts.get('dismiss', 0)}, "
            f"uncertain={verdicts.get('uncertain', 0)}"
        )
    return 0


def cmd_triage_pack(args) -> int:
    from .dossier import build_triage_pack

    db = Path(args.db)
    if not db.is_file():
        raise SystemExit(f"review database not found: {db}")
    pack = build_triage_pack(
        db,
        args.out,
        min_priority=args.min_priority,
        include_reviewed=args.include_reviewed,
        limit=args.limit,
        workers=_clamp_workers(args.workers),
    )
    if args.format == "json":
        print(json.dumps(pack, indent=2, ensure_ascii=False))
    else:
        out_dir = Path(pack["out_dir"])
        print(
            f"Visual triage pack: {pack['total_papers']} paper(s), {pack['plates_rendered']} plate(s) rendered\n"
            f"  contact sheet: {out_dir / 'TRIAGE.html'}\n"
            f"  index JSON:    {out_dir / 'triage_index.json'}"
        )
    return 0


def cmd_follow_authors(args) -> int:
    from datetime import date

    from .harvest import Fetcher, run_jobs
    from .harvest.authors import (
        discover_author_works,
        extract_seed_papers,
        parse_roles,
        resolve_seed_authors,
        seed_followup_store,
    )
    from .store import Store

    def day(text):
        try:
            return date.fromisoformat(text) if text else None
        except ValueError:
            raise SystemExit(f"not a date (YYYY-MM-DD): {text}")

    if args.offline:
        raise SystemExit("`integrity follow-authors` queries OpenAlex/PMC and cannot be used with --offline")
    from_db = Path(args.from_db)
    out_db = Path(args.out_db)
    if not from_db.is_file():
        raise SystemExit(f"source database not found: {from_db}")
    if from_db.resolve() == out_db.resolve():
        raise SystemExit("--out-db must be a separate database from --from-db so author follow-up stays in an isolated data branch")

    try:
        author_roles = parse_roles(args.roles)
    except ValueError as exc:
        raise SystemExit(str(exc))

    include = tuple(v.strip() for v in args.include.split(",") if v.strip()) or ("confirmed",)
    tools, skip = _tool_args(args)
    workers = _clamp_workers(args.workers)
    file_roles = {r.strip() for r in args.files.split(",") if r.strip()}
    seeds = extract_seed_papers(from_db, include=include, paper_ids=args.papers)
    if not seeds:
        print(f"no seed papers matched in {from_db} (include={','.join(include)})", file=sys.stderr)
        return 0

    fetcher = Fetcher()
    print(f"resolving {', '.join(author_roles)} authors for {len(seeds)} seed paper(s) via OpenAlex...", file=sys.stderr, flush=True)
    authors = resolve_seed_authors(seeds, roles=author_roles, fetcher=fetcher)
    seed_dois = {str(s["doi"]) for s in seeds if s.get("doi")}
    works = list(
        discover_author_works(
            authors,
            exclude_dois=seed_dois,
            max_per_author=max(1, args.max_per_author),
            limit=args.limit,
            date_from=day(args.date_from),
            date_to=day(args.date_to),
            include_supplements="supplement" in file_roles,
            include_unlinked=args.include_unlinked,
            fetcher=fetcher,
        )
    )
    for a in authors:
        left = "" if args.include_unlinked or not a.unlinked_open_access else (
            f"; {a.unlinked_open_access} open-access paper(s) left out, possibly by other people with this name")
        print(f"{a.name}: {a.linked_papers} of {a.profile_papers} papers in the OpenAlex profile are linked to the seed paper{left}",
              file=sys.stderr, flush=True)
        if a.incomplete:
            print(f"{a.name}: the OpenAlex profile could not be read to the end; papers may be missing", file=sys.stderr, flush=True)

    if args.dry_run:
        payload = {
            "from_db": str(from_db),
            "out_db": str(out_db),
            "roles": list(author_roles),
            "seed_papers": len(seeds),
            "resolved_authors": [a.to_dict() for a in authors],
            "discovered_works": works,
        }
        if args.format == "json":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"Seed papers: {len(seeds)} | Resolved authors ({', '.join(author_roles)}): {len(authors)} | Follow-up works: {len(works)}")
            for a in authors:
                orcid_s = f" [{a.orcid}]" if a.orcid else ""
                print(f"  - {a.name} ({a.author_id}{orcid_s}) roles={','.join(a.roles)} from {', '.join(a.seed_dois)}")
            for w in works:
                print(f"  {w.get('doi') or w['key']}  {w.get('title') or ''}\n      {w['seed_author_name']}: {w['seed_author_link']}")
        return 0

    out_db.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(args.dir) if args.dir else out_db.resolve().parent / "papers"
    rules = load_rules(args.phrases, args.allowlist)
    with Store(out_db) as out_store:
        if not args.no_seed_originals:
            n_seeded = seed_followup_store(out_store, seeds, rules, tools=tools, skip=skip)
            if n_seeded:
                print(f"seeded {n_seeded} confirmed paper(s) into {out_db} for cross-paper reuse matching", file=sys.stderr, flush=True)
        batch = f"author_expansion roles={','.join(author_roles)} from={from_db.name}"
        new = out_store.add_jobs(works, batch)
        print(f"resolved {len(authors)} author(s), discovered {len(works)} follow-up paper(s) ({new} new)", file=sys.stderr, flush=True)

        index = _index(args)
        client = _client(args)
        started = time.time()

        def report(n, total, work, status, note):
            rate = n / max(time.time() - started, 1e-6) * 3600
            who = work.get("seed_author_name") or work.get("seed_author_id") or ""
            print(f"[{n}/{total}] {work['key']} ({who}): {status}, {note}  ({rate:.0f} papers/hour)", file=sys.stderr, flush=True)

        try:
            counts = run_jobs(
                out_store, fetcher, rules, folder, file_roles, args.keep, client, index,
                workers=workers + (1 if client else 0), report=report, tools=tools, skip=skip,
                pubpeer=args.pubpeer, approvals=args.approvals,
                phrases=tuple(args.phrases or ()), allowlist=tuple(args.allowlist or ()),
            )
            _look_up_approvals(args, out_store)
        except KeyboardInterrupt:
            print(f"stopped; resume with `integrity harvest --db {out_db}`", file=sys.stderr)
            return 1
        finally:
            if client is not None:
                client.close()
            if index is not None:
                index.close()
        jobs = out_store.job_counts()
    print(
        f"author follow-up run: {counts.get('done', 0)} checked, {counts.get('failed', 0)} failed, "
        f"{fetcher.bytes / 1e6:.0f} MB downloaded. Database: {', '.join(f'{v} {k}' for k, v in sorted(jobs.items()))}",
        file=sys.stderr,
    )
    print(f"review follow-up branch with: integrity review --db {out_db}", file=sys.stderr)
    return 0


def cmd_scan_bulk(args) -> int:
    from .bulk import BulkConfig, collect_items, parse_shard, resolve_bulk_tools, run_bulk_scan
    from .tools import parse_names

    manifest = Path(args.manifest) if args.manifest else None
    if not args.targets and manifest is None:
        raise SystemExit("provide at least one target path/folder/tarball or --manifest FILE")
    shard = None
    if args.shard:
        try:
            shard = parse_shard(args.shard)
        except ValueError as exc:
            raise SystemExit(str(exc))
    try:
        chosen_tools = resolve_bulk_tools(
            preset=args.preset,
            tools=parse_names(args.tools) or None,
            skip=parse_names(args.skip) or None,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    from .tools import drawing_filter_warning, select

    if warning := drawing_filter_warning(select(list(chosen_tools))):
        print(warning, file=sys.stderr, flush=True)
    items = collect_items(args.targets, manifest=manifest)
    cfg = BulkConfig(
        tools=chosen_tools,
        include_pdf_tables=args.include_tables,
        include_supplements=args.supplements,
        min_strength=args.min_strength,
        phrases=tuple(args.phrases or ()),
        allowlist=tuple(args.allowlist or ()),
    )
    last_print = [0.0]

    def _prog(s) -> None:
        now = time.perf_counter()
        if sys.stderr.isatty() and now - last_print[0] >= 1.0:
            last_print[0] = now
            print(
                f"\r  scanned {s.scanned} | hits {s.hits} | errors {s.errors} | {s.papers_per_sec:.1f}/s",
                end="",
                file=sys.stderr,
                flush=True,
            )

    summary = run_bulk_scan(
        items,
        Path(args.out),
        workers=args.workers,
        shard=shard,
        resume=args.resume,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        import_db=Path(args.import_db) if args.import_db else None,
        config=cfg,
        progress=_prog,
    )
    if sys.stderr.isatty() and last_print[0] > 0:
        print(file=sys.stderr)
    if args.format == "json":
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        rate = f"{summary.papers_per_sec:.1f} files/s" if summary.elapsed_seconds > 0 else "n/a"
        label = args.tools or args.preset
        print(
            f"Bulk scan ({label}) complete: {summary.scanned} scanned, {summary.hits} hits, "
            f"{summary.errors} errors, {summary.skipped_resume} skipped (resume) in "
            f"{summary.elapsed_seconds:.2f}s ({rate})"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "tools":
        return cmd_tools(args)
    if args.command == "models":
        return cmd_models(args)
    if args.command == "index":
        return cmd_index(args)
    if args.command == "harvest":
        return cmd_harvest(args)
    if args.command == "export":
        return cmd_export(args)
    if args.command == "calibrate":
        return cmd_calibrate(args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "curate":
        return cmd_curate(args)
    if args.command == "opinion":
        return cmd_opinion(args)
    if args.command == "triage-pack":
        return cmd_triage_pack(args)
    if args.command == "follow-authors":
        return cmd_follow_authors(args)
    if args.command == "scan-bulk":
        return cmd_scan_bulk(args)
    return cmd_review(args) if args.command == "review" else cmd_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
