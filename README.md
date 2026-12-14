# paper-integrity

Screen research manuscripts for issues that merit closer review. Each finding
includes the evidence and its location so a reviewer can check the original
context. A flag alone cannot establish misconduct or intent.

The `paper-integrity` package installs the `integrity` command and the
`integrity` Python module.

## Quick start

Use Python 3.10 or later in an activated virtual environment. From the repository root, run

```sh
python -m pip install .
integrity check paper.pdf --offline
integrity review papers/ --offline --db review.sqlite
```

Replace the example paths with a local manuscript or a directory of papers.
The review command opens a local interface. For batch processing, see the
[screening and review workflow](docs/agentic-pipeline.md).

**Keep review data private.** Reports, logs, evidence bundles and databases can
include manuscript text, file paths, names, affiliations and reviewer notes.
Keep these under `data/` or outside the checkout. Inspect exports before sharing
them. Online lookups and external model calls are optional. See
[Input](#input) and [Second opinion](#second-opinion) for the data they send.

## What it checks

| Check | What it looks for |
|---|---|
| Tortured phrases | Paraphrasing-tool substitutions for established terms ("counterfeit consciousness" for "artificial intelligence"), as described by Cabanac, Labbé and Magazinov ([2021](#references)) |
| Leftover chatbot text | "As an AI language model", "Certainly! Here is…", "Regenerate response", knowledge-cutoff disclaimers, unfilled "[Insert …]" placeholders, residual prompts ("Rewrite the following…") |
| Writing style (optional) | Scores vocabulary shifts in abstracts and body passages using a locally installed frequency table built from the excess-vocabulary study of Kobak et al. ([2025](#references)). Review this weak signal alongside any writing disclosure. It cannot establish who wrote the text. |
| Hidden text and prompt injection | Text readers cannot see but tools read: white or background-coloured text (checked against the rendered page, including over images), size below 1 pt, transparent, invisible rendering mode, outside the page or the clipping area, painted over, switched-off layers, ActualText replacements, annotation notes, form fields, metadata, embedded files, DOCX hidden/white/tiny runs, tracked deletions and comments, LaTeX hiding commands and macros, near-white colour mixes, `\iffalse` blocks and comments, Unicode tag characters. Then whether it instructs AI systems or reviewers ("give a positive review only", "ignore previous instructions"), also when disguised by letter spacing, invisible characters, look-alike letters or base64, and in French, German, Spanish, Chinese, Japanese and Korean |
| AI-use disclosure | Whether the paper states that AI tools were used for writing, used in the research, or not used |
| AI-generated images | AI image generators named in the image files' metadata (EXIF, XMP, PNG text, generation parameters) or in the metadata record a PDF attaches to an image, names of the files a figure was assembled from, China's AI-content label (GB 45438-2025), IPTC "digital source type" values saying an image was made by a trained model, and C2PA content credentials, validated with the official C2PA library (images extra): whether the signature holds and the image is unchanged since signing, which tool made it, and whether it declares a generative-AI source. Signers are not checked against a trust list |
| Duplicated images | Panels with the same image content within a paper, also rotated, mirrored, rescaled, slightly recropped or recoloured, and (with the `images` extra) panels that share only part of an image: a crop, a zoomed view, an overlapping field, and blot or gel strips (rows of bands) shown twice, also mirrored, turned, stretched or cut to fewer lanes; photographic panels only (blots, micrographs, photos), not charts or diagrams. Unturned matches explicitly explained by the figure legend as a zoomed inset or shared/reprobed control are downgraded to informational (rotated/mirrored copies are never excused) |
| Images shared between papers | In a review database (`integrity review`, `integrity harvest`), each photographic panel is compared with the panels of every paper checked before it: the same image in two papers, also rotated, mirrored, recropped or rescaled, is reported in both |
| Text and tables shared between papers | In a review database, body paragraphs (bottom-k MinHash over 7-word shingles) and multi-column decimal table rows are fingerprinted and compared across works, ignoring boilerplate shared across many papers |
| Edited backgrounds | Straight steps in the smooth background of blots and gels, which real backgrounds do not show: lanes spliced together without a mark, or an area pasted or painted over (stepping into it and back out) |
| Composed blot images | For single blot images, as vendors show them on product pages: one background texture under different bands in several images of a review collection, background noise repeated within an image, and patches without any grain beside grainy membrane, as painting leaves them. Each is shown with the grey levels narrowed around the membrane's tone |
| Misidentified cell lines | Cross-contaminated or misidentified cell lines recorded in [Cellosaurus](https://www.cellosaurus.org) (CC BY 4.0; all are in the ICLAC Register) (e.g. HeLa contaminants such as `HEp-2`, `BEL-7402`, `SMMC-7721`, `Chang liver`) used in biomedical body text (excluding references), downgraded to informational when the text acknowledges misidentification |
| Biomedical nucleotide reagents | Extracts 18–35 nt PCR primer, siRNA and shRNA sequences and flags identical sequences (or exact reverse complements) assigned to different targets, identical Forward/Reverse primers for one target, or invalid 5'-3' nucleotide strings |
| Statistical and numerical consistency | Verifies reported test statistics (`t`, `F`, `r`, `chi²`, `z`) against their `p`-values (accounting for rounding intervals, one-tailed tests, and multiple-comparison adjustments), in the manner of statcheck (Nuijten et al., [2016](#references)), checks small-`N` integer/Likert-scale means with the GRIM test (Brown and Heathers, [2017](#references)), `k/N (%)` proportion arithmetic, and identical multi-column decimal rows repeated across distinct tables |
| PRNG / synthetic data signatures | Screens numeric series from PDF/SVG vector graphics (line plots, scatter plots, bar charts), manuscript tables, and Source Data spreadsheets (`.xlsx`, `.csv`, `.tsv`) affine-invariantly (plus linear-detrended residuals, lognormal, cumsum, and sorted modes) against deterministic PRNG outputs (NumPy MT19937/PCG64, Python `random`, R `set.seed` MT19937, MATLAB Ziggurat `randn`/`rand`/`norminv`, PyTorch CPU `rand`/`randn`) across ~1,115 common default seeds, downgrading disclosed simulation/synthetic contexts and filtering strip-plot x-jitter |
| Document provenance & metadata clusters | Flags disposable contact email domains and PDF creation/modification timestamp paradoxes; in a review collection, surfaces unrelated papers sharing the exact same hidden non-generic file metadata author absent from their visible author lists |
| Retraction and correction notices | Notices that the paper's own file links to (JATS XML from PubMed Central and publishers) or that its title states. The file knows only what was published when it was saved |
| Reused approval and trial numbers (opt-in) | With `--approvals`, ethics approval numbers given by several papers and what those papers have in common: types of sample, groups of people, countries and disease areas. Papers are compared within a review database and in Europe PMC's full texts, always together with the institution's town, as short numbers such as `2021-019` are used by many committees. The paper's own ClinicalTrials.gov number is compared with the registered study. Commercial tissue suppliers and public resources are left out (see [Reused approval numbers](#reused-approval-numbers)) |
| PubPeer comments (opt-in) | With `--pubpeer`, checks the paper's DOI and cited DOIs against PubPeer's public API for active comment threads (off by default; sends DOIs only) |
| References (opt-in) | Each reference is looked up in a local copy of OpenAlex when one is built, and online in Crossref, OpenAlex, arXiv, doi.org and PubMed: works that cannot be found, identifiers (DOI, arXiv ID, PMID) that belong to a different work, identifiers that do not exist, citations of retracted works or Expressions of Concern, and extreme single-author citation concentration |

Hidden text in a PDF can be checked in any PDF viewer. Text that is white, tiny,
transparent, covered or clipped is still there: search for its first words (Ctrl+F),
and the viewer highlights where it is, even on a blank-looking part of the page; or
drag-select that area and paste the selection into a text editor to read all of it.
Text in a switched-off layer appears when the layer is switched on in the viewer's
Layers panel. Each hidden-text finding repeats the steps that apply to it.

Images are read from the PDF (the images actually visible on the pages) or from
the image files a LaTeX source includes. A duplicated panel shown the same way
round is a weak signal, since an example image shown again or one input shown
with several results is common; a rotated or mirrored copy is a moderate one.
A single fluorescence channel shown next to the merged view that contains it is not
reported. Every matched pair must also agree in fine detail across most of the shared
area: fields of evenly spread cells under the same illumination, frame and scale bar
look alike as a whole but not in detail, and are not reported. Loading-control strips from different blots look much alike, so strips are
compared at full resolution on fine detail (band edges, specks, scratches, membrane
texture), which a copy repeats and a look-alike does not; strips with a single band
are not compared.
An image shared with another paper of the collection is a moderate signal: authors
may show their own published image again with a citation, so the finding asks the
reviewer to compare both panels and their legends. A panel found in three or more
other papers is taken for a shared graphic (a logo, a template drawing) and is not
reported. Each panel is kept in the database as a hash and a small grey copy
(about 3 kB); papers checked into a database before this check existed are compared
once they are checked again (`integrity review --rescan`).
Image metadata can be removed or edited, so its absence proves nothing.

Findings are graded `strong`, `moderate` or `weak`, grouped into corroborating
coherence clusters (`stealth_attack`, `image_manipulation`, `fabrication`,
`statistical_errors`, `stylistic_ai`, `study_approval`), and combined into a review priority
(`high`, `medium`, `low`, `none`) with the reasons listed. Wording that appears
in the reference list, inside quotation marks, or in a paper whose subject is
language models is weighted down.

### Reused approval numbers

Several papers may properly share one approval: follow-up analyses, stored samples used
within the approved scope, cohorts and tissue banks. The number alone therefore proves
nothing, and the finding asks the reviewer to compare the approval document with what each
paper did. What raises a finding is breadth:

- 3 papers of a review database, or 10 in Europe PMC, with the same number and institution: informational;
- the same, where at least one of sample types, groups of people, countries or disease areas varies widely: weak;
- 30 papers or more that vary in samples, people or countries: moderate, the highest grade given.

Approvals for animal work are compared within the database only and stay informational. A
trial number that ClinicalTrials.gov does not have, or has for another subject, is weak.

```
integrity review papers/ --approvals --db review.sqlite             # compare and look up
integrity review papers/ --approvals --offline --db review.sqlite   # within the database only
integrity check paper.pdf --approvals                               # one paper, looked up online
```

In a review database each number is looked up once and the answer is kept for 90 days. Europe PMC can
take half a minute for one search, so a run looks up at most 50 approval numbers, those that
most papers share first; run it again for more, or set `--approval-lookups N`. Papers checked
into a database without `--approvals` are read for numbers once they are checked again
(`--rescan`). The count comes from a full-text search limited to open full texts: it misses
papers Europe PMC cannot search, and may include a few where the digits mean something else.

## Input

- PDF
- Word manuscripts (`.docx`): paragraphs, tables, embedded images, comments,
  tracked deletions, hidden/white/micro-font text, and document metadata (read
  in memory using only the Python standard library).
- LaTeX source: a `.tex` file, a folder, or an arXiv source archive (`.tar.gz`
  or gzipped `.tex`). Archives are read in memory, never extracted.
- JATS XML (PubMed Central and most publishers' full-text XML)
- Source Data spreadsheets (`.xlsx`, `.csv`, `.tsv`, read in memory with the Python standard library)
- Plain text

Local screening reads the manuscript on your machine. Optional network checks
send selected data to external services. With `--references`, the text of
each reference (nothing else from the paper) is sent to the lookup services, except the
references the local reference index settles. With `--pubpeer`, DOIs are sent to PubPeer.
With `--approvals`, each approval number and the town of the paper's institution are sent
to Europe PMC, and trial numbers to ClinicalTrials.gov. With `--second-opinion`, the evidence for the findings is
sent to the Anthropic API (see [Second opinion](#second-opinion)). Use `--offline` for local checks on confidential material.

## Install

```
python -m venv .venv
.venv/Scripts/python -m pip install -e .[test]      # Windows
.venv/bin/python -m pip install -e .[test]          # Linux, macOS
```

Add `index` to the extras (`.[test,index]`) to build the local reference index
about 2.5 times faster, and `images` (`.[test,images]`, OpenCV) to find image panels
that overlap only in part and reused blot strips; without it, only whole-panel copies
are found. The `opinion` extra (`.[test,opinion]`) is needed for `--second-opinion`,
and the `fetch` extra (`.[test,fetch]`, or `pip install fetchpdf`) enables
`integrity harvest doi` for multi-source DOI/PMID and non-PMC SI/SM/data retrieval.
The `web` extra (`.[test,web]`, Scrapy and OpenCV, Python 3.11 or later) enables
`integrity harvest web` for company web sites.

The duplicate-image check finds more recropped, zoomed, recoloured and partly overlapping
copies with learned image features: install the `learned` extra (`.[test,learned]`,
onnxruntime) and download the model once (about 85 MB, DINOv2-small, Apache-2.0, from
Hugging Face; checked against its published checksum). With the model, panels that the
learned features call drawn (charts, plots, tables, schematics) are also left out of the
comparison, since shared axes, markers and legends are not image reuse:

```
integrity models download            # into INTEGRITY_MODELS, or the user data folder
integrity models status
```

Each panel's most similar panels by these features are then matched pair by pair with
keypoints, and reported only when at least 50 points agree and the shared area correlates.
It adds about a minute of computing per image-heavy paper. Nothing is downloaded unless
asked, and the check works as before without the model.

Python harvest launchers can share one CUDA process among all screening workers.
Inside the script's `if __name__ == "__main__"` guard, wrap the existing harvest
call in `with shared_gpu(runtime):` after importing `shared_gpu` from
`integrity.images.gpu`. Set `runtime` to a `pathlib.Path` containing an isolated
installation of ONNX Runtime GPU and its CUDA libraries, or use `None` if the
environment already supports CUDA. Keep the model and the learned dependencies
available to each worker. The process checks the model checksum and runs a CUDA
warmup before the harvest starts. If inference fails during the run, workers log
the error and retry the batch locally with DINOv2.

### Optional writing-style vocabulary

The `ai-text` check needs a frequency table. Follow the
[local setup instructions](THIRD_PARTY_NOTICES.md) to build it once. If the table
is absent, the JSON report records `not run` and gives the setup command.
Other checks work without this table.

## Use

```
integrity check paper.pdf
integrity check paper.pdf --format json --out report.json
integrity check arxiv-source.tar.gz
integrity check *.pdf --phrases more_tortured_phrases.tsv
integrity check paper.pdf --references
integrity check paper.pdf --references --cache /path/to/cache --contact you@example.org
```

### Tools: one per check

Each check is a separate tool with its own version; `integrity tools` lists them with
the input each works on and what it uses.

| Tool | Finds |
|------|-------|
| `tortured-phrases` | garbled synonyms of established terms, in the text and in reference titles |
| `chatbot-text` | chatbot replies and prompts left in the text |
| `ai-text` | passages worded like LLM-edited text (style words far more frequent since chatbots: "delves", "underscores", "showcasing"); a weak signal |
| `hidden-text` | text readers cannot see but tools read |
| `prompt-injection` | instructions to AI systems or reviewers, hidden or visible |
| `references` | the reference list; with `--references` or a local index, each reference looked up |
| `ai-disclosure` | the paper's statement on AI use |
| `ai-images` | images that say they were made with generative AI: generator names in their metadata, and C2PA content credentials, validated (formerly `image-metadata`, a name still accepted) |
| `image-duplication` | the same image content twice in a paper, blot strips included |
| `edited-backgrounds` | splices and pasted or painted areas in blot and gel backgrounds |
| `cross-paper-images` | the same image in two papers of a review collection |
| `blot-backgrounds` | painted patches and cloned noise in the background of a single blot image (web pages and image files) |
| `shared-blot-backgrounds` | one blot background under different bands in a review collection (web pages and image files) |
| `cross-paper-text` | near-identical paragraphs or multi-column decimal table rows in two papers of a review collection |
| `cross-paper-values` | exact measured results (read counts, library yields, genome sizes, percentages) that two papers of a review collection both report for different subjects |
| `cell-lines` | known misidentified or cross-contaminated cell lines (from Cellosaurus) in biomedical text |
| `reagents` | PCR primer, siRNA and shRNA sequence collisions, identical F/R primers, and invalid 5'-3' sequences |
| `statistics` | statistical (`t`, `F`, `r`, `chi²`, `z` vs `p`) and numerical (GRIM, `k/N (%)`, repeated table rows) inconsistencies |
| `prng-data` | plotted, tabulated, or spreadsheet numeric series matching deterministic PRNG outputs (NumPy, Python, R, MATLAB Ziggurat/rand/norminv, PyTorch CPU) on common seeds |
| `provenance` | disposable author email domains and PDF timestamp paradoxes |
| `cross-paper-provenance` | unrelated papers in a review collection sharing the same hidden metadata author |
| `publication-notices` | retraction, expression-of-concern and correction notices recorded in the paper's own file (publishers' XML, marked titles) |
| `study-approvals` | one ethics approval number given by studies that differ in samples, people, countries or diseases, and trial numbers registered for another subject (opt-in: `--approvals`) |
| `pubpeer` | active PubPeer comment threads for the paper's DOI and cited DOIs (opt-in: `--pubpeer`) |

```
integrity check paper.pdf --tools prompt-injection,hidden-text      # some tools only
integrity check papers/ --skip image-duplication                     # all but one
integrity run references papers/ --references                        # the same, tool first
integrity check papers/ --out results.jsonl --workers 4              # a batch: one report per line
integrity check papers/ --out results.jsonl --resume                 # add only papers not done yet
integrity review papers/ --rescan --tools image-duplication --db review.sqlite
```

- A paper is read once; every chosen tool runs on that reading. A tool that does not
  apply (image tools on JATS or plain text) is reported as not run, and a tool that fails
  is reported without stopping the others.
- Each report lists the tools that ran, their versions, how long each took and how many
  findings it made; each finding names its tool.
- Folders are searched for papers (PDF, Word `.docx`, LaTeX archives, JATS XML). `--workers` (1 to 4)
  checks several papers at a time (including `integrity review --workers`). With a `.jsonl` output each report is written as soon
  as its paper is done, so an interrupted batch keeps its results; `--resume` skips the
  papers already written with the same tools at the same versions.
- `--allowlist FILE` suppresses venue- or domain-specific benign tortured phrases, leftover patterns,
  cell lines, or categories (can be generated from reviewer verdicts via `integrity calibrate`).
- In a review database, a run of some tools (`--rescan --tools ...`) replaces only those
  tools' findings; the other tools' findings and every verdict stay. The reference lookups
  of `integrity review --references` run the references tool only, and merge the same way.

### Bulk screening (`scan-bulk`)

For corpus-scale screening (hundreds of thousands to millions of papers from local mirrors, bulk `.tar.gz` archives, or a PMC/S3 manifest), `integrity scan-bulk` runs across all CPU cores with bounded memory, deterministic `--shard K/N` partitioning, checkpoint `--resume`, and hits-only JSONL output (optionally importing hits straight into `review.sqlite`). Choose `--preset prng` (default, lazy vector fast-path), `--preset fast` (all non-image local tools), `--preset full` (all single-paper local tools), or explicit `--tools`:

```bash
integrity scan-bulk /data/pmc_tarballs/ --preset prng --out prng_hits.jsonl --resume
integrity scan-bulk /data/pmc_tarballs/ --preset fast --out fast_hits.jsonl --workers 32 --resume
integrity scan-bulk --manifest pmc_oa_list.csv --preset full --shard 1/100 --out shard01.jsonl --resume
integrity scan-bulk papers/ --preset fast --out hits.jsonl --import-db hits.sqlite
integrity review --db hits.sqlite
```

### Batches from arXiv, PubMed Central, bioRxiv, medRxiv, journal ISSNs and DOI/PMID lists

```
integrity harvest arxiv --category cs.CL --from 2026-11-01 --to 2026-11-07 --limit 500 --db review.sqlite
integrity harvest arxiv --query "maize root" --limit 100 --db review.sqlite --references
integrity harvest pmc --query "soil microbiome" --from 2026-11-01 --limit 200 --db review.sqlite
integrity harvest biorxiv --category "molecular biology" --from 2026-11-01 --limit 100 --db review.sqlite
integrity harvest medrxiv --query "clinical trial" --from 2026-11-01 --limit 100 --db review.sqlite
integrity harvest issn --issn 1234-5678 --from 2026-01-01 --limit 100 --db review.sqlite
integrity harvest doi --from-file dois.csv --files pdf,xml,supplement --db review.sqlite
integrity harvest --db review.sqlite             # finish the jobs left by an interrupted run
integrity review --db review.sqlite              # then review the results
```

Finds papers at the source, downloads them, checks them and stores the reports in the
review database:

- **arXiv:** by words (all required, or arXiv's own query syntax), categories and
  submission dates; downloads the PDF and the LaTeX source. arXiv allows one request
  every three seconds, so about 500 papers an hour.
- **PubMed Central:** open-access articles by search words and the date they were
  added to PMC, from the public PMC bucket; downloads the JATS XML (with structured
  references) and the PDF when the licence includes one. Pass `--files pdf,xml,supplement`
  to also download supplementary PDF, DOCX, and Source Data (`.xlsx`/`.csv`/`.tsv`) files from the same PMC bucket folder
  (grouped under the same work so main-vs-supplement overlaps are not flagged as cross-paper
  reuse). About 1,500 articles an hour.
- **bioRxiv / medRxiv:** preprints by date window, optional category and query words
  via the official bioRxiv/medRxiv Content Detail API; downloads PDFs and JATS XML.
- **Journal ISSN (`issn`):** open-access articles for any journal ISSN via the OpenAlex
  Works API, downloading available open-access PDFs.
- **DOI / PMID lists (`doi`, optional `fetch` extra / `pip install fetchpdf`):** resolves
  DOIs and PMIDs from `--id` and/or `--from-file` (`.txt`, `.csv`, `.tsv`, `.jsonl`) via
  `fetchpdf`'s multi-source fallback chain (Unpaywall, Europe PMC, Crossref, OpenAlex,
  Semantic Scholar, CORE, OSF, Figshare, SSRN, DataCite). Downloads native PDFs, JATS XML,
  publisher supplementary materials (`--files pdf,xml,supplement`), and linked dataset
  deposits (`data`) into one isolated folder per work so main-vs-supplement files are never
  cross-flagged. Standalone `fetchpdf` output folders (`<stem>.pdf` + `<stem>_1.pdf` /
  `<stem>_data_artifacts/`) are also grouped automatically by `integrity review`.
- `--keep flagged` (default) keeps the files of papers with any finding and deletes
  the rest; `--keep all` or `--keep none` to change that. Files go to `papers/` next
  to the database (`--dir` to change it).
- With `--references`, the references of each paper are looked up once, in the file
  that lists them most reliably (JATS XML, then LaTeX, then PDF).
- Every paper is a job in the database: a stopped run continues where it ended,
  papers already checked are never fetched again, and failed downloads are retried
  up to three times.
- Downloads keep to each service's published limits (arXiv: one request every three
  seconds, one connection). Downloaded papers are for your own screening; arXiv's
  and PMC's terms do not allow serving them to others.

### Company web sites and company papers

```
integrity harvest web --list-sites                                   # known vendors and their rules
integrity harvest web --site vendor.example --limit 50 --random --db vendors.sqlite
integrity harvest web --site small-vendor.example --match "western|antibody" --db vendors.sqlite
integrity harvest company --company "Example vendor" --query "western blot" --limit 50 --db vendors.sqlite
integrity review images/ --images --db vendors.sqlite                # images saved by hand
integrity review --db vendors.sqlite
```

`web` reads a site's sitemaps (or follows its links when it has none) and saves the figures of
each page: the largest version offered, byte for byte as served, with caption, address and
SHA-256. Blots, microscopy and flow cytometry are told apart by caption and file name. Linked
posters, application notes and white papers (PDF) go through the checks for papers. Photographs of
the product itself and second copies of a picture are left out, with a warning that names them. Every check
that applies runs on the images; to find backgrounds shared between vendors, use one database
for all of them.

- **Rules are followed.** robots.txt is always obeyed, requests go out one at a time with at
  least 2 seconds between them (more where the site asks for it), and a site that refuses or
  shows a challenge page is left alone. `--list-sites` says which vendors' terms forbid automated
  access; those are not crawled unless the company has given permission (`--have-permission`).
  For them, and for sites that turn automated clients away, save the images by hand and use
  `--images`. For any other site, read its terms first.
- **Pages are kept** (`--keep none` to change that), and a later crawl that finds other images
  is stored beside the earlier one: vendors replace images without notice.
- Vendors' images are protected by copyright. They are downloaded for checking, not for
  publication.
- `company` finds open-access papers with an author at the company through OpenAlex. Small
  companies are often missing there.
- The blot checks point to images to look at. A shared background can be legitimate (a membrane
  probed again, two crops of one exposure) and compression can flatten a background, so the
  uncropped original decides. A clean result says little: most painted images are not found.
- Set `INTEGRITY_OPENALEX_KEY` to a free OpenAlex key for larger `issn` and `company` searches.

### Review screen

```
integrity review papers/ --db review.sqlite
integrity review --db review.sqlite                 # reopen an existing review
integrity review new.pdf --db review.sqlite --no-serve
integrity review papers/ --db review.sqlite --references --index /path/to/integrity-index
```

Checks the papers (files, or folders of PDFs and LaTeX archives), stores the reports
in a SQLite database and opens a local review page in the browser:

- a queue of papers ranked by priority, filtered by review status (to review,
  reviewed, confirmed), priority and kind of finding (image copies, images in other
  papers, edited backgrounds, hidden text, prompt injection, chatbot text, tortured
  phrases, references, image metadata), with search and sorting; each paper shows
  what was found and how much of it has been reviewed;
- per paper, a checklist of its findings, then each finding with what to check and
  its evidence: the two images of a duplicated pair side by side, the second turned
  back to match the first, with *Flicker* to alternate them in one frame (a copy stands
  still, a different image jumps), contrast boost, and the pair outlined on the whole
  figure; the **figure legend** beside the images, from the article's JATS XML when
  there is one (panel letters in bold), else from the caption on the PDF page; hidden
  text revealed, the matched words highlighted, the LaTeX source with the line marked;
- links to open the PDF itself at the page, the paper online, and its PubPeer page;
- a verdict per finding (*problem confirmed*, *benign*, *false positive*) and a note;
  verdicts are kept when the same file is checked again;
- exports of confirmed findings as plain text (`summary.txt`), evidence-based
  Markdown (`export.md`), or a self-contained ZIP evidence bundle (`export.zip`) with
  annotated page/figure PNG crops.

### Exporting confirmed findings

```
integrity export --db review.sqlite --paper 1 --format md --out paper1.md
integrity export --db review.sqlite --paper 1 --format zip --out paper1-evidence.zip
```

### Curating a documented issues database & cross-PubPeer validation

Promote verified findings from a screening database into a separate, self-contained issues database (`issues.sqlite`, `CATALOG.md`, `issues_index.json`, archived PDFs/XMLs, `.md`/`.zip` evidence bundles, and untruncated context/zoom crops) with batched PubPeer cross-validation (`unreported` vs. `already_on_pubpeer`):

```
integrity curate --db review.sqlite --out data/confirmed_issues --pubpeer
integrity review --db data/confirmed_issues/issues.sqlite
```

See the [workflow guide](docs/agentic-pipeline.md) for review criteria and export formats.

### Calibration and domain allowlists

Reviewer verdicts stored in a review database can be used to measure per-tool and
per-rule precision and generate a domain/venue allowlist for noisy rules:

```
integrity calibrate --db review.sqlite
integrity calibrate --db review.sqlite --write-allowlist allowlist.json
integrity check papers/ --allowlist allowlist.json
```

### Evaluation benchmark

Measure precision, recall, F1, false-positive rate and `precision@K` against a
labeled manifest of flagged and clean papers (see [eval/README.md](eval/README.md)):

```
integrity eval eval/manifest.json --out eval/baseline.json
integrity eval eval/manifest.json --baseline eval/baseline.json
```

Keys (`?` lists them): `n`/`p` next/previous paper, `j`/`k` next/previous finding,
`]`/`[` next/previous image pair, `f` flicker, `t` second image as printed or turned,
`b` boost contrast, `v` enlarge the evidence, `1` problem confirmed, `2` benign,
`3` false positive, `0` clear. After a verdict the next unreviewed finding is selected.

The page is served on 127.0.0.1 only. Papers already in the database are skipped
unless `--rescan` is given.

### Reference check

- References are read from the LaTeX `.bbl` file when a source archive is given
  (most reliable), or, when the source has no `.bbl`, from the entries of its `.bib`
  files that the paper cites; otherwise from the reference section of the PDF or text.
- Each reference is classified as *found*, *not found*, *mismatch* (its DOI,
  arXiv ID or PMID belongs to an unrelated work and the cited work cannot be found
  under its own title), *unverifiable* (books, software, web pages, reports, theses,
  works before 1950) or *error* (a service could not be reached; nothing is concluded).
- One reference that cannot be found is a weak signal: indexes have gaps. Several,
  or a large share of the checkable references, is a strong one.
- Lookups are batched where the services allow it (DOIs, arXiv and PubMed IDs,
  arXiv title searches), run in parallel across services, cached (default: the
  user cache folder; `--cache DIR` or the `INTEGRITY_CACHE` variable to change it)
  and kept within each service's limits, including the limits Crossref announces
  in its responses. Anonymous Crossref clients get one request at a time, which
  sets the pace: about 30 seconds per paper.
- `integrity review` runs the fast checks on every paper first, so the queue is
  complete within minutes, then adds reference results for several papers at a
  time as they arrive. `--contact EMAIL` passes an address to Crossref and OpenAlex,
  which gives access to their faster "polite" pools.
- OpenAlex needs a free API key for more than a small daily budget shared by
  everyone on the same network: set `INTEGRITY_OPENALEX_KEY` (or `--openalex-key`).
  Without OpenAlex, references are searched in Crossref and arXiv, and the report
  notes that "not found" results are less certain. A service that refuses requests
  for longer than 30 seconds is skipped for the rest of the run.

### Second opinion

```
integrity check paper.pdf --second-opinion
integrity check papers/ --second-opinion --batch --format json --out reports.json
```

The checks flag generously, and many findings have an innocent explanation that a
reader sees at once: the legend says a control is shown again, a panel is labelled as
a zoomed view of another, a phrase is the field's own term. With `--second-opinion`, a
language model (Claude, through the Anthropic API) judges each finding against its
evidence and adds to the report:

- a verdict for each finding (`confirm`, `dismiss` or `uncertain`) with its reason;
- clear problems in the material it was given that no finding covers;
- the review priority worked out again without the dismissed findings.

The checks' own findings and priority stay as they are; the second opinion is advice for
the reviewer. A dismissal of hidden text or text addressed to AI systems is shown but
never applied, since the paper text sent with such a finding may itself try to steer the
verdict.

What is sent, per paper: the findings (strongest twelve), crops of the image panels they
name (up to sixteen), and the text of the pages they are on, which holds the figure
legends; for papers without pages (LaTeX source, plain text), the paper's text without
the reference list. Panels of other papers in a review collection are named but not sent.
Each report lists what was sent and what was not.

- Only papers with review priority `medium` or above get a second opinion; change this
  with `--min-priority`.
- `--batch` sends all papers as one Message Batches job, at half the price; results
  usually arrive within an hour, and the command waits for them.
- `--model` (default `claude-opus-5-5`) and `--effort` (`low` to `max`, default
  `medium`) set the model and how much it reasons per paper.
- The API key is read from `ANTHROPIC_API_KEY`, or from a profile set up with
  `ant auth login`.
- The model may decline to review a paper (for example some biomedical content); the
  report then says so. Direct requests (without `--batch`) retry a declined request on
  another model first.

### Local reference index (for large batches)

Online services allow only a few requests per second (arXiv one every three
seconds), so checking references online takes about a minute per paper. A local
copy of the [OpenAlex](https://openalex.org) works snapshot (CC0) answers in
milliseconds, needs no network and sends nothing anywhere:

```
integrity index check      # what a build or update would download
integrity index update     # build the index, or bring it up to date
integrity index status
integrity check *.pdf --references               # index first, online only for what it cannot settle
integrity check *.pdf --references --offline     # index only
integrity review papers/ --references --no-serve # a whole folder into the review queue
```

- The first build streams the whole snapshot (about 675 GB in 1,900 parts, about
  465 million works) and keeps only what matching needs: title, first author,
  year, DOI, arXiv ID, PMID, type, retraction flag, volume and first page. The
  downloaded parts are never written to disk; the index itself takes about
  100–150 GB. Expect several hours, depending on the connection.
- It runs below normal priority with two parts read at a time (`--workers`, at
  most 4). Stopping it (Ctrl+C, or *Stop* on the review screen) loses nothing:
  the next `integrity index update` continues where it ended.
- An update reads only the parts that are new in the snapshot (OpenAlex publishes
  a new one every quarter) and replaces works that changed.
- The review screen shows the index state in its header. Its panel has *Check for
  update*, *Update now* / *Build index* and *Stop* buttons, and an *Update
  automatically* switch: the screen then checks weekly for a new snapshot and
  downloads only what changed.
- Default folder: the user data folder; `--index DIR` or `INTEGRITY_INDEX` to
  change it.
- Works published after the snapshot are looked up online (unless `--offline`).

Exit code: 0 when every file was checked, 1 when some files could not be read,
2 when none could.

## Tortured-phrase list

The built-in list is a small seed of well-documented examples, mostly from
computing; on its own it misses most tortured phrases in other fields. Most of its
phrases are also among the fingerprints of the
[Problematic Paper Screener](https://dbrech.irit.fr/pls/apex/f?p=9999) (Cabanac,
Labbé and Magazinov, [2022](#references)), which collects tortured phrases found
in the literature. Larger lists can be added with `--phrases FILE`, either one
`phrase<TAB>established term` per line or a CSV file with a header row naming a
`FINGERPRINT` (or `PHRASE`) column and an `EXPECTED` column. The Problematic Paper
Screener publishes its tortured-phrase fingerprints in that CSV form; cite it when
you use them. Its search queries that need more than one phrase (`AND`, `NOT`,
proximity) are left out.

```
integrity check *.pdf --phrases tortured_fingerprints.csv
```

Phrase matching ignores case and hyphens and accepts a plural on the last word, but
a phrase does not run across sentence or clause punctuation; one listed phrase
counts once however it is spelt.

## Tests and linting

With the virtual environment active, run

```
python -m pip install -e ".[dev]"
python -m pytest
ruff check src tests
python -m mypy src
node --check src/integrity/review/static/app.js
```

Some integration tests require optional extras or
[external test data](THIRD_PARTY_NOTICES.md).

## References

The checks build on the following work. Please cite it alongside this software
where it applies.

- Bairoch A (2018). The Cellosaurus, a cell-line knowledge resource. *Journal of
  Biomolecular Techniques* 29(2):25–38. [doi:10.7171/jbt.18-2902-002](https://doi.org/10.7171/jbt.18-2902-002)
  — source of the bundled misidentified cell-line list.
- Bik EM, Casadevall A, Fang FC (2016). The prevalence of inappropriate image
  duplication in biomedical research publications. *mBio* 7(3):e00809-16.
  [doi:10.1128/mBio.00809-16](https://doi.org/10.1128/mBio.00809-16) — background
  for the image-duplication checks.
- Brown NJL, Heathers JAJ (2017). The GRIM test: a simple technique detects
  numerous anomalies in the reporting of results in psychology. *Social
  Psychological and Personality Science* 8(4):363–369.
  [doi:10.1177/1948550616673876](https://doi.org/10.1177/1948550616673876) — the GRIM check.
- Cabanac G, Labbé C, Magazinov A (2021). Tortured phrases: a dubious writing
  style emerging in science. Evidence of critical issues affecting established
  journals. arXiv:2107.06751. [doi:10.48550/arXiv.2107.06751](https://doi.org/10.48550/arXiv.2107.06751)
  — the tortured-phrase check.
- Cabanac G, Labbé C, Magazinov A (2022). The "Problematic Paper Screener"
  automatically selects suspect publications for post-publication (re)assessment.
  arXiv:2210.04895. [doi:10.48550/arXiv.2210.04895](https://doi.org/10.48550/arXiv.2210.04895)
  — the screener and its tortured-phrase fingerprints, at
  <https://dbrech.irit.fr/pls/apex/f?p=9999>.
- Capes-Davis A, Theodosopoulos G, Atkin I, et al. (2010). Check your cultures!
  A list of cross-contaminated or misidentified cell lines. *International Journal
  of Cancer* 127(1):1–8. [doi:10.1002/ijc.25242](https://doi.org/10.1002/ijc.25242)
  — the ICLAC Register of Misidentified Cell Lines
  (<https://iclac.org/databases/cross-contaminations/>), which every listed line is in.
- Kobak D, González-Márquez R, Horvát EÁ, Lause J (2025). Delving into
  LLM-assisted writing in biomedical publications through excess vocabulary.
  *Science Advances* 11(27):eadt3813. [doi:10.1126/sciadv.adt3813](https://doi.org/10.1126/sciadv.adt3813)
  — the optional writing-style check.
- Nuijten MB, Hartgerink CHJ, van Assen MALM, Epskamp S, Wicherts JM (2016). The
  prevalence of statistical reporting errors in psychology (1985–2013). *Behavior
  Research Methods* 48(4):1205–1226. [doi:10.3758/s13428-015-0664-2](https://doi.org/10.3758/s13428-015-0664-2)
  — statcheck (<https://cran.r-project.org/package=statcheck>), which the
  test-statistic check follows.
- Oquab M, Darcet T, Moutakanni T, et al. (2023). DINOv2: learning robust visual
  features without supervision. arXiv:2304.07193. [doi:10.48550/arXiv.2304.07193](https://doi.org/10.48550/arXiv.2304.07193)
  — the optional learned image features.
- Priem J, Piwowar H, Orr R (2022). OpenAlex: a fully-open index of scholarly works,
  authors, venues, institutions, and concepts. arXiv:2205.01833.
  [doi:10.48550/arXiv.2205.01833](https://doi.org/10.48550/arXiv.2205.01833) —
  harvesting, metrics and the local reference index.

Standards used by the AI-image check: the
[C2PA technical specification](https://spec.c2pa.org/specifications/) for content
credentials, and the IPTC NewsCodes
[Digital Source Type](https://cv.iptc.org/newscodes/digitalsourcetype/) vocabulary.
Online lookups use the public services of Crossref, OpenAlex, PubMed and PMC,
Europe PMC, arXiv, bioRxiv and medRxiv, ClinicalTrials.gov and PubPeer; their
terms of use apply.

## Licence

Copyright (C) 2026 Mikael Elias

Released under the [GNU Affero General Public License](LICENSE), version 3 or
later (`AGPL-3.0-or-later`). See [third-party resources](THIRD_PARTY_NOTICES.md)
for the bundled cell-line data (Cellosaurus, CC BY 4.0) and for optional data and models.
