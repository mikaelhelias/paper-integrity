# Changelog

All notable changes to `integrity` are documented in this file.

## [Unreleased]

### Changed
- The distribution is named `paper-integrity`; the command and the Python module are still `integrity`.
- The README has a References section citing the work the checks build on, including the Problematic Paper Screener for the tortured-phrase list and its fingerprints.

### Added
- **Company web sites** (`integrity harvest web`, optional `web` extra): a Scrapy crawl of vendor product pages that keeps figures as served, follows robots.txt and crawl delays, respects vendors' terms through a registry (`--list-sites`), and passes linked posters and application notes to the paper checks.
- **Company papers** (`integrity harvest company`): open-access papers by a company's researchers, by name, OpenAlex ID or ROR ID.
- **Blot background checks** for saved web pages and image files: `shared-blot-backgrounds` (one background under different bands across a review database) and `blot-backgrounds` (painted patches, cloned noise), with a review view that narrows the grey levels around the membrane's tone.
- Image files (PNG, JPEG, WebP, GIF, TIFF) as documents; `--images` takes those found in folders.
- **Shared parts of photographs** on saved web pages: two pictures that show overlapping parts of one photograph are found when one is cropped, turned, mirrored, enlarged or stretched, within a page and across a review database. Places where the two copies show different content are marked.
- **Plates for figures shared between papers** in `integrity triage-pack` and `integrity curate`: the page of each paper, the two images side by side and both legends.
- **Plates for saved web pages** in `integrity triage-pack` and `integrity curate`, each with the captions of both pictures.
- **Measured values in other papers** (`cross-paper-values`): exact results with at least four significant digits (read counts, library yields, genome sizes, percentages) that two papers of a review collection both report. A pair is reported when it shares two such values, or one of six or more digits. Values quoted for the other paper's own species, totals of a whole sequencing run, identity percentages, table rows and values given by more than four papers are left out.

- **Reused approval and trial numbers** (`study-approvals`, opt-in with `--approvals`): finds ethics approval numbers given by many papers of one institution, within a review database and in Europe PMC, and reports how widely those papers differ in samples, people, countries and diseases. Numbers of tissue suppliers and public resources are left out. The paper's own ClinicalTrials.gov number is compared with the registered study.
- **Retraction and correction notices** (`publication-notices`): reports that a paper was retracted, corrected or given an expression of concern when its own file says so; `integrity curate` takes the manuscript status from it.

### Fixed
- **Images shared between papers**: two papers indexed at the same moment by parallel harvest workers no longer miss each other's panels; panels are now indexed one paper at a time.
- **AI-generated images**: the metadata record a PDF attaches to an image is read, not only the metadata inside the image file. China's AI-content label (GB 45438-2025) and the names of the files a figure was assembled from are recognised.
- **AI-use disclosure**: statements about AI and the paper's figures are read on their own, so a paper that used AI on a figure is no longer listed as declaring no AI use. A finding in the image metadata is set against what the authors state about their figures.
- **Duplicate images**: commands warn when the filter for charts, plots and schematics is off because the learned-feature model or onnxruntime is missing, and each report records whether it was on (`drawing_filter` in the tool status).
- **Duplicate images**: colour keys of plots and heat maps are left out also when they run in steps, have a frame, or lie on their side.
- **Cell lines**: HCT-8, TAD-2 and JHU-011 (no recorded problem) and HNE-1 and CNE-2Z (suspected, not registered) removed from the list. Only a statement that the line is misidentified lowers a finding; "authenticated by STR profiling" no longer does. Look-alikes such as `NF-KB`, `CHO-K1`, `WISH` staining, `BTB` domains and primer ends are not matched.
- **Cell lines**: the bundled list is now taken from Cellosaurus (CC BY 4.0) and credited in `THIRD_PARTY_NOTICES.md`; each entry names its Cellosaurus record, which findings, exports and the review view show. BT-B is given its recorded claimed origin (urinary bladder carcinoma, not breast).
- **PubPeer**: refused requests are repeated, and unanswered DOIs give a warning; `integrity curate` marks them `lookup_failed` instead of `unreported`.
- The DOI of JATS XML files is read from the file's own DOI field.
- **Titles of PDF files**: the title field is used only when the first page prints that title; otherwise the title is read from the page. Publishers' file names and titles left over from another article are no longer taken.
- **DOIs of PDF files**: DOIs split by a line break are joined, and those of checklists, notices, commentaries and cited articles are left out. The DOI in the file's metadata decides between several printed ones, or is used when none is printed.
- **Evidence export**: the report no longer states that a person reviewed the findings; it names the recorded verdict. For images shared with other papers, only this paper's own pages are drawn, and the other paper is named with its page.
- **Curated report**: figure legends from the article XML are kept in full, also those of figures split over several pages, and names of funders and institutions no longer carry their register numbers.
- **Figure legends in the curated report**: a picture gets the legend of the figure it belongs to, also when the caption is on the next page, set in spaced letters or named "Scheme". A panel without a legend is named as such instead of showing another figure's. The plates include the pair a review note describes.
- **Curated report**: a confirmed finding of a shared blot background is no longer left out.
- **Curated report**: papers whose findings are not confirmed are shown under "All Cases", with the findings marked as open.
- **Saved web pages**: photographs of the product (bottles, vials, boxes) and second copies of one picture are left out of the image checks and listed as warnings.
- **Blot background checks**: charts with a ruled grid are no longer taken for membranes, and the narrow flat gaps that image compression leaves no longer count as painted patches.
- **Image duplication**: the keypoint match gives the same result on every run, and copies saved at a slightly different width-to-height ratio are aligned before they are judged.
- **Author follow-up** (`integrity follow-authors`): papers by other people with the same name are left out. A paper is queued only when its co-authors, institution or printed ORCID tie it to the confirmed paper, the closest first; `--include-unlinked` brings back the rest. Profiles are read in full without an OpenAlex key (only the first page was), and PMC copies are used again (the ID format had changed).
- `integrity harvest issn` stopped with HTTP 401 after the first page of results without an OpenAlex key: numbered pages are used instead.

## [0.2.0] - 2026-12-10

### Added
- **DOCX manuscript parser** (`integrity.parse.docx`): extracts paragraphs, tables, hidden/white/microscopic runs, comments, metadata, and embedded figures with XXE/zip-bomb guards.
- **ICLAC misidentified cell-line detector** (`cell-lines`): bundled 85-line ICLAC register with strict adjacent-context matching for short aliases (`FL`, `KB`, `M14`, `WISH`), reference exclusion, and STR/acknowledgment downgrading.
- **Statistical & numerical consistency checks** (`statistics`): pure-Python exact p-value recomputation (`t`, `F`, `r`, `chi2`, `z`), GRIM mean checks, `k/N (%)` ratio checks, and cross-table duplicate numeric row detection.
- **Biomedical nucleotide reagent checks** (`reagents`): flags RT-qPCR/shRNA sequence collisions across different target genes, identical forward/reverse primer pairs, and invalid bases.
- **Provenance & ghostwriter clustering** (`provenance`, `provenance-cluster`): flags disposable contact domains, PDF creation/modification timestamp paradoxes, and hidden non-author metadata identities shared across unrelated papers in a review store.
- **Cross-paper text & table fingerprinting** (`cross-paper-text`): shingled paragraph and numeric-row indexing across a review database.
- **Additional harvesters**: `biorxiv`, `medrxiv`, and journal-level `issn` (via OpenAlex) alongside `pmc` and `arxiv`.
- **Reference & PubPeer signals**: Expression of Concern (EOC) and citation-concentration signals in reference screening, plus opt-in `--pubpeer` DOI lookups (off by default).
- **Evidence export, calibration, & evaluation**:
  - `integrity export` (and UI buttons) for confirmed-verdict Markdown reports and self-contained ZIP evidence bundles with rendered figure crops.
  - `integrity calibrate` (and UI dialog) for per-detector precision reports and `--allowlist` JSON generation.
  - `integrity eval` manifest-based precision/recall/FPR benchmark runner with baseline diffs.
- **Coherence-cluster triage & discipline-aware `ai-text`**: corroborating-signal clusters across detectors and CS/engineering vocabulary dampening.
- **CI & static typing**: GitHub Actions workflow running `pytest`, `ruff`, `mypy src` (0 errors across 68 files), and `node --check`.

### Improved
- **Image duplication precision & ranking**:
  - Drawn black-frame stripping, shift-aligned turn verification, and full-resolution locally contrast-normalized fine-detail verification for Western blot strips.
  - Multiplex immunofluorescence different-hue single-channel filter (`_different_channels`).
  - Pure-NumPy schematic/BioRender clipart, floating 3D protein-structure render, and text-only banner/header filters (including keypoint/DINOv2 sub-crop checks).
  - Caption/legend awareness for shared controls, zoomed insets, dedicated molecular-docking figures, and pure schematics (guarded against excusing multi-panel wet-lab figures).
  - Detail- and entropy-weighted pair ranking so complex multi-band gel and micrograph matches surface first.
- **Background-edit (`retouch`) precision**:
  - Sustained 3 px side-level offset and outer-slope ramp rejection (eliminating Coomassie inter-lane gutters and gradual lighting ramps).
  - Multi-hue colour-photo filter (eliminating IVIS bioluminescence mouse photos), narrow divider-rail rejection, and 2D expression-heatmap grid filter.
- **Review UI**: split static assets into `index.html`, `app.css`, and `app.js`; added dedicated renderers for shared text, cell lines, statistics, reagents, provenance clusters, and PubPeer; added calibration dialog and cluster badges; moved image comparison captions into a non-overlapping `.capbar` header.
- **Performance & hardening**: vectorized/memoized image and text pipelines, batched single-orientation DINOv2 panel-type prefetch, hardened parser/server/network limits, and fixed `store.py` integer `occurrences` handling.

## [0.1.0] - 2026-06-01

- Initial release with PDF, LaTeX, JATS XML, and plain-text screening, tortured phrases, leftover chatbot text, prompt injection, image duplication, edited backgrounds, reference checks, PMC/arXiv harvesting, and local review UI.
