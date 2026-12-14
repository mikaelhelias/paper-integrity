# Screening and review workflow

Use a separate directory for each collection. Keep the original manuscripts,
review database, notes and evidence together in private storage. The examples
use `data/`, which Git ignores in this repository.

## 1. Screen the collection

For a local collection, place the inputs under `data/papers/` and run

```sh
integrity review data/papers/ --db data/batch.sqlite --offline --no-serve
```

To collect open-access articles online instead, start a small batch with a
specific query. Check the source's access terms before increasing the limit.

```sh
integrity harvest pmc --query "soil moisture" --limit 20 --files pdf,xml --db data/batch.sqlite
```

Record the query, input selection, software version, optional models and tool
settings. Check the status of each tool. A failed or unavailable check gives
no information about the absence of a problem.

## 2. Review the evidence

```sh
integrity review --db data/batch.sqlite --offline
```

Inspect each finding in its original context. Keep uncertain findings open.
Record a verdict and a short explanation when the evidence supports a decision.

- **Images.** Compare the panels and legends side by side. Use flicker mode
  (`f`) to check fine detail. Look for declared controls, insets, alternative
  exposures and legitimate reuse with attribution.
- **Numbers.** Verify units, rounding, sample sizes, transformations and the
  source table. Check whether the methods describe simulated data.
- **Text and references.** Read the surrounding passage. Distinguish quotations
  and disclosures from the authors' own prose. Check each citation against the
  source record and any subsequent corrections.
- **Related papers.** Document the evidence linking records. Similar names,
  affiliations or approval numbers alone cannot establish a shared identity
  or a breach of research standards.

A confirmed verdict records the observed discrepancy. It makes no determination
about intent. Keep automated findings distinct from reviewer decisions.

## 3. Verify selected papers

When external queries are appropriate, recheck selected inputs with online
reference and discussion lookups. These send citation text and identifiers
to outside services. Keep confidential material offline.

```sh
integrity check data/papers/sample.pdf --references --pubpeer --format json --out data/verification.json
```

This command writes a separate report. Record the verification outcome in
the review interface before exporting. A missing search result can reflect
incomplete indexing or a service failure.

## 4. Export reviewed findings

```sh
integrity curate --db data/batch.sqlite --out data/confirmed_issues --offline
```

By default, curation selects papers with confirmed findings. Other open
findings on those papers may also appear. Check their individual verdicts.
Use `--no-copy-files` to omit archived manuscripts. Other exports can still
include identifying metadata, quotations and images.

Online curation options include `--metrics` for citation and journal statistics
and `--pubpeer` for discussion lookups. Omit `--offline` to enable them.
The two-year journal metric is mean citedness. A lookup marked `unreported`
found no comments at the time of the query. A failed lookup is recorded as
`lookup_failed`.

### Output files

| File or directory | Contents |
|---|---|
| `REPORT.html` | Offline review interface with evidence and filters |
| `issues.sqlite` | Review database and curated tables |
| `issues_papers.csv`, `issues_findings.csv` | Paper and finding records |
| `issues_index.json`, `CATALOG.md` | Machine-readable and human-readable indexes |
| `papers/`, `bundles/`, `crops/` | Source copies, reports and visual evidence where available |

### Database and CSV fields
- **`curated_papers` / `issues_papers.csv`**:
  - **Publication & Venue:** `slug`, `title`, `authors`, `author_count`, `journal`, `journal_abbrev`, `issn`, `publisher`, `article_type`, `has_supplement`, `pmcid`, `pmid`, `doi`, `doi_url`
  - **Temporal & Peer-Review Turnaround:** `published_year`, `published_date`, `received_date`, `accepted_date`, `review_days` (acceptance minus submission days), `curated_at`
  - **Open Access & Discipline:** `open_access_status` (`open_access` | `author_manuscript` | `unknown`), `license` (e.g. `CC BY 4.0`, `CC BY-NC-ND 4.0`), `field` (standardized broad discipline), `subjects_keywords`
  - **Geography & Funding Covariates:** `countries`, `institutions`, `corresponding_email_domains`, `funders`, `funder_count`
  - **Impact & Bibliometrics:** `citation_count` (OpenAlex / Crossref paper citations), `journal_impact_2yr` (OpenAlex 2-year mean citedness), `journal_h_index`, `metrics_source`
  - **Error Taxonomy & Outcomes:** `manuscript_status` (`published` | `corrected`/`retracted`), `pubpeer_status`, `pubpeer_comments`, `pubpeer_url`, `references_checked`, `references_total`, `references_found`, `references_retracted`, `references_eoc`, `references_mismatch`, `references_not_found`, `confirmed_findings`, `total_findings`, `error_types`, `confirmed_error_types`, `categories`, `primary_transformation`, `comparison_plate`, `comparison_plates`, `file_relpath`, `file_sha256`, `evidence_md`, `evidence_zip`.
- **`curated_findings` / `issues_findings.csv`**: one row per finding across **all categories** with full paper-level longitudinal covariates (`journal`, `publisher`, `published_year`, `open_access_status`, `license`, `field`, `countries`, `review_days`, `manuscript_status`, `citation_count`, `journal_impact_2yr`), standardized `error_type` & `error_subtype` (e.g. `image_integrity/vertical_flip`, `statistical_numerical/ratio_percentage_mismatch`, `reagent_cell_line/iclac_hela_contaminated`, `reference_integrity/expression_of_concern_citation`), `category`, `strength`, `status` (`confirmed` | `automated`), `verdict`, `operator`, `location_text`, `finding_title`, `specifics`, `evidence`, `reviewer_note`, and `comparison_plate`.
- **`longitudinal_snapshots` (append-only table in `issues.sqlite`)**: appends a timestamped `(observed_at, paper_slug, doi, journal, published_year, field, open_access_status, manuscript_status, pubpeer_status, pubpeer_comments, citation_count, journal_impact_2yr, confirmed_findings, total_findings, confirmed_error_types)` row on every curation run, enabling true time-series tracking of post-publication scrutiny (citation growth, time-to-PubPeer, comment growth, corrections, retractions).

## 5. Evaluate the checks

```sh
integrity calibrate --db data/batch.sqlite --write-allowlist data/allowlist.json
```

Review the proposed exclusions before using them. A queue selected for high
priority will bias estimates of overall performance. Use an independent
[labelled evaluation set](../eval/README.md) to measure false positives and recall.

## Optional follow-up

Keep author-based searches separate from the original collection. Preview
the matches before downloading related works.

```sh
integrity follow-authors --from-db data/confirmed_issues/issues.sqlite --out-db data/followup.sqlite --roles corresponding,first,last --max-per-author 25 --dry-run
```

Verify the supporting co-authors, affiliations or persistent identifiers
before attributing a paper to a researcher. Remove `--dry-run` to process
the selected works. Exclude this deliberately selected sample from estimates
of prevalence in the original collection.
