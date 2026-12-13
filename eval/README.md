# Evaluation Benchmark (`eval/`)

Use `integrity eval` to measure **precision**, **recall**, **F1**, **false-positive rate**, and **precision@top-K** against a labeled corpus of known-problematic papers (e.g., retracted papers from PubPeer / Retraction Watch / Problematic Paper Screener) and clean cross-disciplinary controls.

## Manifest Format

Create a `.json` or `.jsonl` manifest listing local paper paths (resolved relative to the manifest file):

```json
[
  {
    "path": "papers/retracted_blot_01.pdf",
    "label": "flagged",
    "discipline": "biomedicine",
    "expected_categories": ["image_duplication", "misidentified_cell_line"]
  },
  {
    "path": "papers/clean_cs_01.pdf",
    "label": "clean",
    "discipline": "computer_science"
  }
]
```

## Running an Evaluation

```bash
# Save a baseline
integrity eval eval/manifest.json --out eval/baseline.json

# Compare a rule or threshold change against the baseline
integrity eval eval/manifest.json --baseline eval/baseline.json
```
