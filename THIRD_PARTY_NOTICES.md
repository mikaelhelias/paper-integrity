# Third-party data and models

## Bundled data: misidentified cell lines

`src/integrity/rules/misidentified_cell_lines.tsv` is adapted from
[Cellosaurus](https://www.cellosaurus.org), which is licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0). The file is a selection of cell lines whose Cellosaurus record
reports a "Problematic cell line" comment. For each line, it summarises the
claimed origin and the authentic identity in its own words, adds alternative
spellings of the name, and gives the accession of the record it was taken from.
Cellosaurus does not endorse this software.

Cellosaurus asks users to cite: Bairoch A. The Cellosaurus, a cell line
knowledge resource. *J. Biomol. Tech.* 29:25-38 (2018).
doi:[10.7171/jbt.18-2902-002](https://doi.org/10.7171/jbt.18-2902-002).

# Optional resources

The source tree and Python package exclude the following data and models.
The core checks work offline without them.

## Writing-style vocabulary

Use the [source data for the excess vocabulary study](https://github.com/berenslab/llm-excess-vocab)
to reproduce the frequency table locally. Download the repository archive and
extract it outside this checkout. Keep the original bytes and directory layout
for `LICENSE`, `results/excess_words.csv` and `results/yearly-counts.csv.gz`.

From the environment where you installed `integrity`, pass the extracted
directory to the builder.

```sh
python -m integrity.vocabulary /path/to/llm-excess-vocab
```

The builder checks the three SHA-256 digests, then writes `ai_vocabulary.tsv`
to the models directory. Set `INTEGRITY_MODELS` before building and screening
to use a custom location. The table includes the upstream MIT notice. Keep
that notice with any local copies.

The check uses the study's style-word classification. It estimates the share
of edited abstracts containing each word from its 2021 and 2024 frequencies,
assuming a 13.5% edited share in 2024. It retains words with at least 20
occurrences in 2021 and a log frequency ratio of at least one. These estimates
depend on the corpus and may transfer poorly across disciplines.

Study: Kobak D, González-Márquez R, Horvát EÁ, Lause J (2025). Delving into
LLM-assisted writing in biomedical publications through excess vocabulary.
*Science Advances* 11(27):eadt3813.
doi:[10.1126/sciadv.adt3813](https://doi.org/10.1126/sciadv.adt3813).

## Signed JPEG integration test

With the `images` extra installed, set `INTEGRITY_C2PA_SAMPLE` to the local path
of `tests/fixtures/C.jpg` from [c2pa-python](https://github.com/contentauth/c2pa-python).
The fixture used for the test has SHA-256
`4cbac1af485155f878d12a610da851c2938f2ce886189c61d9da7a0a43bd00b5`.
The upstream project provides MIT and Apache-2.0 licensing options.

## Image features

`integrity models download` retrieves the
[DINOv2-small ONNX model](https://huggingface.co/onnx-community/dinov2-small).
See the [original model card](https://huggingface.co/facebook/dinov2-small)
for model details and the Apache-2.0 licence. Model: Oquab M, Darcet T,
Moutakanni T, et al. (2023). DINOv2: learning robust visual features without
supervision. arXiv:2304.07193.
doi:[10.48550/arXiv.2304.07193](https://doi.org/10.48550/arXiv.2304.07193).
