# Reference

This page is built from the docstrings on every docs build.

::: astro_weights.edits

::: astro_weights.export

::: astro_weights.export.gguf

::: astro_weights.runners.hf

::: astro_weights.runners.generate

::: astro_weights.runners.endpoint

::: astro_weights.runners.suites_run

::: astro_weights.runners.bfcl

::: astro_weights.runners.guards

::: astro_weights.runners.scripted_arm

::: astro_weights.runners.residual

::: astro_weights.directions

::: astro_weights.eval

::: astro_weights.eval.splits

::: astro_weights.eval.seal

## Suites

`eval.load_suite` reads regression suites at a pinned revision and sha256 (`eval.PINS`, `eval.suites.MORE_PINS`). No dataset bytes ship with the package or sit in the repository: files are fetched on first use into the cache (`$XDG_CACHE_HOME/astro-weights/suites`) and hash-checked. Parquet suites need the `eval` extra.

| Suite | Source (licence) | Items | Grader |
|---|---|---|---|
| `gsm8k`, `ifeval`, `mmlu_pro` | as before | all rows | `math_verify`, IFEval strict, choice letter |
| `chartnet_csv` | [ChartNet](https://huggingface.co/datasets/ibm-granite/ChartNet) @ `ee4f3ce8`, shard `core_permissive/core_permissive_000.parquet` (cdla-permissive-2.0) | seeded sample of `n` charts; prompt `<chart2csv>`; gold is the reference CSV | `teds_csv` |
| `chartnet_summary` | same shard | same sample; prompt `<chart2summary>`; items also carry the reference `summary`; charts whose gold CSV has no cell are left out, so the sample can hold fewer than `n` | `csv_recall` |
| `varex` | [VAREX](https://huggingface.co/datasets/ibm-research/VAREX) @ `2dfc3386`, four `data/benchmark-*.parquet` parts and `field_exclusions.json` (cdla-permissive-2.0) | the 200 DPI page image and the card's key-value prompt with the document's JSON schema; documents with no scored field are left out | normalized exact match per field |

The ChartNet pin is one shard of the `core_permissive` config and nothing else; no other config or file of the dataset can be loaded. The sample of `n` items is ordered by `sha256("<seed>:<id>")`, so it does not depend on row order and a smaller `n` is a prefix of a larger one. `run_suites` passes its `limit` as `n` (the seed stays 0): both arms of a comparison must use the same `limit` (the header records it; `suite_source` ends in `#n=<n>,seed=<seed>`). Images are written once into `<cache>/images/<sha256>.<ext>` and each item's `image` is `{"path", "sha256"}`, so the endpoint and HF runners send them as for any image item; an `HFBackend` needs `processor`.

**Metrics.**

- `teds_csv` is TEDS with our own CSV to table rule, so it is **not comparable with the TEDS numbers on the Granite Vision 5.0 card**. TEDS follows Zhong et al. 2020 ([arXiv:1911.10683](https://arxiv.org/abs/1911.10683)): `1 - tree edit distance / max(node counts)`, costs and normalisation as in `src/metric.py` of [ibm-aur-nlp/PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) at `8ffde90` (insert and delete 1; a `td` rename is the normalized Levenshtein of the cell text; a different tag costs 1). The Granite Vision 5.0 card names TEDS for Chart2CSV but gives no CSV to table rule, so a CSV row is one `tr`, a cell one `td` (stripped, blank lines skipped, no header row). A CSV with no cell scores 0. The card's numbers also use ChartNet's human-verified test set and an unpublished conversion.
- `csv_recall` (chartnet_summary) is a proxy, not a summary-quality score: the share of the gold CSV's cells the summary mentions. Every cell (header and body) is a number when, after NFKC and removing spaces, `$ € £ %` and `,`, `float()` reads it; else a label. A label counts when its words appear as a run of whole words in the summary, case and punctuation ignored ("New Jersey" matches "new-jersey", not "newjersey"). A number counts when the summary writes it to within half a unit of the last digit written (`4.6` for 4.63, `1.2k` or `1,200` for 1234, not `1200`); `k`, `m`, `b` and their words scale, `%` and signs are ignored. The score is the mean of label recall and number recall (one alone when the CSV has only one kind). Rule by Research, see `eval.csv_recall`.
- VAREX is the field-level normalized exact match of [udibarzi/varex-bench](https://github.com/udibarzi/varex-bench) `evaluation/score.py` at `3cce9c1` (`norm_full`, `flatten`, `align_arrays`, the exclusions, the per-document loop of `score_model_mode`). A document's score is the share of its scored fields answered right; pool documents as `sum(score * n_fields) / sum(n_fields)` for the reference's overall number. An answer that is not a JSON object scores 0 (a Markdown code fence around it is removed). Array alignment uses a stdlib Hungarian algorithm instead of scipy and can pick another optimal assignment on exact ties. The ANLS columns are not computed.

::: astro_weights.eval.suites

::: astro_weights.eval.teds

::: astro_weights.eval.csv_recall

::: astro_weights.eval.varex

## Agent over MCP

New in 0.2. Server modules need the `mcp` extra. Tools, `run.json` and result keys: [MCP server](mcp-server.md).

::: astro_weights.mcp.server

::: astro_weights.mcp.jobs

::: astro_weights.mcp.budget

::: astro_weights.mcp.record

::: astro_weights.mcp.handles

::: astro_weights.mcp.sandbox

::: astro_weights.mcp.kernel

::: astro_weights.mcp.edit_store

::: astro_weights.mcp.forward

::: astro_weights.mcp.confirm

::: astro_weights.mcp.run

::: astro_weights.mcp.editors.scripted

::: astro_weights.mcp.editors.loop

::: astro_weights.mcp.editors.local

::: astro_weights.mcp.editors.hosted

::: astro_weights.mcp.editors.prices
