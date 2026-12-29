# Run one eval arm from a TOML file

`astro-weights gen ARM.toml` runs one eval arm against OpenAI-compatible server (vLLM, llama.cpp). One file, one arm, one runner call. Long run can be killed and continued with `--resume`. All keys, kinds and outputs: [CLI reference, `gen`](../reference/cli.md#gen).

## Write ARM.toml

`kind = "http"` asks server once per item and grades each answer. Relative paths are read from ARM.toml's directory.

```toml
kind = "http"
arm = "base"
base_url = "http://127.0.0.1:8000"
model = "base"
max_new_tokens = 512
items = "items.jsonl"
grader = "exact"
out = "out/base.jsonl"
```

`items.jsonl` holds one JSON object per line with `item_id`, `prompt` and `gold`:

```json
{"item_id": "i0", "prompt": "What is 2 + 2?", "gold": "4"}
```

`grader` is `exact`, `choice` or `math` (`math` needs `pip install "astro-weights[eval]"`). Other kinds: `suites` (regression suites) and `bfcl` (BFCL multi-turn tasks, see [Reproduce the BFCL multi-turn result](reproduce-bfcl.md)). Unknown, missing or mistyped key exits 2 and names key, so misspelt setting never falls back to default.

## Run

```bash
astro-weights gen ARM.toml
```

Prints `ARM: done/total items, OUT`:

```text
base: 8/8 items, out/base.jsonl
```

`--json` prints `{"arm", "out", "done", "total"}` instead. Records go to `out`; header (settings of run) goes beside it as `out/base.header.json`. Records file that is not empty is refused (exit 2) before any request; pass `--resume` or choose another `out`.

## Same items in both arms

New after 0.4.0 (unreleased). Header of `http` arm records `dataset_sha256` (SHA-256 of `items` file) and, when set, `split`. `astro-weights eval` and `gate` refuse two arms whose values differ. Each key is compared only when both headers have it, so arms made with 0.4.0 or older still pair. Neither key is in `config_hash`. `suites` and `bfcl` arms do not record them.

Hash covers file bytes: use one `items` file for both arms, not two exports of same data.

## Two served names, one model

Header check compares `model_id`. When ARM.toml has none, `gen` uses basename of model file that llama.cpp reports, else served name (`model`). vLLM reports no model file, so base and edit served as `base` and `edit` get two `model_id` values and `eval` refuses pair. Set same `model_id`, naming base weights, in both files:

```toml
model = "edit"                       # served name, differs per arm
model_id = "google/gemma-4-E4B-it"   # base weights, same in both arms
```

Do not use `eval --ignore-header` for this: it skips whole check, so different `max_new_tokens`, sampling or items file would pass unseen. `model_id` is recorded as you write it, not checked against server.

## Resume after kill

Each record is written and fsynced as soon as it is made, so kill loses only requests in flight. Run same file again with `--resume`:

```bash
astro-weights gen ARM.toml --resume
```

- Records already written stay byte for byte. Last line cut short by kill is dropped and asked again. Only items without record are asked.
- Header of existing file must match ARM.toml. Changed setting (`max_new_tokens`, `seed`, `extra_body`, `serving_flags`, `system`, `model_id`, `concurrency`, `k`, suite `limit`...) is refused with differences, exit 2, and nothing is written. Change config → new `out`.
- Other `items` file or `split` is refused same way (unreleased; `dataset or split differs`). This includes `items` file edited or extended since first run. Header written by 0.4.0 or older has no such keys, so data is not checked there.
- `--resume` with no records yet starts fresh. `--resume` on finished arm asks nothing.

`gen` keeps no state beyond records and header files, so batch job can run same command with `--resume` every time.

## Exit codes

| Code | Meaning | Next step |
|---|---|---|
| 0 | Arm done. | — |
| 2 | Found before first request: bad config, missing extra or key variable (`api_key_env`), records file not empty without `--resume`, or resume refused. | Fix config or `out`. |
| 1 | After first request: server error that outlasted runner's retries, or reply runner cannot read (no message, no `usage`). Records so far stay; `done` counts them; error on stderr. | Run again with `--resume`. |
