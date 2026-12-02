# Reproduce the BFCL multi-turn result from the model card

Model card of [glitch401/gemma-4-E4B-terse](https://huggingface.co/glitch401/gemma-4-E4B-terse), section "Function calling: BFCL multi-turn (report only)", compares base Gemma 4 E4B with base + adapter on four BFCL multi-turn categories. This page runs same two arms with astro-weights 0.4.0 and compares them.

Card settings:

- BFCL v4 at gorilla commit `6ea57973`. Categories `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`, 200 tasks each, all scored. 4 samples per task.
- vLLM 0.33.0, bf16, `--enable-auto-tool-choice --tool-call-parser gemma4`, native tool calls, thinking off.
- Temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5, 8,192-token cap per turn.

Needs GPU that serves Gemma 4 E4B in bf16 with vLLM, and `pip install "astro-weights[eval]"`. `MathAPI` tasks import `mpmath`, which `eval` extra installs; without it `gen` exits 2 and says so.

## 1. Check out BFCL at pinned commit

```bash
git clone https://github.com/ShishirPatil/gorilla.git
git -C gorilla checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
```

No `bfcl-eval` package needed. `gen` reads data files and environment classes from checkout and checks each against its sha256 pin (`PINS` in `astro_weights.runners.bfcl`). File that differs from its pin exits 2.

## 2. Serve base and edit

One vLLM server, two model names: `base` (no adapter) and `edit` (base + adapter as LoRA).

```bash
hf download glitch401/gemma-4-E4B-terse --local-dir gemma-4-E4B-terse
vllm serve google/gemma-4-E4B-it --served-model-name base --dtype bfloat16 \
  --max-model-len 40960 --enable-lora --lora-modules edit=gemma-4-E4B-terse \
  --enable-auto-tool-choice --tool-call-parser gemma4 --port 8000
```

`--enable-auto-tool-choice --tool-call-parser gemma4` make vLLM return Gemma's tool calls as parsed `tool_calls`, as on card. Parse loss in step 5 shows server whose parser missed calls.

## 3. Write arm configs

`base.toml`, beside `gorilla/`:

```toml
kind = "bfcl"
arm = "base"
base_url = "http://127.0.0.1:8000"
model = "base"
model_id = "google/gemma-4-E4B-it"
bfcl_root = "gorilla/berkeley-function-call-leaderboard"
categories = ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"]
trials = 4
max_new_tokens = 8192
timeout = 1800
extra_body = { temperature = 1.0, top_p = 0.95, top_k = 20, presence_penalty = 1.5, chat_template_kwargs = { enable_thinking = false } }
out = "out/base.jsonl"
```

`edit.toml`: same file with `arm = "edit"`, `model = "edit"`, `out = "out/edit.jsonl"`.

- `categories`: all four. Default is `multi_turn_base` only.
- `trials = 4`: 4 samples per task; trial `t` sends request seed `seed + t`.
- `max_new_tokens = 8192`: cap on each reply.
- `extra_body`: card sampling, plus `chat_template_kwargs` to turn thinking off. Merged last into every request and recorded in run header.
- `timeout = 1800`: seconds per request.
- `model_id`: one fixed id for base weights, same in both arms.

Unknown, missing or mistyped key exits 2 and names key. All `bfcl` keys: [CLI reference, `gen`](../reference/cli.md#gen).

## 4. Run each arm

```bash
astro-weights gen base.toml
astro-weights gen edit.toml
```

Each prints `ARM: done/total items, OUT`; total is 800 tasks x 4 trials = 3200. Server unreachable exits 1 with `cannot reach .../v1/chat/completions`. After kill or server error, run same command with `--resume`; finished (task, trial) pairs stay, rest are asked.

To split arm across jobs, give each job one shard, then join shard files:

```bash
astro-weights gen base.toml --shard 0/4    # other jobs: 1/4, 2/4, 3/4
astro-weights join out/base.jsonl out/base.shard0of4.jsonl out/base.shard1of4.jsonl out/base.shard2of4.jsonl out/base.shard3of4.jsonl
```

`join` refuses unfinished shard (exit 2); `--resume` it first. Same for `edit.toml`.

## 5. Compare

```bash
astro-weights eval out/base.jsonl out/edit.jsonl --strata prefix
```

`eval` checks both run headers first: arms whose settings differ exit 1. Report rows, base and edit each, trials averaged per task before pairing:

- `pass rate`: share of runs that passed, difference with 95% CI and sign test p. Card's `all four (800 tasks)` row.
- `tokens/task`, `tool calls/task`, `turns/task`: means per task, difference with bootstrap 95% CI over tasks. Card gives token difference in percent.
- `cap-hit share`: tasks where some assistant turn ended with `finish_reason` `length`, with McNemar p. Card: one base turn and no edit turn hit cap.
- `stratum multi_turn_base: ...`, one row per category (`--strata prefix`): card's category rows.
- `parse loss: base L/N (x.xx%)  edit L/N (x.xx%)`: assistant turns with no parsed tool call whose text looks like one, out of all assistant turns. Card: 80 of 25,068 base, 48 of 25,514 edit.

Card's pass-rate intervals are bootstrap over tasks; `eval` prints normal interval for pass rate, so those bounds can differ slightly. Card also reads base against itself (samples 1 and 2 against 3 and 4) as noise floor, and calls pass-rate change within that noise. Read [How-to: compare two eval arms](compare-arms.md) for what each row means.
