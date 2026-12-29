# Compare two eval arms

`astro_weights.eval` compares a base arm and an edit arm on the same items, using per-item records. It never runs a model: you generate the outputs, grade them and write one `Record` per item, seed and arm. It needs numpy only. To generate records from a model, see [Run an eval end to end](run-eval.md).

## Compare

```python
from astro_weights.eval import Record, compare, format_report, prompt_hash

prompts = {f"q{i}": f"question {i}" for i in range(8)}


def record(item_id: str, arm: str, score: float, tokens: int) -> Record:
    return Record(
        item_id=item_id,
        seed=0,
        arm=arm,
        prompt_hash=prompt_hash(prompts[item_id]),
        output="...",
        score=score,
        n_output_tokens=tokens,
        hit_cap=False,
    )


base = [record(k, "base", 1.0 if i < 5 else 0.0, 300) for i, k in enumerate(prompts)]
edit = [record(k, "edit", 1.0 if i < 6 else 0.0, 250) for i, k in enumerate(prompts)]

result = compare(base, edit)
print(format_report(result))
```

Output:

```text
n=8 items  K=1  base=0.6250  edit=0.7500
score diff=+0.1250  SE=0.1250  95% CI [-0.1027, +0.3460] (newcombe)  corr=0.745  MDE=0.3500; not significant; smallest detectable difference at this n is 0.3500
score diff bootstrap 95% CI [+0.0000, +0.3750]  MDE=0.3500
Wilson 95% CI: base [0.3057, 0.8632]  edit [0.4093, 0.9285]; Newcombe 95% CI of diff [-0.1027, +0.3460]  MDE=0.3500
McNemar exact p=1  (base-only right=0, edit-only right=1)  MDE=0.3500
tokens: base=300.0  edit=250.0  diff=-50.0 (-16.7%)  bootstrap 95% CI [-50.0, -50.0]  MDE=0.0
cap-hit rate: base=0.000  edit=0.000
tokens % diff bootstrap 95% CI (joint ratio) [-16.7, -16.7]%
one-sided bootstrap p: tokens (H0 edit not shorter)=9.999e-05  (unadjusted; holm() for a family)
WARNING: only 8 items (<100); intervals are unreliable
```

## What `compare` does

- `pair` joins the arms on `(item_id, seed)`. It raises `ValueError` when the keys differ, a key repeats within an arm, or `prompt_hash` differs between the arms.
- Scores and token counts are first averaged over seeds for each item; every statistic then runs over items.
- The score difference gets a paired SE and a 95% CI of `diff ± 1.96 * SE` (`ci95_method` `normal`). Exception: binary scores on fewer than 100 independent items with one seed per item (`K=1`) get Newcombe's interval (`newcombe`). `ci95_normal` always holds the `diff ± 1.96 * SE` value. The report names the method after the CI.
- `score_ci95_boot` is a percentile bootstrap CI of the score difference. It resamples items, or whole clusters when `cluster_id` is set.
- Binary scores on independent items also get a Wilson CI per arm and Newcombe's CI of the difference (the `Wilson 95% CI` line). Use them rather than `ci95` when `small_n`.
- `corr` is the correlation of the two arms' per-item scores. It is NaN when an arm's scores are all equal.
- The exact McNemar p-value is computed only when every per-item score is 0 or 1; otherwise `mcnemar_p` is `None`. McNemar is for `K=1` only: with more seeds per item, binary scores get `sign_test_p`, the exact binomial test on the items whose mean score differs.
- The token difference gets a bootstrap 95% CI, with `n_boot=10000` resamples and `seed=0` by default.
- `tokens_pct_ci95` is bootstrap 95% CI of token change in percent (`tokens_diff_pct`). Each resample recomputes whole ratio, `100 * mean(edit - base) / mean(base)`, on same resampled items (whole clusters when `cluster_id` is set), so it covers noise in base mean too. NaN with fewer than 2 clusters. Unreleased.
- `tokens_p` and `score_ni_p` are one-sided bootstrap p-values, not adjusted for number of comparisons; see [Test several arms](#test-several-arms-holm-adjustment). Unreleased.
- `small_n` is `True` under 100 items, and `format_report` then adds a warning line.
- Minimum detectable effect: `score_mde = (1.96 + 0.84) * se` and `tokens_mde = (1.96 + 0.84) * tokens_se` (a 5% two-sided test at 80% power). When the 95% CI contains 0, the report line ends with `not significant; smallest detectable difference at this n is ...`.

## Noise floor

Run the base arm twice under the same settings; `compare` of those two runs is the noise floor. `exceeds_floor(result, floor)` is `True` for a metric when its CI excludes 0 and `|diff| > |floor diff| + 1.96 * floor SE`. A NaN anywhere gives `False`. `format_report(result, floor)` adds one line per metric. This continues the example above:

```python
from astro_weights.eval import exceeds_floor

# base arm run again; token counts differ by 1 on half the items
rerun = [
    record(k, "base", 1.0 if i < 5 else 0.0, 300 + i % 2) for i, k in enumerate(prompts)
]
floor = compare(base, rerun)
print(exceeds_floor(result, floor))
print(format_report(result, floor).splitlines()[-3:-1])
```

Output:

```text
{'score': False, 'tokens': True}
['noise floor (score): |diff|=0.1250 does not exceed |floor diff| + 1.96 SE = 0.0000', 'noise floor (tokens): |diff|=50.0 exceeds |floor diff| + 1.96 SE = 0.9']
```

On the command line: `astro-weights eval BASE.jsonl EDIT.jsonl --floor A.jsonl B.jsonl`; see [Run an eval end to end](run-eval.md#compare-arms).

## Clustered items

Items that share a source (the same passage, the same task family) are not independent. Set `cluster_id` on every record of both arms, with the same id for an item across arms and seeds. `compare` then uses a cluster-robust SE for the score SE, CI and MDE and for the token SE and MDE, and the token bootstrap resamples whole clusters. The clustered SE follows section 2.2 of Evan Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (2024), with the usual `G / (G - 1)` small-sample factor added; that factor is not in the paper. This continues the example above:

```python
from dataclasses import replace


def clustered(records: list[Record]) -> list[Record]:
    # two items per cluster: q0 and q1 share c0, q2 and q3 share c1, ...
    return [replace(r, cluster_id=f"c{int(r.item_id[1:]) // 2}") for r in records]


cres = compare(clustered(base), clustered(edit))
print(cres.n_clusters)
print(format_report(cres))
```

Output:

```text
4
n=8 items in 4 clusters  K=1  base=0.6250  edit=0.7500
score diff=+0.1250  SE=0.1250  95% CI [-0.1200, +0.3700] (normal)  corr=0.745  MDE=0.3500; not significant; smallest detectable difference at this n is 0.3500
score diff bootstrap 95% CI [+0.0000, +0.3750]  MDE=0.3500
McNemar exact p=1  (base-only right=0, edit-only right=1); ignores clustering  MDE=0.3500
tokens: base=300.0  edit=250.0  diff=-50.0 (-16.7%)  bootstrap 95% CI [-50.0, -50.0]  MDE=0.0
cap-hit rate: base=0.000  edit=0.000
tokens % diff bootstrap 95% CI (joint ratio) [-16.7, -16.7]%
one-sided bootstrap p: tokens (H0 edit not shorter)=9.999e-05  (unadjusted; holm() for a family)
WARNING: only 4 clusters (<100); intervals are unreliable
```

- `cluster_id` on some records but not all, or one item with two ids, raises `ValueError`.
- With fewer than 2 clusters, the SE, CI and MDE are NaN.
- `small_n` is also `True` under 100 clusters. The McNemar line ends with `; ignores clustering`, because McNemar always treats items as independent.
- Without `cluster_id`, items are treated as independent.

## Cap-hit censoring

A record with `hit_cap=True` stopped at `max_new_tokens`. A capped answer usually has no final answer, so it is graded wrong and its token count is cut short; the score and token diffs over all items are then censored by the cap. `format_report` adds a `WARNING: cap-hit censoring` block when either arm's cap-hit rate is above 5%, or when the exact McNemar p-value on `hit_cap` between the arms is below 0.05. The block shows the comparison over the items where neither arm hit the cap, and counts loops: capped outputs whose last 400 characters are one chunk of at most 100 characters repeated 3 or more times (`is_loop`). The same numbers are in `PairedResult` (`cap_hit_p`, `n_uncapped`, `uncapped_diff`, `uncapped_tokens_diff`, `loops_base`, `loops_edit`) and in `astro-weights eval --json`. This continues the example above:

```python
# the edit arm loops on two items and hits the cap there
looped = [
    replace(r, output="and so on. " * 40, score=0.0, n_output_tokens=512, hit_cap=True)
    if r.item_id in ("q0", "q1")
    else r
    for r in edit
]
capped = compare(base, looped)
print(capped.cap_hit_edit, capped.n_uncapped, capped.loops_edit)
print("\n".join(format_report(capped).splitlines()[-7:]))
```

Output:

```text
0.25 6 2
WARNING: cap-hit censoring
  cap-hit rate: base=0.0%  edit=25.0%  (McNemar exact p=0.5)
  A capped answer usually has no final answer, so it is graded wrong and its token count is cut short.
  The score and token diffs over all items above are censored by the cap.
  items where neither arm hit the cap: n=6 items  score diff=+0.1667  tokens diff=-50.0
  loops (capped, tail repeats one chunk): base=0  edit=2
  Raise max_new_tokens and rerun; pick it from a short base-arm pilot so that cap-hit is near 0.
```

To avoid the warning, pick `max_new_tokens` from a short pilot of the base arm: raise it until almost no output hits the cap, then run both arms with that value. Arms should also use the same decoding; see [Run an eval end to end](run-eval.md#greedy-or-sampled).

## More than two arms

`compare_arms(base, arms)` runs `compare(base, arm)` for each named arm: an edit, random controls, a prompt arm, a scripted arm. Every arm must hold the same items and seeds as base, else `ValueError`. `kinds` maps arm name to `edit`, `control`, `prompt` or `scripted`; arms it omits are `edit`. `n_boot`, `seed`, `strata` and `ni_margin` (unreleased) go to `compare` unchanged. This continues the example above:

```python
from astro_weights.eval import compare_arms, format_arms

# one random control arm: same score as base, 2 tokens shorter per item
control = [
    record(k, "ctrl-0", 1.0 if i < 5 else 0.0, 298) for i, k in enumerate(prompts)
]
arms = compare_arms(
    base, {"edit": edit, "ctrl-0": control}, kinds={"ctrl-0": "control"}
)
print(arms.n_arms, list(arms.controls()))
print(format_arms(arms, full_controls=True))
```

Output:

```text
2 ['ctrl-0']
arm     kind     n  diff     95% CI              method    MDE     tokens diff
edit    edit     8  +0.1250  [-0.1027, +0.3460]  newcombe  0.3500  -50.0
ctrl-0  control  8  +0.0000  [-0.0811, +0.0811]  newcombe  0.0000  -2.0
controls: n=1  diff min=+0.0000  median=+0.0000  max=+0.0000  MDE min=0.0000  median=0.0000  max=0.0000
```

- `format_arms` prints one row per arm, with the MDE on every row. Controls are summarised below the table (count, then min, median and max of their diffs and MDEs). Without `full_controls=True` controls get no row of their own.
- `arms.results[name]` is the `PairedResult` of that arm. `arms_dict(arms)` is the JSON-ready form of the same rows.
- `astro-weights gate` prints this table for the confirm and test splits; see [Run the 0.3 gate end to end](run-gate.md).

## Test several arms: Holm adjustment

New after 0.4.0 (unreleased): this section, `ni_margin`, `tokens_pct_ci95`, p-values and between-seed SD.

`compare` gives one-sided bootstrap p-values, from same resamples as CIs:

| Field | Null hypothesis (H0) | When set |
|---|---|---|
| `tokens_p` | edit is not shorter: token diff >= 0 | always |
| `score_ni_p` | edit is worse by margin or more: score diff <= `-ni_margin` | only with `ni_margin` (> 0, score units); else `None` |

Each p is `(1 + resamples where H0 holds) / (n_boot + 1)`, so it is never below `1 / (n_boot + 1)`. Both are unadjusted: each covers one comparison only. When several arms are tested against one base, pass their p-values to `holm` together. It returns Holm step-down adjusted p-values under same keys. Arm is a claim at level alpha when its adjusted p < alpha; chance of any false claim in family is then at most alpha. This continues the example above:

```python
from astro_weights.eval import holm

# second edit: one item lost, token savings uneven
saved = [60, 40, 20, 0, -10, -20, 30, 10]
edit_b = [
    record(k, "edit-b", 1.0 if i < 4 else 0.0, 300 - saved[i])
    for i, k in enumerate(prompts)
]
family = compare_arms(base, {"edit": edit, "edit-b": edit_b}, ni_margin=0.05)

raw = {name: r.tokens_p for name, r in family.results.items()}
adjusted = holm(raw)
for name, r in family.results.items():
    print(name, f"p={raw[name]:.4f} holm={adjusted[name]:.4f} ni_p={r.score_ni_p:.4f}")
print(format_report(family.results["edit-b"]).splitlines()[-2])
```

Output:

```text
edit p=0.0001 holm=0.0002 ni_p=0.0001
edit-b p=0.0389 holm=0.0389 ni_p=0.6558
one-sided bootstrap p: tokens (H0 edit not shorter)=0.0389  score non-inferiority (H0 diff <= -0.05)=0.6558  (unadjusted; holm() for a family)
```

- Choose family and `ni_margin` before looking at results. Family is every comparison you could claim from, not only those that look good.
- `holm` takes any mapping of name to p-value. NaN raises `ValueError`; `tokens_p` and `score_ni_p` are NaN with fewer than 2 clusters.
- `ni_margin` is Python only (`compare`, `compare_arms`); `astro-weights eval` has no flag for it. `eval --json` has all new fields.

## Between-seed SD

With 2 or more seeds per item, `compare` also takes mean diff of each seed and gives SD of those means (`ddof=1`): `score_seed_sd` and `tokens_seed_sd`, over `n_seeds` seeds. It shows how far result moves when only seed changes; CIs above average seeds per item first. With one seed both are `None` and report has no such line. This continues the example above:

```python
base_2 = base + [replace(r, seed=1) for r in base]
edit_2 = edit + [replace(r, seed=1, n_output_tokens=260) for r in edit]
seeds = compare(base_2, edit_2)
print(seeds.n_seeds, seeds.score_seed_sd)
print(format_report(seeds).splitlines()[-2])
```

Output:

```text
2 0.0
between-seed SD of diff (2 seeds): score=0.0000  tokens=7.1
```

## Store records

`write_jsonl(path, records)` writes one JSON object per line. `read_jsonl(path)` reads them back and skips blank lines. It raises `ValueError` with the line number on invalid JSON, missing or unknown keys, a wrong value type or a non-finite score. `prompt_hash(text)` is the SHA-256 hex digest of the UTF-8 prompt.
