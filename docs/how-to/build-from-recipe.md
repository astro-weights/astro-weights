# Build an adapter from a recipe file

A recipe file is a small JSON file plus the `.npy` arrays it names. `astro-weights build` turns a recipe and a base model into a PEFT adapter, and `astro-weights export` writes a GGUF LoRA adapter and a model card from that adapter. Anyone with the recipe and the base model can rebuild a published adapter and compare. The core install is enough; GGUF output needs the `gguf` extra.

## Write a recipe

A tiny stand-in base model (one safetensors file) and a two-step recipe:

```python
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from astro_weights.edits import save_recipe

rng = np.random.default_rng(0)
module = "model.layers.1.mlp.down_proj"

# tiny stand-in for a base model directory
Path("base").mkdir(exist_ok=True)
W0 = rng.standard_normal((16, 48)).astype(np.float32)
save_file({module + ".weight": W0}, "base/model.safetensors")

# recipe plus the arrays it names, in one directory
Path("recipe").mkdir(exist_ok=True)
np.save("recipe/v.npy", rng.standard_normal(16).astype(np.float32))
np.save("recipe/b.npy", rng.standard_normal(16).astype(np.float32))
np.save("recipe/a.npy", rng.standard_normal(48).astype(np.float32))
save_recipe(
    "recipe/recipe.json",
    {
        "format": 1,
        "base_model": "org/tiny",
        "steps": [
            {
                "recipe": "project_out",
                "module": module,
                "params": {"strength": 0.7},
                "arrays": {"v": "v.npy"},
            },
            {
                "recipe": "rank1",
                "module": "model.layers.2.mlp.down_proj",
                "arrays": {"b": "b.npy", "a": "a.npy"},
            },
        ],
    },
)
```

`save_recipe` writes the JSON with sorted keys and a trailing newline.

## Build, inspect, export

```bash
astro-weights build recipe/recipe.json --base base --out my-adapter --card apache-2.0
astro-weights inspect my-adapter
astro-weights export my-adapter --gguf my-adapter.gguf --arch qwen35
```

Output:

```text
model.layers.1.mlp.down_proj  16x48  rank 1
model.layers.2.mlp.down_proj  16x48  rank 1
wrote my-adapter
base model: org/tiny
rank: 1
modules: 2
module                        out x in        |B|_F     |A|_F    |BA|_F
model.layers.1.mlp.down_proj  16x48             0.7       6.2      4.34
model.layers.2.mlp.down_proj  16x48            2.99      4.52      13.5
manifest: ok
wrote my-adapter.gguf
```

`my-adapter/` holds `adapter_config.json`, `adapter_model.safetensors`, `astro_manifest.json` and `README.md` (from `--card`). The base model has no weight for `layers.2`, but `rank1` does not read the base weight, so the build still works. Flags and exit codes are in the [CLI reference](../reference/cli.md).

## Recipe format

| Key | Value |
|---|---|
| `format` | `1` |
| `base_model` | non-empty string; written into the adapter |
| `steps` | non-empty list, one step per module |
| `steps[].recipe` | recipe name, from the table below |
| `steps[].module` | module name, for example `model.layers.1.mlp.down_proj` |
| `steps[].params` | scalars with the exact names below; floats must be finite |
| `steps[].arrays` | array name to `.npy` file name; a plain file name in the recipe directory, no subdirectory |

Only these recipes are allowed in a step. Their parameter and array names are the keyword arguments of the functions of the same name in `astro_weights.edits`.

| `recipe` | `params` | `arrays` | reads base weight |
|---|---|---|---|
| `rank1` | none | `b`, `a` | no |
| `masked_rank1` | `alpha` | `u`, `mask` | yes |
| `column_shift` | `n_in` (int) | `shift`, `idx`, `coef` | no |
| `project_out` | `strength` | `v` | yes |
| `scale_column` | `j` (int), `s` | none | yes |
| `scale_head` | `head` (int), `n_heads` (int), `s` | none | yes |
| `zero_head` | `head` (int), `n_heads` (int) | none | yes |

- An unknown or missing key in `params` or `arrays` raises `ValueError`, and so does a second step on the same module.
- `.npy` files load with `allow_pickle=False`; a path that resolves outside the recipe directory raises `ValueError`.
- A recipe from someone else is untrusted input. Loading applies size caps, never unpickles and never runs code; the full list is in [SECURITY.md](https://github.com/astro-weights/astro-weights/blob/main/SECURITY.md#untrusted-input).
- The built edit keeps the recipe plus the sha256 of every array (`meta["recipe"]["arrays_sha256"]`) in `astro_manifest.json`.

## Base weights

`build` reads `<module>.weight` from the `--base` directory. It follows `model.safetensors.index.json` when that file exists and reads `model.safetensors` otherwise. `read_base_weight(model_dir, key)` does the same in Python, `read_tensor(file, key)` reads one tensor from one file, and `tensor_sha256(file, key)` hashes the raw stored bytes. Only F32, F16 and BF16 are supported, and they are returned as float32. These functions need numpy only, no torch. Any problem (a missing key, an unsupported dtype, a truncated file, an unsafe shard name in the index) raises `ValueError`.

## The same in Python

`build_edit` plus `save_peft` do what `build` does. This continues the example above:

```python
from astro_weights.edits import build_edit, load_recipe
from astro_weights.export import read_base_weight, read_peft, save_peft

recipe = load_recipe("recipe/recipe.json")  # validates; arrays not loaded yet
edit = build_edit(
    recipe,
    lambda m: read_base_weight("base", m + ".weight"),
    "recipe",  # directory the .npy names resolve against
)
print(sorted(edit.meta["recipe"]["arrays_sha256"]))

save_peft(edit, "rebuilt")
rebuilt, problems = read_peft("rebuilt")
print(
    problems,
    rebuilt.meta["recipe"]["arrays_sha256"] == edit.meta["recipe"]["arrays_sha256"],
)
```

Output:

```text
['a.npy', 'b.npy', 'v.npy']
[] True
```

To check a shipped adapter against its recipe, compare `edit.meta["recipe"]["arrays_sha256"]` with the same field from `read_peft("my-adapter")`.

## Random controls

To show a direction matters and not just the size of the change, compare the edit with random edits of the same size. `random_controls` returns seeded edits with the same modules, shapes, rank and per-module `|B @ A|_F`. Pass `dtype="bfloat16"` (or `"float16"`) and `base=` (module name to `W0`) to match the norm after rounding the merged weight instead. This continues the example above:

```python
import numpy as np

from astro_weights.edits import random_controls

controls = random_controls(edit, n=3, seed=0)
for c in controls:
    print(
        c.meta["control"],
        all(
            np.isclose(np.linalg.norm(x.dense()), np.linalg.norm(y.dense()), rtol=1e-5)
            for x, y in zip(c.deltas, edit.deltas)
        ),
    )
```

Output:

```text
0 True
1 True
2 True
```

## Strength relative to the model

A hand-set `shift` is in raw units, and the same number is a different dose on another model: `|v|` was 1.43 (layer 20) and 1.93 (layer 30) on Granite Vision, 20.01 on Granite 4.2. A `column_shift` step can instead state its strength as a fraction of the layer's residual norm. Both measuring functions need the `hf` extra; `build` does not. Give all three keys at the step level, next to `recipe` and `module`:

```json
{
  "recipe": "column_shift",
  "module": "model.language_model.layers.20.mlp.down_proj",
  "params": {"n_in": 8192},
  "arrays": {"shift": "shift.npy", "idx": "idx.npy", "coef": "coef.npy"},
  "strength_rel": 0.16,
  "residual_norm": 16.08,
  "residual_gain": 0.22,
  "residual_multiplier": 0.22,
  "n_tokens": 4096,
  "dev_prompts_sha256": "..."
}
```

- `residual_norm`: `astro_weights.runners.residual.residual_norms(model, input_ids, [layer])`, the median token L2 norm of the layer's output residual over dev tokens at position 1 and later (position 0, the attention sink, is 10 to 100 times larger and is skipped).
- `residual_gain`: `residual_gain(model, input_ids, delta, layer).gain`, measured with a unit-norm shift. It is the median `||h_edit - h_base||` at that layer for one unit of shift, so it already holds `residual_multiplier`, any branch scaling, post-FFN norms and the carrier factor `c.x`. On models with a norm after the FFN it is the local slope; a large strength is not linear there.
- `build` sets `||shift|| = strength_rel * residual_norm / residual_gain` and keeps the direction of the `shift` array. The numbers are stored in the recipe, so `build` stays offline and reproducible. Giving only some of the three keys raises `ValueError`; none keeps the old behaviour byte for byte.
- `residual_multiplier`, `n_tokens` and `dev_prompts_sha256` are optional provenance. The built edit records all of it, plus `norm_stat` (`median token L2, pos>=1`), the resulting `shift_norm` and `warn`, under `meta["rel_strength"][module]`.
- `strength_rel` above 0.5 prints a warning on stderr and sets `warn` to true. It does not refuse: a sweep may go there on purpose.

Worked example, G2b (Granite Vision layer 20, median residual norm 16.08; `residual_multiplier` 0.22 scales the `down_proj` output before it enters the residual):

| landed shift / residual norm | effect |
|---|---|
| 0.02 | nothing |
| 0.08 | tokens -3.8% |
| 0.16 | tokens -6.4% |
| 0.31 | tokens -10.7% (recall flat; a random edit of the same norm: +4.4%) |
| 0.82 to 0.89 | broken text, edit and random alike (25 to 98% of generations hit the cap) |

Hand-set "scale 1" on that model landed only `0.22 * |v|`, five times less than planned. `strength_rel` removes that mistake because the gain is measured, not assumed.
