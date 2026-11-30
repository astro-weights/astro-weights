"""Run regression suites for one arm: load, generate, grade, write records and header.

`run_suites` is the step a gate needs without a user asking for it. Call it once
for the base arm and once for the edit arm with the same settings: the records
pair item by item (same items, same prompt hashes) and the headers differ only
in what the arms differ in, so `astro_weights.eval.compare` and `check_headers`
work on the two files directly. The HF backend imports torch lazily, so the
HTTP backend needs no extra.
"""

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from astro_weights.eval import Record, write_jsonl
from astro_weights.eval.suites import IMAGE_SUITES, PINS, load_suite, suite_grader
from astro_weights.runners.endpoint import generate_records_http, run_header_http

__all__ = ["HFBackend", "HttpBackend", "run_suites"]


@dataclass(frozen=True)
class HFBackend:
    """A loaded transformers model (an applied edit included) and its tokenizer."""

    model: Any
    tokenizer: Any
    batch_size: int = 1
    chat: bool = True
    processor: Any = None  # the model's AutoProcessor; image suites need it


@dataclass(frozen=True)
class HttpBackend:
    """An OpenAI-compatible server and the model name to ask for.

    `model_id` is recorded in the header as the model's identity (as in
    `run_header_http`); without it the header falls back to the served name, so a
    base and a LoRA arm on one server would not compare.
    """

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    concurrency: int = 1
    extra_body: Mapping[str, Any] | None = None
    model_id: str | None = None


def _placeholder(gold: str, output: str) -> bool:
    """Scorer for the generate step; `run_suites` regrades with the suite grader."""
    return False


def _generate(
    backend: HFBackend | HttpBackend,
    items: Sequence[Mapping[str, Any]],
    arm: str,
    path: Path,
    header: dict[str, Any],
    max_new_tokens: int,
    seed: int,
    resume: bool,
    system: str | None,
) -> list[Record]:
    if isinstance(backend, HttpBackend):
        return generate_records_http(
            backend.base_url, backend.model, items, arm, _placeholder, max_new_tokens,
            seed=seed, api_key=backend.api_key, extra_body=backend.extra_body,
            out=path, concurrency=backend.concurrency, resume=resume, header=header,
            system=system,
        )  # fmt: skip
    from astro_weights.runners.generate import generate_records

    return generate_records(
        backend.model, backend.tokenizer, items, arm, _placeholder, max_new_tokens,
        seed, backend.chat, out=path, resume=resume, batch_size=backend.batch_size,
        system=system, header=header, processor=backend.processor,
    )  # fmt: skip


def _header(
    backend: HFBackend | HttpBackend,
    max_new_tokens: int,
    seed: int,
    system: str | None,
) -> dict[str, Any]:
    if isinstance(backend, HttpBackend):
        return run_header_http(
            backend.base_url, backend.model, max_new_tokens, seed, backend.extra_body,
            api_key=backend.api_key, concurrency=backend.concurrency,
            system=system, model_id=backend.model_id,
        )  # fmt: skip
    from astro_weights.runners.generate import run_header

    return run_header(
        backend.model, backend.tokenizer, max_new_tokens, seed, backend.chat,
        batch_size=backend.batch_size, system=system,
    )  # fmt: skip


def _score(grade: Any, name: str, item: Mapping[str, Any], output: str) -> float:
    """The grader's score; 0.0 with a warning on stderr when the grader raises.

    One model output the grader cannot handle must not lose the whole arm.
    """
    try:
        return float(grade(item, output))
    except Exception as e:  # noqa: BLE001  any grader bug: score, warn, keep the arm
        print(
            f"warning: {name} item {item.get('item_id')!r}: grader raised "
            f"{type(e).__name__}: {e}; scored 0.0",
            file=sys.stderr,
        )
        return 0.0


def run_suites(
    names: Sequence[str],
    arm: str,
    out_dir: str | os.PathLike[str],
    *,
    backend: HFBackend | HttpBackend,
    max_new_tokens: int,
    seed: int = 0,
    limit: int | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    suite_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    resume: bool = True,
    system: str | None = None,
) -> dict[str, Path]:
    """Run each suite in `names` for one arm; returns `{suite: records path}`.

    Records go to `out_dir/<suite>/<arm>.jsonl` and the run header (the settings
    that decide the outputs, see `eval.header`) to `<arm>.header.json` beside it.
    The header adds `suite`, `suite_source`, `suite_sha256`, `suite_verified`,
    `limit` and `grader` to the backend's keys, so `config_hash` differs per
    suite, and a base and an edit arm pair only when all of them match.

    Each suite is read by `load_suite` (the pinned download, cached under
    `cache_dir`, or the file in `suite_paths[name]`, whose sha256 must equal the
    pin: a wrong file raises `ValueError` before anything is generated). Decoding
    is greedy, one request or sequence per item. `limit` keeps the first N items
    in pinned order and is recorded in the header: for a smoke run, never for a
    verdict. For the image suites (chartnet_csv, chartnet_summary, varex) `limit` is
    instead the size of a seeded sample (seed 0); chartnet_* require it.

    Generation uses a placeholder scorer, because the generate step scores with
    `(gold, output)` and IFEval needs the whole item. Once every item has a
    record, each is regraded with `suite_grader(name)(item, output)` and the file
    is rewritten (atomically) with the real scores. A file left by a crash
    therefore holds scores of 0 until a resume finishes it. With `resume=True`
    (the default) a partly written file continues without duplicates; its header
    must have the same `config_hash`, else `ValueError`. With `resume=False` a
    non-empty file raises `FileExistsError`.

    `system` makes the arm a prompt arm: the text is sent as a system message and
    recorded in the header (`system`, `system_sha256`), so the records still pair
    with a base arm run without it (the prompt hash covers the item alone) and a
    resume under another `system` raises. Run the `prompt` arm with the base backend
    and the `edit+prompt` arm with the edited one, both with the same `system`.
    """
    if not names or len(set(names)) != len(names):
        raise ValueError("names must be a non-empty list without repeats")
    unknown = [n for n in names if n not in PINS]
    if unknown:
        raise ValueError(f"unknown suites {unknown}; expected from {list(PINS)}")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError(f"limit must be an int >= 1 or None, got {limit!r}")
    if limit is None and (need := [n for n in names if n.startswith("chartnet_")]):
        raise ValueError(f"{need} sample from a 10,000-row shard: pass limit")
    graders = {n: suite_grader(n) for n in names}  # before any request: some have none
    paths = suite_paths or {}
    out: dict[str, Path] = {}
    for name in names:
        grade = graders[name]
        data = load_suite(
            name,
            paths.get(name),
            cache_dir=cache_dir,
            n=limit if name in IMAGE_SUITES else None,
        )
        items = data.items[:limit]
        path = Path(out_dir) / name / f"{arm}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {
            **_header(backend, max_new_tokens, seed, system),
            "suite": name,
            "suite_source": data.source,
            "suite_sha256": data.sha256,
            "suite_verified": data.verified,
            "limit": limit,
            "grader": f"suite_grader:{name}",
        }
        records = _generate(
            backend, items, arm, path, header, max_new_tokens, seed, resume, system
        )
        graded = [
            replace(r, score=_score(grade, name, item, r.output))
            for item, r in zip(items, records, strict=True)
        ]
        tmp = path.with_name(path.name + ".tmp")
        write_jsonl(tmp, graded)
        tmp.replace(path)
        out[name] = path
    return out
