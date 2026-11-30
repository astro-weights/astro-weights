"""Regression suites (GSM8K, IFEval, MMLU-Pro, ChartNet, VAREX) at a pinned revision and hash.

No suite data ships with the package. `load_suite` reads a file you give it, or
downloads the pinned files from the Hugging Face Hub (standard library only), and
checks their sha256 against the pin either way. Items are dicts with `item_id`,
`prompt` and `gold`, which is what the runners take; the image suites add an
`image` (`{"path", "sha256"}`). Standard library at import time; parquet sources
need pyarrow (`pip install 'astro-weights[eval]'`).
"""

import hashlib
import json
import os
import re
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astro_weights.eval.csv_recall import csv_recall, gold_cells
from astro_weights.eval.grade import answer_part, grade_choice, grade_math
from astro_weights.eval.images import _mime
from astro_weights.eval.teds import teds_csv
from astro_weights.eval.varex import grade_varex, n_fields, varex_prompt

__all__ = [
    "IMAGE_SUITES",
    "MORE_PINS",
    "PINS",
    "SUITES",
    "Pin",
    "SuiteData",
    "load_suite",
    "suite_grader",
]

_HUB = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class Pin:
    """One source file of a suite, fixed by repo, revision and sha256."""

    repo: str
    revision: str
    filename: str
    sha256: str
    rows: int
    fmt: str  # "parquet", "jsonl" or "json"


# Verified on each dataset's Hub page and by hashing the downloaded file.
PINS: dict[str, Pin] = {
    # PDR 0.3 §8 pins the derived data/bench/gsm8k.jsonl (sha256 c55b65bc...), not
    # this source file; the prompt template there is not recorded, so it cannot be
    # rebuilt from here. The row count and revision match.
    "gsm8k": Pin(
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
        1319,
        "parquet",
    ),
    "ifeval": Pin(
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
        "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
        541,
        "jsonl",
    ),
    "mmlu_pro": Pin(
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "data/test-00000-of-00001.parquet",
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
        12032,
        "parquet",
    ),
}
# ChartNet: one shard of the core_permissive config (cdla-permissive-2.0) and no
# other file of the dataset. Both chart suites read it, so it is fetched once.
_CHARTNET = Pin(
    "ibm-granite/ChartNet",
    "ee4f3ce8fbfa83a6a995dbbba18c493a2556491d",
    "core_permissive/core_permissive_000.parquet",
    "4009cd08ce8078083e5bd4fb1699e5e668c23e7a05633e340394473a9375f2ea",
    10000,
    "parquet",
)
_VAREX = "2dfc3386a4567c7d56bf1abf4d12ff42afed27b6"
PINS["chartnet_csv"] = PINS["chartnet_summary"] = _CHARTNET
PINS["varex"] = Pin(
    "ibm-research/VAREX",
    _VAREX,
    "data/benchmark-00000-of-00004.parquet",
    "f0328edd6242318f97eb85fdd63466ec6a9db1482b7edd3ddb92de2bc535e147",
    444,
    "parquet",
)
# The rest of a suite's files, read after PINS[name]. VAREX: three more parts and
# the field exclusions its scorer requires.
MORE_PINS: dict[str, tuple[Pin, ...]] = {
    "varex": (
        Pin(
            "ibm-research/VAREX",
            _VAREX,
            "data/benchmark-00001-of-00004.parquet",
            "6eee390d60212571269d1002fe335d635f149e5850a0ed05dd1b3dc77a8a5d07",
            444,
            "parquet",
        ),
        Pin(
            "ibm-research/VAREX",
            _VAREX,
            "data/benchmark-00002-of-00004.parquet",
            "03c5411bb91eaaacedd77ee280e4e92359fa18cb26f5bf9a0cfab53481c4c194",
            444,
            "parquet",
        ),
        Pin(
            "ibm-research/VAREX",
            _VAREX,
            "data/benchmark-00003-of-00004.parquet",
            "b2304eb66183063d18da6d93bf6ce73283fa5dfa5b39611082f1b85a5f2874c7",
            445,
            "parquet",
        ),
        Pin(
            "ibm-research/VAREX",
            _VAREX,
            "field_exclusions.json",
            "b07e545709b337176e50d7a6b3460cabce62029552b5d41c5881ff7fea04fdd9",
            306,
            "json",
        ),
    ),
}
SUITES = tuple(PINS)
IMAGE_SUITES = frozenset({"chartnet_csv", "chartnet_summary", "varex"})

_GSM8K_ASK = "\n\nPut your final answer in \\boxed{}."
_MMLU_ASK = "\n\nAnswer with the letter of the correct option in \\boxed{}."


@dataclass(frozen=True)
class SuiteData:
    """Items plus where they came from.

    `sha256` is the hash of the file actually read. `verified` is False only for
    a user file loaded with `verify=False` whose hash differs from the pin; record
    `sha256` and `source` in the run header then.
    """

    items: list[dict[str, Any]]
    sha256: str
    source: str
    verified: bool


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download(repo: str, revision: str, filename: str, dest: Path) -> None:
    """Fetch one file of a Hub dataset at a revision into `dest`."""
    url = f"{_HUB}/{repo}/resolve/{revision}/{filename}"
    with urllib.request.urlopen(url, timeout=60) as r, dest.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def _cache_root(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "astro-weights" / "suites"


def _fetch(pin: Pin, cache_dir: str | os.PathLike[str] | None) -> Path:
    """The pinned file in the cache; downloaded and hash-checked if absent."""
    dest = _cache_root(cache_dir) / pin.repo.replace("/", "--") / pin.revision
    dest = dest / pin.filename
    if dest.is_file() and _sha256(dest) == pin.sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # unique per call, so two processes loading the same suite never share a file
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False
    ) as tmp:
        part = Path(tmp.name)
    try:
        _download(pin.repo, pin.revision, pin.filename, part)
        actual = _sha256(part)
        if actual != pin.sha256:
            raise ValueError(
                f"{pin.repo}@{pin.revision[:12]} {pin.filename}: downloaded sha256 "
                f"{actual} != pinned {pin.sha256}"
            )
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def _pq() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ModuleNotFoundError(
            "reading parquet suites needs: pip install 'astro-weights[eval]'",
            name=e.name,
        ) from e
    return pq


def _parquet_rows(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = _pq().read_table(path, columns=columns).to_pylist()
    return rows


def _pick_rows(
    path: Path, key: str, wanted: set[str], columns: list[str]
) -> dict[str, dict[str, Any]]:
    """Rows of `wanted` keys, reading only the row groups that hold one."""
    f = _pq().ParquetFile(path)
    out: dict[str, dict[str, Any]] = {}
    for g in range(f.num_row_groups):
        keys = f.read_row_group(g, columns=[key]).column(key).to_pylist()
        if wanted.intersection(keys):
            for row in f.read_row_group(g, columns=columns).to_pylist():
                if row[key] in wanted:
                    out[row[key]] = row
    return out


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _gsm8k(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for i, row in enumerate(rows):
        _, sep, gold = str(row["answer"]).rpartition("#### ")
        if not sep:
            raise ValueError(f"gsm8k row {i} has no '#### ' answer line")
        items.append(
            {
                "item_id": f"gsm8k-{i}",
                "prompt": str(row["question"]) + _GSM8K_ASK,
                "gold": gold.strip(),
            }
        )
    return items


def _ifeval(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "item_id": f"ifeval-{row['key']}",
            "prompt": row["prompt"],
            "gold": ",".join(row["instruction_id_list"]),
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": [dict(k) for k in row["kwargs"]],
        }
        for row in rows
    ]


def _mmlu_pro(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        options = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(row["options"]))
        items.append(
            {
                "item_id": f"mmlu_pro-{row['question_id']}",
                "prompt": f"{row['question']}\n\n{options}{_MMLU_ASK}",
                "gold": str(row["answer"]),
                "category": row["category"],
            }
        )
    return items


_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}
_CHART_TAG = {"chartnet_csv": "<chart2csv>", "chartnet_summary": "<chart2summary>"}


def _sample(ids: list[str], n: int | None, seed: int) -> list[str]:
    """`ids` in file order, or the first `n` by sha256(f"{seed}:{id}").

    The order depends only on the ids and the seed, never on row order, and the
    sample of n is a prefix of the sample of any larger n.
    """
    if len(set(ids)) != len(ids):
        raise ValueError("source has duplicate ids")
    if n is None:
        return ids
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(ids):
        raise ValueError(
            f"n must be an int in 1..{len(ids)} (rows in the source): {n!r}"
        )
    return sorted(
        ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()
    )[:n]


def _store_image(
    item_id: str, row: Mapping[str, Any], cache_dir: str | os.PathLike[str] | None
) -> dict[str, str]:
    """Write a parquet image struct once into the cache as <sha256>.<ext>."""
    data: bytes = (row.get("image") or {}).get("bytes") or b""
    ext = _EXT.get(_mime(data) or "")
    if ext is None:
        raise ValueError(f"{item_id}: image is missing or not png, jpeg or webp")
    sha = hashlib.sha256(data).hexdigest()
    dest = (_cache_root(cache_dir) / "images" / f"{sha}.{ext}").resolve()
    if not (dest.is_file() and dest.read_bytes() == data):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return {"path": str(dest), "sha256": sha}


def _chartnet(
    name: str, files: list[Path], cache_dir: str | os.PathLike[str] | None,
    n: int | None, seed: int,
) -> list[dict[str, Any]]:  # fmt: skip
    if n is None:
        raise ValueError(
            f"{name} samples its items from a 10,000-row shard: pass n "
            "(run_suites: limit)"
        )
    ids = [r["id"] for r in _parquet_rows(files[0], ["id"])]
    picked = _sample(ids, n, seed)
    rows = _pick_rows(
        files[0], "id", set(picked),
        ["id", "image", "csv", "summary", "chart_type", "library"],
    )  # fmt: skip
    items = []
    for i in picked:
        row = rows[i]
        item_id = f"chartnet-{i}"
        item = {
            "item_id": item_id,
            "prompt": _CHART_TAG[name],
            "gold": row["csv"],
            "image": _store_image(item_id, row, cache_dir),
            "chart_type": row["chart_type"],
            "library": row["library"],
        }
        if name == "chartnet_summary":
            if gold_cells(row["csv"]) == ([], []):
                continue  # nothing for csv_recall to score
            item["summary"] = row["summary"]
        items.append(item)
    return items


def _varex(
    files: list[Path], cache_dir: str | os.PathLike[str] | None,
    n: int | None, seed: int,
) -> list[dict[str, Any]]:  # fmt: skip
    *parts, exclusions_file = files
    exclusions = json.loads(exclusions_file.read_text(encoding="utf-8"))["exclusions"]
    docs: dict[str, tuple[Path, dict[str, Any], int]] = {}
    for part in parts:
        for row in _parquet_rows(part, ["doc_id", "split", "schema", "ground_truth"]):
            excluded = exclusions.get(row["doc_id"], ())
            count = n_fields(json.loads(row["ground_truth"]), excluded)
            if count:  # the reference scores a document with no field never
                docs[row["doc_id"]] = (part, row, count)
    picked = _sample(list(docs), n, seed)
    images: dict[str, dict[str, Any]] = {}
    for part in parts:
        want = {d for d in picked if docs[d][0] == part}
        if want:
            images |= _pick_rows(part, "doc_id", want, ["doc_id", "image"])
    items = []
    for d in picked:
        _, row, count = docs[d]
        item_id = f"varex-{d}"
        items.append(
            {
                "item_id": item_id,
                "prompt": varex_prompt(row["schema"]),
                "gold": row["ground_truth"],
                "image": _store_image(item_id, images[d], cache_dir),
                "split": row["split"],
                "n_fields": count,
                "excluded": sorted(exclusions.get(d, ())),
            }
        )
    return items


_BUILD: dict[str, Callable[[list[dict[str, Any]]], list[dict[str, Any]]]] = {
    "gsm8k": _gsm8k,
    "ifeval": _ifeval,
    "mmlu_pro": _mmlu_pro,
}


def _files(name: str) -> tuple[Pin, ...]:
    return (PINS[name], *MORE_PINS.get(name, ()))


def _local_files(name: str, pins: tuple[Pin, ...], path: Path) -> list[Path]:
    """The suite's files at `path`: the file itself, or a directory holding each
    pinned file under its base name when the suite has several."""
    if len(pins) == 1:
        return [path]
    if not path.is_dir():
        raise ValueError(f"{name}: path must be a directory holding {len(pins)} files")
    files = [path / Path(p.filename).name for p in pins]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise ValueError(f"{name}: {path} lacks {missing}")
    return files


def load_suite(
    name: str,
    path: str | os.PathLike[str] | None = None,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    verify: bool = True,
    n: int | None = None,
    seed: int = 0,
) -> SuiteData:
    """Items of a suite: "gsm8k", "ifeval", "mmlu_pro", "chartnet_csv",
    "chartnet_summary" or "varex".

    With `path`, reads that file in the pinned source format (see `PINS`) and
    refuses it with a ValueError naming both hashes unless its sha256 equals the
    pin; `verify=False` accepts any hash and returns it in `SuiteData.sha256` with
    `verified=False`. Without `path`, downloads the pinned file (cached under
    `cache_dir`, default `$XDG_CACHE_HOME/astro-weights/suites`) and always
    checks it. A suite with several files (`MORE_PINS`) takes a directory as
    `path` holding each file under its base name, and its `sha256` is the sha256
    of the lines `<sha256>  <base name>` of its files in pin order.

    Item ids are `gsm8k-<row>`, `ifeval-<key>`, `mmlu_pro-<question_id>`,
    `chartnet-<id>` and `varex-<doc_id>`. Prompt templates are fixed:

    - gsm8k: the question, then "Put your final answer in \\boxed{}.". Gold is the
      text after `#### `; grade with `suite_grader` (math_verify).
    - mmlu_pro: the question, the options as `A. ...` lines, then "Answer with the
      letter of the correct option in \\boxed{}.". Gold is the letter.
    - ifeval: the dataset prompt unchanged. Items also carry `instruction_id_list`
      and `kwargs`, which the grader reads; gold is the ids joined by commas.
    - chartnet_csv, chartnet_summary: the Granite Vision task tag `<chart2csv>` or
      `<chart2summary>` as the whole user text, with the chart image. Gold is the
      reference CSV (chartnet_summary items also carry the reference `summary`).
      Only shard 000 of the ChartNet `core_permissive` config is ever read. The
      items are the first `n` rows by sha256 of `<seed>:<id>` (`n` is required,
      at most the shard's rows), so a sample is stable and the same however the
      rows are ordered. chartnet_csv is graded by `teds_csv` (own CSV to table rule, not comparable with the card's TEDS); chartnet_summary by
      `csv_recall`, and its sample leaves out charts whose gold CSV has no cell, so it
      can hold fewer than n items.
    - varex: the Granite Vision 5.0 key-value prompt with the document's JSON
      schema (`varex.varex_prompt`) and the 200 DPI page image. Gold is the
      ground-truth JSON text; items also carry `split`, `excluded` (field paths
      the scorer skips) and `n_fields`. Documents with no scored field are left
      out. All documents in pinned order, or with `n` the same seeded sample.

    Images of the image suites are written once into `cache_dir`/images as
    `<sha256>.<ext>`; an item's `image` is `{"path", "sha256"}` with that path.
    `n` and `seed` apply to those suites only. Neither dataset's rows or images
    are ever part of this package.
    """
    if name not in PINS:
        raise ValueError(f"unknown suite {name!r}; expected one of {list(PINS)}")
    if name not in IMAGE_SUITES and n is not None:
        raise ValueError(f"{name}: n applies only to {sorted(IMAGE_SUITES)}")
    pins = _files(name)
    if path is None:
        files = [_fetch(p, cache_dir) for p in pins]
        source = ",".join(f"{p.repo}@{p.revision}:{p.filename}" for p in pins)
    else:
        files = _local_files(name, pins, Path(path))
        source = str(path)
    shas = [_sha256(f) for f in files]
    bad = [
        (f, s, p) for f, s, p in zip(files, shas, pins, strict=True) if s != p.sha256
    ]
    if bad and (verify or path is None):
        f, s, p = bad[0]
        raise ValueError(f"{name}: {f} has sha256 {s}, expected {p.sha256}")
    if len(pins) == 1:
        actual = shas[0]
    else:
        lines = "".join(f"{s}  {f.name}\n" for f, s in zip(files, shas, strict=True))
        actual = hashlib.sha256(lines.encode()).hexdigest()
    if name in _CHART_TAG:
        items = _chartnet(name, files, cache_dir, n, seed)
    elif name == "varex":
        items = _varex(files, cache_dir, n, seed)
    else:
        read = _parquet_rows if pins[0].fmt == "parquet" else _jsonl_rows
        items = _BUILD[name](read(files[0]))
    if name in IMAGE_SUITES and n is not None:
        source += f"#n={n},seed={seed}"
    return SuiteData(items, actual, source, not bad)


def _unfence(text: str) -> str:
    """The inside of the first Markdown code fence, else the text stripped."""
    m = re.search(r"```[^\n`]*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def suite_grader(name: str) -> Callable[[Mapping[str, Any], str], float]:
    """Grader `(item, answer) -> score in [0, 1]` for a suite.

    gsm8k uses `grade_math` (needs the `eval` extra), mmlu_pro `grade_choice`,
    ifeval strict prompt-level accuracy (`grade_ifeval`; 1.0 only when every
    instruction is followed), chartnet_csv `teds_csv` of the answer's CSV against
    the gold CSV (`teds_csv`; a Markdown code fence around the CSV is removed) and
    varex the share of the document's scored fields answered right
    (`varex.grade_varex`; the fence is removed too) and chartnet_summary
    `csv_recall`, the share of the gold CSV's labels and numbers the summary
    mentions (a proxy, not a summary-quality score). Text before the last
    `</think>` is ignored.
    """
    if name == "gsm8k":

        def gsm8k(item: Mapping[str, Any], answer: str) -> float:
            return float(
                grade_math(item["gold"], answer_part(answer), strip_commas=True)
            )

        return gsm8k
    if name == "mmlu_pro":

        def mmlu_pro(item: Mapping[str, Any], answer: str) -> float:
            return float(grade_choice(item["gold"], answer_part(answer)))

        return mmlu_pro
    if name == "ifeval":
        from astro_weights.eval.ifeval import grade_ifeval

        return grade_ifeval
    if name == "chartnet_csv":

        def chartnet_csv(item: Mapping[str, Any], answer: str) -> float:
            return teds_csv(_unfence(answer_part(answer)), item["gold"])

        return chartnet_csv
    if name == "chartnet_summary":

        def chartnet_summary(item: Mapping[str, Any], answer: str) -> float:
            return csv_recall(_unfence(answer_part(answer)), item["gold"])

        return chartnet_summary
    if name == "varex":

        def varex(item: Mapping[str, Any], answer: str) -> float:
            return grade_varex(item, _unfence(answer_part(answer)))

        return varex
    raise ValueError(f"unknown suite {name!r}; expected one of {list(PINS)}")
