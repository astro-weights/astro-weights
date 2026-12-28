"""kept_header names the CONFIG keys that block a resume."""

from pathlib import Path

import pytest

from astro_weights.eval.header import write_header
from astro_weights.runners.header_guard import kept_header


def _old(tmp_path: Path) -> Path:
    path = tmp_path / "arm.jsonl"
    write_header(
        tmp_path / "arm.header.json",
        {"backend": "vllm", "vllm_version": "0.33.0", "max_new_tokens": 4096,
         "base_url": "http://a", "seed": 0},
    )  # fmt: skip
    return path


def test_refusal_names_keys_and_values(tmp_path: Path) -> None:
    path = _old(tmp_path)
    new = {"backend": "vllm", "vllm_version": "0.33.0", "max_new_tokens": 2048,
           "base_url": "http://b", "seed": 0}  # fmt: skip
    with pytest.raises(ValueError, match="max_new_tokens: records=4096 now=2048") as e:
        kept_header(path, new)
    assert "base_url" not in str(e.value)  # provenance never blocks
    assert "server up" not in str(e.value)


def test_server_down_hint(tmp_path: Path) -> None:
    path = _old(tmp_path)
    new = {"backend": "unknown", "max_new_tokens": 4096, "seed": 0}
    with pytest.raises(ValueError, match="is the server up") as e:
        kept_header(path, new)
    assert "vllm_version: records='0.33.0' now='<missing>'" in str(e.value)


def test_same_config_resumes(tmp_path: Path) -> None:
    path = _old(tmp_path)
    new = {"backend": "vllm", "vllm_version": "0.33.0", "max_new_tokens": 4096.0,
           "base_url": "http://c", "seed": 0}  # fmt: skip
    kept = kept_header(path, new)
    assert kept is not None
    assert kept["base_url"] == "http://a"


def test_resume_on_other_data_refused(tmp_path: Path) -> None:
    path = tmp_path / "arm.jsonl"
    old = {"seed": 0, "dataset_sha256": "aa", "split": "dev"}
    write_header(tmp_path / "arm.header.json", old)
    with pytest.raises(ValueError, match="dataset_sha256: records='aa' now='bb'"):
        kept_header(path, {**old, "dataset_sha256": "bb"})
    assert kept_header(path, {"seed": 0, "dataset_sha256": "aa"}) == old
