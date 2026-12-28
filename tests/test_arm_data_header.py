import hashlib
from pathlib import Path

from astro_weights.eval.arm_config import data_header, load_arm_config


def test_data_header_hashes_items_and_names_split(tmp_path: Path) -> None:
    items = tmp_path / "items.jsonl"
    items.write_text('{"item_id": "1", "prompt": "p", "gold": "g"}\n')
    toml = tmp_path / "arm.toml"
    toml.write_text(
        'kind = "http"\narm = "base"\nbase_url = "http://x"\nmodel = "m"\n'
        'max_new_tokens = 8\nout = "o.jsonl"\nitems = "items.jsonl"\ngrader = "exact"\n'
    )
    want = hashlib.sha256(items.read_bytes()).hexdigest()
    assert data_header(load_arm_config(toml)) == {"dataset_sha256": want}
