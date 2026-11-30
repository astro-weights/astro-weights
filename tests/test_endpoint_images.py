"""Image items over the chat endpoint: content parts, hash re-check, text unchanged."""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fake_endpoint import ok, serve

from astro_weights.eval import grade_exact, read_jsonl
from astro_weights.runners.endpoint import generate_records_http

PNG = Path(__file__).parent / "data" / "images" / "red.png"


def _pin(path: Path = PNG) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _items(*, image: bool) -> list[dict[str, Any]]:
    return [
        {"item_id": "t", "prompt": "plain", "gold": "a"},
        {"item_id": "i", "prompt": "what colour", "gold": "a"}
        | ({"image": _pin()} if image else {}),
    ]


def _messages(state: Any) -> dict[str, Any]:
    return {
        r["body"]["messages"][-1]["content"]
        if isinstance(r["body"]["messages"][-1]["content"], str)
        else r["body"]["messages"][-1]["content"][1]["text"]: r["body"]
        for r in state.requests
        if "body" in r
    }


def test_image_item_sends_image_part_then_text() -> None:
    with serve(lambda _b: ok("a")) as (url, state):
        recs = generate_records_http(url, "m", _items(image=True), "x", grade_exact, 8)
    assert [r.score for r in recs] == [1.0, 1.0]
    body = _messages(state)
    assert body["plain"]["messages"] == [{"role": "user", "content": "plain"}]
    b64 = base64.b64encode(PNG.read_bytes()).decode()
    assert body["what colour"]["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
                {"type": "text", "text": "what colour"},
            ],
        }
    ]


def test_text_requests_are_byte_identical_to_before() -> None:
    """The same text item makes the same body, with or without an image item beside it."""
    bodies = []
    for image in (False, True):
        with serve(lambda _b: ok("a")) as (url, state):
            generate_records_http(url, "m", _items(image=image), "x", grade_exact, 8)
        bodies.append(json.dumps(_messages(state)["plain"], sort_keys=True))
    assert bodies[0] == bodies[1]
    assert json.loads(bodies[0])["messages"] == [{"role": "user", "content": "plain"}]


def test_prompt_hash_covers_the_image(tmp_path: Path) -> None:
    other = tmp_path / "o.png"
    other.write_bytes(PNG.read_bytes() + b"\x00")
    plain = {"item_id": "i", "prompt": "q", "gold": "a"}
    hashes = []
    for item in (plain, plain | {"image": _pin()}, plain | {"image": _pin(other)}):
        with serve(lambda _b: ok("a")) as (url, _s):
            hashes.append(
                generate_records_http(url, "m", [item], "x", grade_exact, 8)[
                    0
                ].prompt_hash
            )
    assert len(set(hashes)) == 3


def test_bad_pin_refused_before_any_request(tmp_path: Path) -> None:
    items = _items(image=True)
    items[1]["image"]["sha256"] = "0" * 64
    with (
        serve(lambda _b: ok("a")) as (url, state),
        pytest.raises(ValueError, match="item 'i'"),
    ):
        generate_records_http(url, "m", items, "x", grade_exact, 8)
    assert state.requests == []


def test_hash_rechecked_when_sent(tmp_path: Path) -> None:
    img = tmp_path / "x.png"
    img.write_bytes(PNG.read_bytes())
    items: list[dict[str, Any]] = [
        {"item_id": "i", "prompt": "q", "gold": "a", "image": _pin(img)}
    ]
    out = tmp_path / "o.jsonl"

    def swap(_b: dict[str, Any]) -> Any:
        img.write_bytes(b"\x89PNG\r\n\x1a\nchanged")
        return ok("a")

    items.append({"item_id": "j", "prompt": "q2", "gold": "a", "image": _pin(img)})
    items[1]["image"]["sha256"] = items[0]["image"]["sha256"]  # same pin, file swapped
    with serve(swap) as (url, _s), pytest.raises(ValueError, match=r"item 'j'.*sha256"):
        generate_records_http(url, "m", items, "x", grade_exact, 8, out=out)
    assert len(read_jsonl(out)) == 1  # the first item was sent before the swap
