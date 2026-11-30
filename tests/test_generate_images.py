"""Image items on the HF runner, with a fake processor and a tiny Llama.

No tiny image-text model is built here: Pillow is not installed in the test
environment, so a real processor cannot run. The fake processor records what the
runner gives it and tokenizes the text with the plain tokenizer; the model is the
tiny Llama and ignores the image.
"""

import hashlib
import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from astro_weights.eval import grade_exact

pytest.importorskip("torch")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from astro_weights.runners import generate as generate_mod
from astro_weights.runners.generate import generate_records

PNG = Path(__file__).parent / "data" / "images" / "red.png"
PIN = {"path": str(PNG), "sha256": hashlib.sha256(PNG.read_bytes()).hexdigest()}
ITEMS: list[dict[str, Any]] = [
    {"item_id": "t", "prompt": "w1 w2", "gold": "w5"},
    {"item_id": "i", "prompt": "w1 w3", "gold": "w5", "image": PIN},
]


@pytest.fixture
def tok() -> Any:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2} | {f"w{i}": i + 3 for i in range(125)}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=t, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        pad_token="</s>", chat_template="{% for m in messages %}{{ m['content'] }} {% endfor %}w9",
    )  # fmt: skip


class FakeProcessor:
    def __init__(self, tok: Any) -> None:
        self.tok = tok
        self.templated: list[Any] = []
        self.called: list[tuple[Any, Any]] = []

    def apply_chat_template(self, messages: Any, **kw: Any) -> str:
        assert kw == {"tokenize": False, "add_generation_prompt": True}
        self.templated.append(messages)
        return (
            " ".join(
                p["text"] for m in messages for p in m["content"] if p["type"] == "text"
            )
            + " w9"
        )

    def __call__(
        self, *, text: list[str], images: list[Any], return_tensors: str
    ) -> Any:
        self.called.append((text, images))
        return self.tok(
            text[0], return_tensors=return_tensors, add_special_tokens=False
        )


@pytest.fixture
def no_pillow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        generate_mod, "_load_image", lambda item: ("img", item["item_id"])
    )


def test_image_item_goes_through_the_processor(
    tiny_llama: Any, tok: Any, no_pillow: None
) -> None:
    proc = FakeProcessor(tok)
    recs = generate_records(tiny_llama, tok, ITEMS, "a", grade_exact, 4, processor=proc)
    assert proc.templated == [
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "w1 w3"}],
            }
        ]
    ]
    assert proc.called == [(["w1 w3 w9"], [("img", "i")])]
    assert len({r.prompt_hash for r in recs}) == 2


def test_text_only_does_not_need_a_processor(tiny_llama: Any, tok: Any) -> None:
    recs = generate_records(tiny_llama, tok, ITEMS[:1], "a", grade_exact, 4)
    assert len(recs) == 1


def test_image_hash_is_in_prompt_hash(
    tiny_llama: Any, tok: Any, tmp_path: Path, no_pillow: None
) -> None:
    other = tmp_path / "o.png"
    other.write_bytes(PNG.read_bytes() + b"\x00")
    pin = {"path": str(other), "sha256": hashlib.sha256(other.read_bytes()).hexdigest()}
    a = generate_records(
        tiny_llama, tok, ITEMS[1:], "a", grade_exact, 2, processor=FakeProcessor(tok)
    )
    b = generate_records(
        tiny_llama,
        tok,
        [ITEMS[1] | {"image": pin}],
        "a",
        grade_exact,
        2,
        processor=FakeProcessor(tok),
    )
    assert a[0].prompt_hash != b[0].prompt_hash


def test_system_goes_in_as_a_text_part(
    tiny_llama: Any, tok: Any, no_pillow: None
) -> None:
    proc = FakeProcessor(tok)
    generate_records(
        tiny_llama, tok, ITEMS[1:], "a", grade_exact, 2, system="w7", processor=proc
    )
    assert proc.templated[0][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "w7"}],
    }


def test_refusals(tiny_llama: Any, tok: Any) -> None:
    with pytest.raises(ValueError, match=r"item 'i'.*pass processor"):
        generate_records(tiny_llama, tok, ITEMS, "a", grade_exact, 2)
    proc = FakeProcessor(tok)
    with pytest.raises(ValueError, match="chat=True and batch_size=1"):
        generate_records(
            tiny_llama, tok, ITEMS, "a", grade_exact, 2, batch_size=2, processor=proc
        )
    with pytest.raises(ValueError, match="chat=True and batch_size=1"):
        generate_records(
            tiny_llama, tok, ITEMS, "a", grade_exact, 2, chat=False, processor=proc
        )
    bad = [ITEMS[1] | {"image": {**PIN, "sha256": "0" * 64}}]
    with pytest.raises(ValueError, match=r"item 'i'.*sha256"):
        generate_records(tiny_llama, tok, bad, "a", grade_exact, 2, processor=proc)
    assert proc.called == []


def test_load_image_opens_bytes_with_pil(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bytes] = []

    class Img:
        def convert(self, mode: str) -> str:
            return f"converted {mode}"

    def open_(f: io.BytesIO) -> Img:
        seen.append(f.read())
        return Img()

    pil = types.ModuleType("PIL")
    mod = types.ModuleType("PIL.Image")
    mod.open = open_  # type: ignore[attr-defined]
    pil.Image = mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", mod)
    got = generate_mod._load_image(ITEMS[1])
    assert got == "converted RGB"
    assert seen == [PNG.read_bytes()]
