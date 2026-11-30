"""Pinned images of eval items: read, hash-check, mime from magic bytes (stdlib only)."""

import base64
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

__all__ = ["data_uri", "read_image", "resolve_image"]

_SHA = re.compile(r"[0-9a-f]{64}")
_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
)


def _mime(data: bytes) -> str | None:
    for magic, mime in _MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def resolve_image(item_id: str, image: object, base: Path) -> dict[str, str]:
    """`{"path", "sha256"}` of an item's `image` key, with `path` made absolute.

    A relative path is taken from `base` (the items file's directory). Only the
    shape is checked here; `read_image` reads and hashes the file.
    """
    if not (
        isinstance(image, Mapping)
        and set(image) == {"path", "sha256"}
        and isinstance(image["path"], str)
        and image["path"]
        and isinstance(image["sha256"], str)
        and _SHA.fullmatch(image["sha256"])
    ):
        raise ValueError(
            f"item {item_id!r}: image must be "
            '{"path": str, "sha256": 64 lowercase hex digits}'
        )
    return {"path": str(base / image["path"]), "sha256": image["sha256"]}


def read_image(item_id: str, image: Mapping[str, str]) -> tuple[bytes, str]:
    """The bytes and mime type of a pinned image, after checking its sha256.

    ValueError names the item and path for a missing file, a hash that differs
    (both hashes are shown) and a format other than png, jpeg or webp.
    """
    path = Path(image["path"])
    try:
        data = path.read_bytes()
    except OSError as e:
        raise ValueError(f"item {item_id!r}: cannot read image {path}: {e}") from e
    got = hashlib.sha256(data).hexdigest()
    if got != image["sha256"]:
        raise ValueError(
            f"item {item_id!r}: image {path} has sha256 {got}, items file pins "
            f"{image['sha256']}"
        )
    mime = _mime(data)
    if mime is None:
        raise ValueError(
            f"item {item_id!r}: image {path} is not png, jpeg or webp (by its bytes)"
        )
    return data, mime


def data_uri(item_id: str, image: Mapping[str, str]) -> str:
    """`data:<mime>;base64,<data>` of a pinned image (hash checked on every call)."""
    data, mime = read_image(item_id, image)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
