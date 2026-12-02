"""Canonical content hashing helpers."""

from __future__ import annotations

import hashlib


def canonical_text_sha256(content: bytes) -> str:
    """Hash strict UTF-8 text after normalizing CRLF and CR line endings to LF."""

    text = content.decode("utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
