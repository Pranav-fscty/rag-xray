"""Offline token counting: tiktoken cl100k_base from the encoding file vendored in xray/_tiktoken (never downloads);
falls back to chars/4 if tiktoken or the file is missing. Neither is the target's tokenizer: good for slopes and
ratios, only roughly right in absolute terms."""
from __future__ import annotations

import functools
import os
from pathlib import Path

ENC_DIR = Path(__file__).parent / "_tiktoken"
ENC_FILE = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"  # tiktoken's cache name for cl100k_base (sha1 of its URL)


@functools.cache
def _encoder():
    if not (ENC_DIR / ENC_FILE).exists():
        return None  # tiktoken would try to download it; offline means fall back instead
    old = os.environ.get("TIKTOKEN_CACHE_DIR")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(ENC_DIR)
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # not installed, corrupt file, ...: fall back, never fail a probe over token counts
        return None
    finally:
        if old is None:
            os.environ.pop("TIKTOKEN_CACHE_DIR", None)
        else:
            os.environ["TIKTOKEN_CACHE_DIR"] = old


def tokenizer_name() -> str:
    return "tiktoken cl100k_base" if _encoder() else "chars/4 fallback"


def count_tokens(text: str) -> float:
    enc = _encoder()
    return float(len(enc.encode(text, disallowed_special=()))) if enc else len(text) / 4


def truncate(text: str, n: int) -> str:
    """The first n tokens of text (same tokenizer as count_tokens)."""
    enc = _encoder()
    return enc.decode(enc.encode(text, disallowed_special=())[:n]) if enc else text[:n * 4]
