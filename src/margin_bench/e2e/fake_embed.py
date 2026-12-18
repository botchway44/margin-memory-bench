"""The fake embedding model: a text becomes a unit vector from a hash of its words, so a test needs no model and gets the same vector for the same text every time.

Words are the lower-cased runs of letters and digits of the text. Each word adds +1 or -1 (decided by the hash) to one of EMBED_DIM buckets (also decided by the hash); the sum is
scaled to length 1 (llama-server's embedding server answers normalised vectors). Word order does not matter; texts that share words have a positive cosine, texts that share none have
a cosine of about 0 (exactly 0 unless two words hash to the same bucket). A text with no words gets the first unit vector.
"""

from __future__ import annotations

import hashlib
import math
import re

EMBED_DIM = 384  # bge-small's dimension, so the store's stamp and storage see the shape the real model gives
WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def embed_text(text: str) -> list[float]:
    vector = [0.0] * EMBED_DIM
    for word in words(text):
        digest = hashlib.sha256(word.encode()).digest()
        bucket = int.from_bytes(digest[:4], "big") % EMBED_DIM
        vector[bucket] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        vector[0] = 1.0
        return vector
    return [x / norm for x in vector]
