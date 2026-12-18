"""The embedding and reranking models of the comparison (docs/plans/memory-search-compare.md section 3c). GGUF files live in the data folder, never in git.

Licences (Hugging Face model cards, 2026-12-17): bge-small MIT; nomic, jina-reranker-v1-tiny and bge-reranker-v2-m3 Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import data_dir


@dataclass(frozen=True)
class ModelSpec:
    key: str
    file: str
    kind: Literal["embed", "rerank"]
    query_prefix: str = ""  # text put before a question / a passage, as the model card asks
    doc_prefix: str = ""
    chunk_chars: int = 1400  # an embedder sees a passage of at most this many characters (bge-small reads 512 tokens)
    doc_chars: int = 3000  # a reranker sees at most this many characters of a session

    def path(self) -> Path:
        return data_dir() / "models" / self.file


MODELS: dict[str, ModelSpec] = {
    "bge-small": ModelSpec("bge-small", "bge-small-en-v1.5-q8_0.gguf", "embed", query_prefix="Represent this sentence for searching relevant passages: ", chunk_chars=900),
    "nomic": ModelSpec("nomic", "nomic-embed-text-v1.5.Q8_0.gguf", "embed", query_prefix="search_query: ", doc_prefix="search_document: ", chunk_chars=3000),
    "jina-tiny": ModelSpec("jina-tiny", "jina-reranker-v1-tiny-en-Q8_0.gguf", "rerank"),
    "bge-reranker": ModelSpec("bge-reranker", "bge-reranker-v2-m3-Q4_K_M.gguf", "rerank"),
}
