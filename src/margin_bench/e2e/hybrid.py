"""The hybrid arm's moving parts: a CPU embedding server (bge-small), and a proxy with the re-ranker in front of one throwaway store (plan section 3, slice S4).

    embedding = start_embedding(procs, work)            once per run: llama-server --embedding -ngl 0 on a free port, stopped by PID with the ProcessManager
    with Hybrid(store_url, embedding.dense) as hybrid:   one store: proxy + re-ranker; `hybrid.url` is what margin-cli gets as its store URL
        hybrid.index_store()                             after the feed: every chat's pages and messages embedded once
Re-ranking OFF (`rerank=False`) builds the proxy with no re-ranker: nothing is held, parsed or embedded, and `index_store` does nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from margin_bench.retrieval.arms_dense import Embedder
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import Client
from margin_bench.retrieval.models import MODELS

from .dense import CachedDense, Dense, DenseIndex
from .jsonx import get_str
from .procs import ProcessManager, pick_port, refuse_live_port, wait_http
from .provenance import llama_server_info
from .proxy import Proxy
from .rerank import HybridRewriter
from .servers import default_hash_cache, sha256_cached
from .storeread import StoreReader

MODEL = "bge-small"
FAKE_SHA = "fake-embedding-model"


@dataclass(frozen=True)
class Embedding:
    dense: Dense
    model: str
    sha256: str
    pid: int | None  # the llama-server process (None for a test's fake)
    url: str = ""  # its base URL: the hybrid-product arm hands it to the store as `--embedding-url`
    file: str = ""  # the model file's name (provenance)
    server_version: str = ""  # what `llama-server --version` printed


def embedding_argv(model_file: Path, port: int, threads: int = 4) -> list[str]:
    """The embedding server's command line: the CPU only (-ngl 0), loopback, a free port; the same settings as margin_bench.retrieval's LlamaServer."""
    return ["llama-server", "-m", str(model_file), "--embedding", "-ngl", "0", "-t", str(threads), "-c", "8192", "-b", "4096", "-ub", "4096",
            "--host", "127.0.0.1", "--port", str(port), "--no-webui"]


def start_embedding(procs: ProcessManager, work: Path, binary: str = "llama-server") -> Embedding:
    spec = MODELS[MODEL]
    model_file = spec.path()
    if not model_file.is_file():
        raise FileNotFoundError(f"the embedding model file is missing: {model_file}")
    port = pick_port()
    argv = embedding_argv(model_file, port)
    argv[0] = binary
    child = procs.start(f"embedding-{port}", argv)
    wait_http(f"http://127.0.0.1:{port}/health", 180, child.alive)
    cache = VectorCache(work / "vectors.sqlite")
    dense = CachedDense(Embedder(Client(f"http://127.0.0.1:{port}"), spec, cache))
    return Embedding(dense, spec.key, sha256_cached(model_file, default_hash_cache()), child.pid, f"http://127.0.0.1:{port}", model_file.name,
                     llama_server_info()["version"])


def port_of(url: str) -> int:
    port = urlsplit(url).port
    if port is None:
        raise ValueError(f"no port in {url!r}")
    return port


class Hybrid:
    def __init__(self, store_url: str, dense: Dense, rerank: bool = True) -> None:
        store_port = port_of(store_url)
        refuse_live_port(store_port, "hybrid store")
        self.rerank = rerank
        self.dense = dense
        self.reader = StoreReader(store_port)
        self.index = DenseIndex(dense, self.reader)
        self.rewriter = HybridRewriter(self.index, self.reader) if rerank else None
        self.proxy = Proxy(store_port, self.rewriter)

    @property
    def url(self) -> str:
        return self.proxy.url

    def index_store(self) -> int:
        """Embed the pages and messages of every chat in the store, each chat once. Returns how many chats were embedded now (0 with re-ranking off)."""
        if not self.rerank:
            return 0
        return sum(1 for row in self.reader.conversations() if self.index.index(get_str(row, "id")))

    def report(self) -> dict[str, object]:
        rewriter = self.rewriter
        return {"rerank": self.rerank, "indexed_chats": len(self.index.indexed), "late_documents": self.index.late,
                "replies_reranked": rewriter.rewritten if rewriter else 0, "replies_kept": rewriter.kept if rewriter else 0}

    def __enter__(self) -> Self:
        self.proxy.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.proxy.stop()
