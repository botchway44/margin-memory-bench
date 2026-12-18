"""A CPU-only llama-server for one embedding or reranking model, and a small client for it. Standard library only.

The server is started on a free port (never 8123, 8124, 6026 or 8888, which belong to Margin) and stopped by the PID this module started, never by name.
"""

from __future__ import annotations

import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import TracebackType
from typing import Self

from .models import ModelSpec

RESERVED_PORTS = frozenset({8123, 8124, 6026, 8888})


class LlamaError(RuntimeError):
    pass


def free_port() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in RESERVED_PORTS:
            return port


class Client:
    """Talks to an OpenAI-style embeddings / rerank endpoint. `requests` counts the calls, so a test can prove the cache saved one."""

    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.requests = 0

    def _post(self, path: str, body: dict[str, object]) -> object:
        request = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        self.requests += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data: object = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise LlamaError(f"{path} answered {error.code}: {error.read()[:400].decode(errors='replace')}") from error
        return data

    def embed(self, texts: list[str]) -> list[list[float]]:
        reply = self._post("/v1/embeddings", {"input": texts})
        rows = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise LlamaError("the embeddings reply does not hold one row per text")
        out: dict[int, list[float]] = {}
        for row in rows:
            vector = row.get("embedding") if isinstance(row, dict) else None
            index = row.get("index") if isinstance(row, dict) else None
            if not isinstance(vector, list) or not isinstance(index, int):
                raise LlamaError("an embeddings row has no index or vector")
            out[index] = [float(x) for x in vector if isinstance(x, (int, float))]
        return [out[i] for i in range(len(texts))]

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the order given (higher is better)."""
        reply = self._post("/v1/rerank", {"query": query, "documents": documents})
        rows = reply.get("results") if isinstance(reply, dict) else None
        if not isinstance(rows, list) or len(rows) != len(documents):
            raise LlamaError("the rerank reply does not hold one result per document")
        scores: dict[int, float] = {}
        for row in rows:
            index = row.get("index") if isinstance(row, dict) else None
            score = row.get("relevance_score") if isinstance(row, dict) else None
            if not isinstance(index, int) or not isinstance(score, (int, float)):
                raise LlamaError("a rerank result has no index or score")
            scores[index] = float(score)
        return [scores[i] for i in range(len(documents))]


class LlamaServer:
    """`with LlamaServer(spec) as server: server.client.embed([...])`. CPU only (-ngl 0); the process is ours and is stopped on exit."""

    def __init__(self, spec: ModelSpec, threads: int = 4, binary: str = "llama-server", ready_seconds: float = 180.0) -> None:
        self.spec, self.threads, self.binary, self.ready_seconds = spec, threads, binary, ready_seconds
        self.port = free_port()
        self.client = Client(f"http://127.0.0.1:{self.port}")
        self._process: subprocess.Popen[bytes] | None = None
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 (kept open for the whole life of the child process, closed with the object)

    def command(self) -> list[str]:
        mode = ["--embedding"] if self.spec.kind == "embed" else ["--reranking"]
        return [self.binary, "-m", str(self.spec.path()), *mode, "-ngl", "0", "-t", str(self.threads), "-c", "8192", "-b", "4096", "-ub", "4096",
                "--host", "127.0.0.1", "--port", str(self.port), "--no-webui"]

    def __enter__(self) -> Self:
        if not Path(self.spec.path()).is_file():
            raise LlamaError(f"model file missing: {self.spec.path()}")
        self._process = subprocess.Popen(self.command(), stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.ready_seconds
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise LlamaError(f"llama-server exited early: {self.tail()}")
            try:
                with urllib.request.urlopen(self.client.base_url + "/health", timeout=2) as response:
                    if response.status == 200:
                        return self
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise LlamaError(f"llama-server was not ready in {self.ready_seconds} s: {self.tail()}")

    def tail(self) -> str:
        self._log.seek(0)
        return self._log.read()[-600:].decode(errors="replace")

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self.stop()
