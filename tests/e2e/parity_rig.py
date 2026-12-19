"""The parity test's rig: two real Margin stores on random loopback ports, seeded with the same chats, one fake embedding server for both.

    product store   `MARGIN_SEARCH=hybrid --embedding-url <fake>`: Margin's own fusion, no proxy (the `hybrid-product` arm)
    proxy store     `MARGIN_SEARCH=fts`, behind the benchmark's proxy with the re-ranker (`Hybrid`, the `hybrid` arm), which reads the store over HTTP and embeds through the same fake

The store is run from `$MARGIN_REPO/store/src` as it stands (read only: nothing is written there), with a throwaway data folder under a temp dir and HOME pointed at it. The fake embedding
server is the benchmark's `fake_llama` (hash vectors, `/v1/embeddings`) in a thread of this process. No model file is needed: `--embedding-url` is the store's own route for an
already running server (S4 `hybrid_args.py`: the file's sha256 is checked only for `--embedding-model`). Ports are never 8123, 8124, 6026 or 8888 (`pick_port`).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

from margin_bench import margin
from margin_bench.e2e.dense import CachedDense
from margin_bench.e2e.fake_llama import FakeLlama
from margin_bench.e2e.hybrid import Hybrid
from margin_bench.e2e.procs import ProcessManager, pick_port, wait_http
from margin_bench.e2e.product import IndexStatus, wait_indexed
from margin_bench.e2e.scripted import Script
from margin_bench.retrieval.arms_dense import Embedder
from margin_bench.retrieval.cache import VectorCache
from margin_bench.retrieval.llama import Client
from margin_bench.retrieval.models import MODELS

from .parity_data import Chat, Query, make_chats

ORIGIN = "http://app.local"
JSONH = {"content-type": "application/json"}


class RigError(RuntimeError):
    pass


def get_json(url: str) -> dict[str, object]:
    """GET as margin-cli's read tools do (`x-margin-access: read`); the body must be a JSON object."""
    request = urllib.request.Request(url, headers={"x-margin-access": "read"})
    with urllib.request.urlopen(request, timeout=60) as response:
        loaded: object = json.loads(response.read())
    if not isinstance(loaded, dict):
        raise RigError(f"{url} did not answer an object")
    return loaded


def target(query: Query) -> str:
    if query.route == "notebook":
        return "/api/notebook?" + urlencode({"conv": query.params["conv"], "what": "search", "q": query.params["q"]})
    return "/api/search/messages?" + urlencode(query.params)


class StoreProcess:
    def __init__(self, procs: ProcessManager, repo: Path, home: Path, name: str, mode: str, embedding_url: str | None) -> None:
        self.port = pick_port()
        self.url = f"http://127.0.0.1:{self.port}"
        data = home / "data"
        env = {k: v for k, v in os.environ.items() if not k.startswith("MARGIN_")}
        env.update({"HOME": str(home), "MARGIN_DATA_DIR": str(data), "MARGIN_SEARCH": mode, "MARGIN_BACKGROUND_JOBS": "off", "PYTHONPATH": str(repo / "store" / "src")})
        argv = [sys.executable, "-c", "from chatstore.server import main; main()", "--port", str(self.port), "--db", str(data / "chats.db"), "--no-sandbox", "--no-schedule",
                "--no-background-jobs", "--traces-url", "", "--prefs-file", str(data / "prefs.json"), "--allow-origin", ORIGIN, "--log-dir", str(data / "logs")]
        if embedding_url is not None:
            argv += ["--embedding-url", embedding_url]
        self.child = procs.start(name, argv, env=env)
        wait_http(self.url + "/api/conversations", 60, self.child.alive)
        self.token = self._token()

    def _token(self) -> str:
        request = urllib.request.Request(self.url + "/api/ui-token", headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"})
        with urllib.request.urlopen(request, timeout=30) as response:
            token: object = json.load(response)["token"]
        if not isinstance(token, str):
            raise RigError("no page token")
        return token

    def post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        headers = {**JSONH, "x-margin-ui": self.token, "Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"}
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                loaded: object = json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            raise RigError(f"POST {path} answered {error.code}: {error.read()[:200]!r}") from error
        if not isinstance(loaded, dict):
            raise RigError(f"POST {path} did not answer an object")
        return loaded

    def seed(self, chats: list[Chat]) -> None:
        """The chats as the app saves them: conversation rows and message rows (plus one tool result and one synthetic line the word index leaves out), then the notebook sync."""
        project = self.post("/api/workspaces/create", {"name": "second"}).get("id")  # chats of "w2" go into a project of their own; the others stay in the personal space
        for chat in sorted(chats, key=lambda c: c.turns[0].timestamp):  # saved in the order of the times, not of the names: the word search's order of equal hits (row order) then differs from the meaning search's (chat name)
            doc: dict[str, object] = {"id": chat.id, "name": chat.name, "lastModified": 1}
            if chat.workspace == "w2":
                doc["workspaceId"] = project
            self.post("/api/conversations/put", {"docs": [doc]})
            rows: list[dict[str, object]] = [{"id": t.id, "convId": chat.id, "role": t.role, "content": t.text, "timestamp": t.timestamp} for t in chat.turns]
            last = chat.turns[-1].timestamp
            rows.append({"id": f"tool-{chat.id}", "convId": chat.id, "role": "tool", "content": "tool output tires pasta Lisbon", "timestamp": last + 1})
            rows.append({"id": f"syn-{chat.id}", "convId": chat.id, "role": "user", "content": "synthetic tires pasta Lisbon", "timestamp": last + 2, "isSynthetic": True})
            self.post("/api/messages/put", {"docs": rows})
            self.post("/api/notebook/sync", {"conv": chat.id, "messages": [{"id": t.id, "role": t.role, "content": t.text, "timestamp": t.timestamp} for t in chat.turns]})


@dataclass
class Rig:
    chats: list[Chat]
    product_url: str
    proxy_url: str
    status: IndexStatus
    proxy_chats_indexed: int
    embedding_log: Path

    def product(self, query: Query) -> dict[str, object]:
        return get_json(self.product_url + target(query))

    def proxy(self, query: Query) -> dict[str, object]:
        return get_json(self.proxy_url + target(query))


@contextmanager
def rig(work: Path) -> Iterator[Rig]:
    repo = margin.margin_repo()
    chats = make_chats()
    log = work / "embedding-requests.jsonl"
    fake = FakeLlama(pick_port(), 4096, Script(), log)
    serving = threading.Thread(target=fake.http.serve_forever, daemon=True)
    serving.start()
    embedding_url = f"http://127.0.0.1:{fake.http.server_port}"
    hybrid: Hybrid | None = None
    try:
        with ProcessManager(work / "procs") as procs:
            for sub in ("product", "proxy"):
                (work / sub / "data").mkdir(parents=True)
            product = StoreProcess(procs, repo, work / "product", "store-product", "hybrid", embedding_url)
            plain = StoreProcess(procs, repo, work / "proxy", "store-proxy", "fts", None)
            product.seed(chats)
            plain.seed(chats)
            status = wait_indexed(product.url, timeout=180, poll=0.5)
            dense = CachedDense(Embedder(Client(embedding_url), MODELS["bge-small"], VectorCache(work / "proxy-vectors.sqlite")))
            hybrid = Hybrid(plain.url, dense)
            hybrid.proxy.start()
            indexed = hybrid.index_store()
            yield Rig(chats, product.url, hybrid.url, status, indexed, log)
    finally:
        if hybrid is not None:
            hybrid.proxy.stop()
        fake.http.shutdown()
        fake.http.server_close()
        serving.join(5)
