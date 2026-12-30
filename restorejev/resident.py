"""Optional client for an existing local RestoreJev file-pair worker registry."""
import json
import os
import pickle
from functools import partial
from multiprocessing.connection import Client
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .actions import POOL_23


def endpoint(value):
    host, port = value.rsplit(":", 1)
    if host != "127.0.0.1" or not 0 < int(port) < 65536:
        raise ValueError("Expected a 127.0.0.1:port worker on the same host")
    return (host, int(port))


def apply(image, *, addr, key):
    # Research workers accept lists of (input path, output path) pairs. Only
    # accept an exact single-success response. Never unpickle a response.
    with TemporaryDirectory(prefix="restorejev-") as folder:
        src, dst = Path(folder) / "src.png", Path(folder) / "dst.png"
        image.save(src)
        with Client(addr, authkey=key) as conn:
            conn.send([(str(src), str(dst))])
            if not conn.poll(600):
                raise TimeoutError(f"Worker timeout on port {addr[1]}")
            result = conn.recv_bytes(256)
        if result not in {pickle.dumps([True], protocol=i) for i in range(pickle.HIGHEST_PROTOCOL+1)}:
            raise RuntimeError("Worker returned failure or an unknown response")
        if not dst.is_file() or dst.is_symlink():
            raise RuntimeError("Worker output missing or invalid")
        with Image.open(dst) as out:
            return out.convert("RGB")


def load_tools():
    key = os.environ["RESTOREJEV_WORKER_KEY"].encode()
    if not key:
        raise ValueError("Set a shared worker key")
    registry = json.loads(Path(os.environ["TOOL_SERVERS"]).read_text())
    tools = {}
    for name in POOL_23:
        values = registry.get(name, [])
        if not isinstance(values, list):
            raise ValueError(f"Expected a list of worker addresses for {name}")
        if values:
            tools[name] = partial(apply, addr=endpoint(values[0]), key=key)
    return tools
