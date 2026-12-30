"""Private, process-isolated neural tool pool. Workers share no TCP listener."""
from __future__ import annotations

import atexit
from collections import OrderedDict
from functools import partial
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile

from PIL import Image

WORKER = Path(__file__).with_name("neural_worker.py")


class Worker:
    def __init__(self, spec):
        self.name = spec["id"]
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", BASICSR_JIT="False",
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
            env.pop(key, None)
        self.proc = subprocess.Popen([spec["python"], "-I", "-B", str(WORKER)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", env=env)
        try:
            self.request(spec)
        except BaseException:
            self.close()
            raise

    def request(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], 600)[0]:
            raise TimeoutError(f"Timeout running {self.name}")
        line = self.proc.stdout.readline(65536)
        if not line:
            raise RuntimeError(f"{self.name} exited early. See the server log.")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f'{self.name}: {reply.get("error")}')

    def apply(self, image):
        with tempfile.TemporaryDirectory(prefix="restorejev-") as d:
            src, dst = Path(d)/"input.png", Path(d)/"result.png"
            image.save(src)
            self.request({"input": str(src), "output": str(dst)})
            with Image.open(dst) as out:
                if out.size != image.size:
                    raise ValueError(f"{self.name} changed resolution")
                return out.convert("RGB")

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


class ToolPool:
    """The harness serializes requests. Eviction frees a worker's CUDA context."""
    def __init__(self, specs, keep=1):
        if not 1 <= keep <= 20:
            raise ValueError("Set RJ_KEEP between 1 and 20")
        self.specs = specs
        self.keep = keep
        self.running = OrderedDict()

    def get(self, name):
        if name in self.running:
            self.running.move_to_end(name)
        else:
            if len(self.running) >= self.keep:
                self.running.popitem(last=False)[1].close()
            self.running[name] = Worker(self.specs[name])
        return self.running[name]

    def apply(self, name, image):
        try:
            return self.get(name).apply(image)
        except BaseException:
            if name in self.running:
                self.running.pop(name).close()
            raise

    def close(self):
        while self.running:
            self.running.popitem()[1].close()


def load_tools():
    config = Path(os.environ["RJ_CONFIG"])
    specs = json.loads(config.read_text())
    pool = ToolPool(specs, int(os.environ.get("RJ_KEEP", "1")))
    atexit.register(pool.close)
    if os.environ.get("RJ_PRELOAD") == "1":
        if pool.keep < len(specs):
            raise ValueError("RJ_PRELOAD=1 requires enough RJ_KEEP slots for every neural tool")
        for name in specs:
            pool.get(name)
    return {name: partial(pool.apply, name) for name in specs}
