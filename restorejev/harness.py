"""Local RestoreJev harness. The trusted server owns the model and all executors."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import socket
import socketserver
import tempfile

from PIL import Image

from .actions import GOAL_TEXT, POOL_23

CPU = ("bright_gamma", "bright_shift", "bright_clahe")
DEFAULT_SOCKET = Path.home() / ".cache/restorejev/server.sock"


def brighten(image, action):
    import cv2
    import numpy as np
    h, s, v = cv2.split(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV))
    if action == "bright_gamma":
        v = (cv2.pow(v / 255., 1 / 1.5) * 255).clip(0, 255).round().astype("uint8")
    elif action == "bright_shift":
        v = (v.astype("uint16") + 40).clip(0, 255).astype("uint8")
    elif action == "bright_clahe":
        v = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(v)
    else:
        raise ValueError(action)
    return Image.fromarray(cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2RGB))


def configured_tools(factory=None):
    import importlib.util
    cpu_ready = all(importlib.util.find_spec(m) for m in ("cv2", "numpy"))
    tools = {op: (lambda im, op=op: brighten(im, op)) for op in CPU} if cpu_ready else {}
    if factory:
        module, function = factory.split(":", 1)
        extra = getattr(importlib.import_module(module), function)()
        if set(extra) - set(POOL_23) or not all(map(callable, extra.values())):
            raise ValueError("Backend must map known tool IDs to callables")
        tools.update(extra)
    return tools


class Engine:
    def __init__(self, root, router, tools):
        self.root = Path(root).resolve(strict=True)
        self.router = router
        self.tools = tools

    def path(self, value):
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Path outside workspace")
        return path

    def apply(self, image, action):
        if action not in self.tools:
            raise ValueError(f"Tool unavailable: {action}")
        result = self.tools[action](image)
        if not isinstance(result, Image.Image) or result.size != image.size:
            raise ValueError(f"{action} must return a PIL image of the same size")
        return result.convert("RGB")

    def request(self, req):
        op = req["op"]
        if op == "status":
            return dict(model_loaded=self.router is not None, tools=sorted(self.tools),
                        missing=sorted(set(POOL_23) - self.tools.keys()))
        if op not in ("apply", "decide", "restore"):
            raise ValueError("Unknown operation")
        if op != "apply" and self.router is None:
            raise ValueError("Server started without a decision checkpoint")
        with Image.open(self.path(req["image"])) as im:
            cur = im.convert("RGB")
        goal = req.get("goal", "balanced")
        if goal not in GOAL_TEXT:
            raise ValueError("Unknown goal")
        if op == "decide":
            return asdict(self.router.select_action(cur, goal=goal))
        dst = self.path(req["output"])
        if dst.suffix.lower() != ".png" or dst.exists():
            raise ValueError("Choose a new PNG path")
        if op == "apply":
            result = self.apply(cur, req["tool"])
            info = dict(tool=req["tool"])
        else:
            if set(POOL_23) - self.tools.keys():
                raise ValueError("Incomplete toolbox. Run status to list missing tools.")
            result, trace = self.router.restore(cur, self.apply, goal=goal, max_steps=6, eta=0.0)
            info = dict(goal=goal, steps=[asdict(step) for step in trace],
                        termination="stop" if trace[-1].action == "stop" else "limit")
        dst.parent.mkdir(exist_ok=True, parents=True)
        # Never overwrite the input or an existing result, even on a race.
        with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
            result.save(tmp, format="PNG")
            tmp.flush()
            os.link(tmp.name, dst)
        return dict(output=str(dst.relative_to(self.root)), **info)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(30)
        try:
            line = self.rfile.readline(65537)
            if not line.endswith(b"\n") or len(line) > 65536:
                raise ValueError("Invalid request size")
            result = self.server.engine.request(json.loads(line))
            reply = dict(ok=True, result=result)
        except Exception as exc:
            reply = dict(ok=False, error=str(exc))
        self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")


def serve(path, engine):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private socket directory (mode 0700)")
    with socketserver.UnixStreamServer(str(path), Handler) as server:
        try:
            server.engine = engine
            print(json.dumps(engine.request({"op": "status"})), flush=True)
            server.serve_forever()
        finally:
            path.unlink(missing_ok=True)


def rpc(path, req):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(7500 if req.get("op") == "restore" else 1250)
        sock.connect(str(path))
        sock.sendall(json.dumps(req).encode() + b"\n")
        with sock.makefile("rb") as f:
            return json.loads(f.readline(1024 * 1024))


def main():
    parser = argparse.ArgumentParser(prog="restorejev")
    parser.add_argument("--socket", type=Path, default=Path(os.getenv("RJ_SOCKET", str(DEFAULT_SOCKET))))
    subs = parser.add_subparsers(dest="op", required=True)
    server = subs.add_parser("serve")
    server.add_argument("--workspace", type=Path, required=True)
    server.add_argument("--checkpoint")
    server.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    server.add_argument("--backend", help="Trusted Python module:factory for additional tools")
    subs.add_parser("status")
    for op in ("decide", "restore", "apply"):
        sub = subs.add_parser(op)
        sub.add_argument("image")
        if op != "decide":
            sub.add_argument("output")
        if op == "apply":
            sub.add_argument("--tool", choices=POOL_23, required=True)
        else:
            sub.add_argument("--goal", choices=GOAL_TEXT, default="balanced")
    args = vars(parser.parse_args())
    path = args.pop("socket")
    if args["op"] == "serve":
        router = None
        if args["checkpoint"]:
            from .router import RestoreJevRouter
            router = RestoreJevRouter(checkpoint=args["checkpoint"], base_model=args["base_model"])
        try:
            serve(path, Engine(args["workspace"], router, configured_tools(args["backend"])))
        except KeyboardInterrupt:
            pass
    else:
        try:
            reply = rpc(path, args)
        except OSError as exc:
            print(json.dumps(dict(ok=False, error=f"Server connection failed at {path}: {exc}")))
            raise SystemExit(1) from None
        print(json.dumps(reply, allow_nan=False))
        if not reply["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
