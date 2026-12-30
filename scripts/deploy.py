"""Install dependencies, fetch weights, or run the optional local server."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from fetch_tools import ADAPTER_REPO, ARCHIVE_REPO, SNAPSHOTS
from tool_config import SOURCES
from verify_release import CONFIGS, manifest, verify

ROOT = Path(__file__).resolve().parents[1]
SOURCES_GIT = {
    "4K": ("taco-group/4KAgent", "04179ffed12c1db64890a48ac6d51ae4abeaee37"),
    "PISA": ("csslc/PiSA-SR", "9c76e12e261d1980148738a0cff41e5e27d18c9f"),
    "SWIFT": ("modelscope/ms-swift", "680df5c670d7e8add906ac49381d603869410612"),
}


def run(*cmd, **kwargs):
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def checkout(key, target):
    repo, revision = SOURCES_GIT[key]
    if os.environ.get("RJ_LOCAL_" + key):
        if not target.is_dir():
            raise SystemExit(f"Missing local {key} directory: {target}")
        return
    if target.exists():
        rev = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        if rev != revision:
            raise SystemExit(f"Expected {revision} in {target}. Choose a fresh RJ_HOME.")
        return
    print(f"Fetching {repo} at {revision[:9]}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        dest = Path(work) / "checkout"
        run("git", "init", "--quiet", dest)
        git = ("git", "-C", dest)
        run(*git, "remote", "add", "origin", "https://github.com/" + repo + ".git")
        run(*git, "config", "remote.origin.promisor", "true")
        run(*git, "config", "remote.origin.partialclonefilter", "blob:none")
        run(*git, "fetch", "--depth=1", "--filter=blob:none", "origin", revision)
        if key != "SWIFT":
            paths = list(SOURCES.values()) if key == "4K" else ["src/my_utils"]
            run(*git, "sparse-checkout", "set", "--cone", *paths)
        run(*git, "checkout", "--quiet", "--detach", revision)
        if key == "SWIFT":
            run(*git, "apply", ROOT / "scripts/patches/ms-swift-680df5c.patch")
        dest.rename(target)


def environment(home, name, *requirements):
    python = home / name / "bin/python"
    uv = shutil.which("uv")
    if not python.is_file():
        if uv:
            run(uv, "venv", "--python", "3.11", home / name)
        else:
            interpreter = shutil.which("python3.11")
            if not interpreter:
                raise SystemExit("Install Python 3.11 with venv support or install uv.")
            run(interpreter, "-m", "venv", home / name)
    if not (home / name / "pyvenv.cfg").is_file():
        raise SystemExit(f"Expected a virtual environment at {home / name}")
    run(python, "-c", "import sys; sys.version_info[:2] == (3, 11) or sys.exit('Expected Python 3.11')")
    if uv:
        run(uv, "pip", "install", "--python", python, *requirements)
        run(uv, "pip", "check", "--python", python)
    else:
        run(python, "-m", "pip", "install", *requirements)
        run(python, "-m", "pip", "check")
    return python


def paths(home):
    runtime = home / ".runtime"
    weights = Path(os.environ.get("RJ_WEIGHT_DIR", ROOT / "weights")).expanduser().resolve()
    os.environ["RJ_WEIGHT_DIR"] = str(weights)
    defaults = {
        "4K": runtime/"4KAgent", "PISA": runtime/"PiSA-SR", "SWIFT": runtime/"swift",
        "WEIGHTS": weights/"pretrained_ckpts", "SD": weights/"sd21", "BERT": weights/"bert",
        "QWEN": weights/"qwen", "ADAPTER": weights/"RestoreJev-HF",
        "WORKSPACE": ROOT/"photos", "SOCKET": Path.home()/".cache/restorejev/server.sock",
    }
    for key, value in defaults.items():
        label = "RJ_" + key
        if os.environ.get(label):
            os.environ["RJ_LOCAL_" + key] = "1"
            value = Path(os.environ[label]).expanduser().resolve()
        os.environ[label] = str(value)
    os.environ["RJ_TOOL_PY"] = str(home / ".venv/bin/python")
    os.environ["RJ_DIFF_PY"] = str(home / ".venv-diffusion/bin/python")
    os.environ["RJ_HOME"] = str(home)
    os.environ["RJ_CONFIG"] = str(runtime/"workers.json")
    os.environ.setdefault("RJ_DEVICE", "cuda" if sys.platform == "linux" else "cpu")
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      GIT_TERMINAL_PROMPT="0", PYTHONDONTWRITEBYTECODE="1")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)


def downloader(home):
    # Weight prefetch needs neither the GPU stack nor a working CUDA driver.
    tool = Path(os.environ["RJ_TOOL_PY"])
    if tool.is_file() and subprocess.run(
            [tool, "-c", "import importlib.util, sys; sys.exit(importlib.util.find_spec('huggingface_hub') is None)"]
    ).returncode == 0:
        return tool
    return environment(home, ".venv", "huggingface-hub==1.33.0")


def ensure_adapter(home, allow_download):
    target = Path(os.environ["RJ_ADAPTER"])
    entries = manifest(CONFIGS / "adapter.sha256")
    if allow_download and not os.environ.get("RJ_LOCAL_ADAPTER") and any(
            not (target / name).is_file() for name in entries):
        run(downloader(home), "scripts/fetch_tools.py", "adapter")
    else:
        errors = verify(target, entries)
        if errors:
            raise SystemExit("\n".join(errors) + "\nCheck the local adapter or unset RJ_ADAPTER to use the default directory.")
    print(f"Verified RestoreJev adapter: {target}", flush=True)


def launch(python, mode):
    env = os.environ
    workspace = Path(env["RJ_WORKSPACE"])
    workspace.mkdir(parents=True, exist_ok=True)
    cmd = [str(python), "-m", "restorejev.harness", "--socket", env["RJ_SOCKET"],
           "serve", "--workspace", str(workspace)]
    if mode != "cpu":
        cmd += ["--backend", "restorejev.toolbox:load_tools"]
    if mode == "all":
        cmd += ["--checkpoint", env["RJ_ADAPTER"], "--base-model", env["RJ_QWEN"]]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HF="1")
    print(f"Workspace: {workspace}\nSocket: {env['RJ_SOCKET']}", flush=True)
    os.execv(str(python), cmd)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", nargs="?", default="up",
                     choices=["up","install","weights","doctor","serve","smoke","core","cpu","plan"])
    subset = cli.add_mutually_exclusive_group()
    subset.add_argument("--core", action="store_true", help="Omit the router and two CUDA diffusion tools")
    subset.add_argument("--adapter-only", action="store_true", help="Fetch just the adapter and scoring head with weights")
    cli.add_argument("--workspace", type=Path, help="Image input and output directory")
    cli.add_argument("--device", choices=["cpu","cuda"], help="Device for the core tools")
    args = cli.parse_args()
    if args.adapter_only and args.action not in ("weights", "plan"):
        cli.error("--adapter-only requires weights or plan")
    os.chdir(ROOT)
    if args.workspace:
        os.environ["RJ_WORKSPACE"] = str(args.workspace.resolve())
    home = Path(os.getenv("RJ_HOME", ROOT)).expanduser().resolve()
    paths(home)
    env = os.environ
    mode = "cpu" if args.action == "cpu" else "core" if args.action == "core" or args.core else "all"
    if args.device:
        env["RJ_DEVICE"] = args.device
    if args.action == "plan":
        if args.adapter_only:
            print(f"{ADAPTER_REPO} -> {env['RJ_ADAPTER']}")
            return
        print(f"Mode: {mode}\nPython: {env['RJ_TOOL_PY']}\nTool weights: {env['RJ_WEIGHTS']}")
        for key, (repo, revision) in SOURCES_GIT.items():
            if key == "4K" or mode == "all":
                print(f"{repo} @ {revision} -> {env['RJ_'+key]}")
        if mode == "all":
            print(f"{ADAPTER_REPO} -> {env['RJ_ADAPTER']}")
            for key, (repo, revision, _) in SNAPSHOTS.items():
                print(f"{repo} @ {revision} -> {env['RJ_'+key.upper()]}")
        print(f"{ARCHIVE_REPO} (19.2 GB) -> {env['RJ_WEIGHTS']}")
        return
    if args.action == "weights":
        if mode == "all":
            ensure_adapter(home, allow_download=True)
        if not args.adapter_only:
            run(downloader(home), "scripts/fetch_tools.py", mode)
            print(f"Tool weights ready: {env['RJ_WEIGHTS']}")
        return
    if mode == "all" and args.action != "install":
        if sys.platform != "linux" or env["RJ_DEVICE"] != "cuda":
            raise SystemExit("Full deployment needs Linux with NVIDIA CUDA. For CPU use bash scripts/deploy.sh core --device cpu.")
        ensure_adapter(home, allow_download=args.action == "up")
    install = args.action in ("install", "up", "core", "cpu")
    tool = Path(env["RJ_TOOL_PY"])
    if install:
        if mode == "cpu":
            launch(environment(home, ".venv", "-e", ".[cpu]"), "cpu")
        (home / ".runtime").mkdir(parents=True, exist_ok=True)
        if not env.get("RJ_LOCAL_4K") and not shutil.which("git"):
            raise SystemExit("Install Git or set RJ_4K to a local 4KAgent checkout.")
        checkout("4K", Path(env["RJ_4K"]))
        if mode == "all":
            for key in ("PISA", "SWIFT"):
                checkout(key, Path(env["RJ_" + key]))
            environment(home, ".venv", "-e", ".[cpu]", "-r", "requirements.txt", "-e", env["RJ_SWIFT"])
            environment(home, ".venv-diffusion", "-r", "scripts/requirements/diffusion.txt")
        else:
            environment(home, ".venv", "-e", ".", "-r", "scripts/requirements/tools.txt")
        if args.action == "install":
            print(f"Dependencies installed in {home}.")
            return
        run(tool, "scripts/fetch_tools.py", mode)
    if not tool.is_file():
        raise SystemExit("No installed runtime. Run bash scripts/deploy.sh install first.")
    if mode == "all":
        if not (Path(env["RJ_QWEN"])/"config.json").is_file():
            raise SystemExit("Run bash scripts/deploy.sh install and python3 -m tools.download_weights --dest weights first.")
        run(tool, "-c", "from restorejev.router import RestoreJevRouter")
    run(tool, "scripts/tool_config.py", mode, *(["--smoke"] if args.action == "smoke" else []))
    if args.action in ("doctor", "smoke"):
        print("Local checks complete.")
        return
    launch(tool, mode)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Setup failed with exit code {exc.returncode}. See the error above.") from None
