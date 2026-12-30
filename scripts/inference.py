"""Restore one image with local models and print the selected actions."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from deploy import ROOT, ensure_adapter, paths, run


def restore(image, output, goal):
    from restorejev.harness import Engine, configured_tools
    from restorejev.router import RestoreJevRouter

    tools = configured_tools("restorejev.toolbox:load_tools")
    router = RestoreJevRouter(checkpoint=os.environ["RJ_ADAPTER"], base_model=os.environ["RJ_QWEN"])
    workspace = Path(os.path.commonpath([image.parent, output.parent]))
    engine = Engine(workspace, router, tools)
    result = engine.request({"op": "restore", "image": str(image), "output": str(output), "goal": goal})
    result["output"] = str(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "assets/t0_s0.jpg")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/restored.png")
    parser.add_argument("--goal", choices=("fidelity", "balanced", "perceptual"), default="balanced")
    args = parser.parse_args()
    image = args.input.expanduser().resolve()
    output = args.output.expanduser().absolute()
    if not image.is_file():
        parser.error(f"Missing input: {image}")
    if output.suffix.lower() != ".png" or output.exists() or output.is_symlink():
        parser.error("Choose a new .png output path.")

    home = Path(os.getenv("RJ_HOME", ROOT)).expanduser().resolve()
    paths(home)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HF="1")
    if not all(Path(os.environ[key]).is_file() for key in ("RJ_TOOL_PY", "RJ_DIFF_PY")):
        raise SystemExit("Run bash scripts/deploy.sh install first.")
    if not (Path(os.environ["RJ_QWEN"]) / "config.json").is_file():
        raise SystemExit("Missing model files. Run python3 -m tools.download_weights --dest weights first.")
    ensure_adapter(home, allow_download=False)
    try:
        run(os.environ["RJ_TOOL_PY"], ROOT / "scripts/tool_config.py", "all")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    print(json.dumps(restore(image, output, args.goal), indent=2))


if __name__ == "__main__":
    main()
