"""Prepare a checked local worker configuration and exercise real image inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from verify_release import CONFIGS, manifest, verify

# Paths within the upstream 4KAgent revision.
FAMILIES = {
    "defocus_deblurring": ("DRBNet", "Restormer", "LaKDNet"),
    "dehazing": ("X-Restormer", "DehazeFormer", "RIDCP_dehazing"),
    "denoising": ("SwinIR", "MPRNet"),
    "jpeg_compression_artifact_removal": ("FBCNN",),
    "super_resolution": ("HAT", "OSEDiff", "PiSA-SR"),
}
SOURCES = {family: f"executor/{task}/tools/{family}" for task, families in FAMILIES.items()
           for family in families}
ENTRYPOINTS = {
    "DRBNet": "models/DRBNet.py", "Restormer": "basicsr/models/archs/restormer_arch.py",
    "LaKDNet": "models/LaKDNet.py", "X-Restormer": "xrestormer/archs/xrestormer_arch.py",
    "DehazeFormer": "models/dehazeformer.py", "RIDCP_dehazing": "basicsr/archs/dehaze_vq_weight_arch.py",
    "SwinIR": "models/network_swinir.py", "MPRNet": "Deraining/MPRNet.py",
    "FBCNN": "models/network_fbcnn.py", "HAT": "hat/archs/hat_arch.py",
    "OSEDiff": "infer_osediff_4kagent.py", "PiSA-SR": "pisasr.py",
}


def make_specs(env, mode):
    import yaml
    weights, source = Path(env["RJ_WEIGHTS"]), Path(env["RJ_4K"])
    config = yaml.safe_load((CONFIGS / "toolbox_23.yaml").read_text())
    files = manifest(CONFIGS / "toolbox.sha256")
    specs, needed = {}, {}
    for group in config["categories"].values():
        for item in group:
            if item["id"].startswith("bright_"):
                continue
            family = item["checkpoint"].split("/")[0]
            diffusion = family in ("OSEDiff", "PiSA-SR")
            if diffusion and mode != "all":
                continue
            root = source / SOURCES[family]
            spec = {"id": item["id"], "source": str(root), "device": env["RJ_DEVICE"],
                    "python": env["RJ_DIFF_PY" if diffusion else "RJ_TOOL_PY"]}
            for key in ("checkpoint", "auxiliary"):
                if key in item:
                    needed[item[key]] = files[item[key]]
                    spec[key] = str(weights / item[key])
            if diffusion:
                spec.update(sd=env["RJ_SD"], bert=env["RJ_BERT"], pisa=env["RJ_PISA"])
            specs[item["id"]] = spec
    if len(specs) != (20 if mode == "all" else 18) or len(needed) != (22 if mode == "all" else 19):
        raise RuntimeError("Inconsistent toolbox metadata")
    return specs, needed


def check_files(env, mode, specs, needed):
    errors = verify(Path(env["RJ_WEIGHTS"]), needed)
    for spec in specs.values():
        src = Path(spec["source"])
        for path in (src / ENTRYPOINTS[src.name], Path(spec["python"])):
            if not path.is_file():
                errors.append(f"Missing file: {path}")
    if mode == "all":
        paths = [Path(env["RJ_PISA"]) / "src/my_utils/vaehook.py", Path(env["RJ_BERT"]) / "vocab.txt"]
        sd = Path(env["RJ_SD"])
        paths.extend(sd / f for f in ("tokenizer/vocab.json","tokenizer/merges.txt","scheduler/scheduler_config.json"))
        for module in ("unet","vae","text_encoder"):
            paths.append(sd / module / "config.json")
            if not any((sd/module).glob("*.safetensors")) and not any((sd/module).glob("*.bin")):
                errors.append(f"Missing SD weights: {sd/module}")
        for path in paths:
            if not path.is_file():
                errors.append(f"Missing file: {path}")
    if errors:
        raise SystemExit("\n".join(dict.fromkeys(errors)))


def smoke(specs):
    from PIL import Image
    from restorejev.toolbox import ToolPool
    image = Image.frombytes("RGB", (128, 128), bytes((i * 111 + i//42 * 7) % 255 for i in range(3*128*128)))
    pool = ToolPool(specs)
    failures = []
    try:
        for name in specs:
            try:
                result = pool.apply(name, image)
                if result.size != image.size or result.mode != "RGB":
                    raise ValueError("Invalid output")
                print(f"PASS {name}", flush=True)
            except Exception as exc:
                failures.append(name)
                print(f"FAIL {name} {exc}", file=sys.stderr)
    finally:
        pool.close()
    if failures:
        raise SystemExit("Failed executors: " + ", ".join(failures))


if __name__ == "__main__":
    mode = sys.argv[1]
    specs, needed = make_specs(os.environ, mode)
    check_files(os.environ, mode, specs, needed)
    config = Path(os.environ["RJ_CONFIG"])
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(specs, indent=2))
    print(f"Verified {len(needed)} neural weight files. Configured {len(specs)} neural executors.")
    if "--smoke" in sys.argv:
        smoke(specs)
