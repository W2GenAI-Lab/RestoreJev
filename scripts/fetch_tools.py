"""Download pinned public assets, or verify already extracted research files."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from verify_release import CONFIGS, manifest, sha256, verify

ADAPTER_REPO = "W2GenAI/RestoreJev"
ARCHIVE = "4KAgent_toolbox_pretrained_ckpts.tar.gz"
ARCHIVE_HASH = "5caae37bbf06d2690d93974d80bfed42c55c4ad89aead5aa455420687b417c7e"
ARCHIVE_REPO = "YSZuo/4KAgent-Toolbox-Pretrained-Models"
ARCHIVE_REV = "296428714177474f40a841a1677a935b7ea3bc9c"
SNAPSHOTS = {
    "sd": ("sd2-community/stable-diffusion-2-1-base", "4e63672c03103b6c636b8fb4119ba982469b2955",
           ["model_index.json", "scheduler/*.json", "tokenizer/*", "text_encoder/config.json",
            "text_encoder/model.safetensors", "unet/config.json", "vae/config.json",
            "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"]),
    "bert": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
             ["config.json", "tokenizer_config.json", "vocab.txt", "tokenizer.json"]),
    "qwen": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
             ["*.json", "*.safetensors", "*.txt", "*.jinja"]),
}


def fetch_adapter(destination, entries):
    """Verify existing files first. Only publish complete, hash-checked downloads."""
    missing = {name for name in entries if not (destination / name).exists()}
    errors = verify(destination, {k: v for k, v in entries.items() if k not in missing})
    if errors:
        raise SystemExit("\n".join(errors))
    if not missing:
        return

    from huggingface_hub import hf_hub_download
    destination.mkdir(parents=True, exist_ok=True)
    # Check the small configuration files before the multi-GB adapter.
    for name in sorted(missing, key=lambda n: (n.endswith(".safetensors"), n)):
        print(f"Downloading {name} from {ADAPTER_REPO}", flush=True)
        with tempfile.TemporaryDirectory(dir=destination) as stage:
            try:
                source = hf_hub_download(repo_id=ADAPTER_REPO, filename=name, local_dir=stage,
                                         token=False)
            except OSError as exc:
                raise SystemExit(
                    f"Cannot fetch {name} from https://huggingface.co/{ADAPTER_REPO}. "
                    "Check public access or set RJ_ADAPTER to the local release directory."
                ) from exc
            if sha256(Path(source)) != entries[name]:
                raise SystemExit(f"SHA-256 mismatch for {name}. Check the code and model versions.")
            os.link(source, destination / name)


def extract_selected(archive, destination, entries):
    """Stream regular files only. Archive paths are never used as destinations."""
    paths = {key: destination / key for key in entries}
    wanted = {key for key in paths if not paths[key].is_file()}
    if not wanted:
        return
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            name = item.name.removeprefix("./").removeprefix("pretrained_ckpts/")
            if name not in wanted:
                continue
            if not item.isfile() or item.size > 6_000_000_000:
                raise ValueError(f"Invalid toolbox member {name}")
            dst = paths[name]
            if not dst.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Refusing path outside weight directory: {name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"Checking {name}", flush=True)
            with tar.extractfile(item) as inp, tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
                digest = hashlib.sha256()
                for block in iter(lambda: inp.read(4 * 1024 * 1024), b""):
                    tmp.write(block)
                    digest.update(block)
                if digest.hexdigest() != entries[name]:
                    raise ValueError(f"Wrong SHA-256 for {name}. No model was loaded.")
                tmp.flush()
                os.link(tmp.name, dst)
            wanted.remove(name)
            if not wanted:
                break
    if wanted:
        raise ValueError("Missing archive members: " + ", ".join(sorted(wanted)))


def fetch(home, mode):
    from huggingface_hub import hf_hub_download, snapshot_download
    weights = Path(os.environ["RJ_WEIGHTS"])
    entries = manifest(CONFIGS / "toolbox.sha256")
    if mode != "all":
        entries = {k:v for k,v in entries.items() if not k.startswith(("OSEDiff/", "PiSA-SR/"))}
    errors = verify(weights, entries)
    if errors:
        explicit = os.environ.get("RJ_ARCHIVE")
        if any(not e.startswith("Missing file: ") for e in errors) or (not explicit and os.environ.get("RJ_LOCAL_WEIGHTS")):
            raise SystemExit("\n".join(errors))
        if not explicit:
            home.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(home).free < 30_000_000_000:
                raise SystemExit("Allow at least 30 GB for the archive and extraction or set RJ_WEIGHTS.")
            print("Downloading the 4KAgent archive (19.2 GB). Only verified files will be extracted.", flush=True)
        archive = Path(explicit) if explicit else Path(hf_hub_download(
            repo_id=ARCHIVE_REPO, filename=ARCHIVE, revision=ARCHIVE_REV,
            cache_dir=str(home / "hf"), token=False))
        if sha256(archive) != ARCHIVE_HASH:
            raise SystemExit("Unexpected 4KAgent archive digest. Supply extracted files using RJ_WEIGHTS.")
        extract_selected(archive, weights, entries)
    if mode == "all":
        for key, (repo, revision, names) in SNAPSHOTS.items():
            path = Path(os.environ["RJ_" + key.upper()])
            if os.environ.get("RJ_LOCAL_" + key.upper()):
                if not path.is_dir():
                    raise SystemExit(f"Missing local directory: {path}")
                continue
            snapshot_download(repo_id=repo, revision=revision, allow_patterns=names,
                              local_dir=str(path), token=False)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "adapter":
        fetch_adapter(Path(os.environ["RJ_ADAPTER"]), manifest(CONFIGS / "adapter.sha256"))
    else:
        fetch(Path(os.environ["RJ_WEIGHT_DIR"]), sys.argv[1])
