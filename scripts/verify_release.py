#!/usr/bin/env python3
"""Check local RestoreJev files against the release manifests without loading any models."""

import argparse
import hashlib
from pathlib import Path
import re
import sys

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if (not re.fullmatch("[a-f0-9]{64}", digest) or not name or
                name in entries or Path(name).is_absolute() or ".." in Path(name).parts):
            raise ValueError(f"Invalid manifest record in {path.name}")
        entries[name] = digest
    if not entries:
        raise ValueError(f"Empty manifest {path.name}")
    return entries


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(root, checksums):
    errors = []
    for name, expected in checksums.items():
        path = root / name
        if not path.is_file():
            errors.append(f"Missing file: {name}")
            continue
        try:
            if sha256(path) != expected:
                errors.append(f"SHA-256 mismatch: {name}")
        except OSError as exc:
            errors.append(f"Cannot read {name}: {exc.strerror}")
    return errors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--adapter", type=Path, help="Local adapter and scoring head directory")
    cli.add_argument("--toolbox", type=Path, help="4KAgent pretrained_ckpts directory")
    args = cli.parse_args()
    if args.adapter is None and args.toolbox is None:
        cli.error("Pass --adapter, --toolbox, or both")
    failed = False
    for name, root in vars(args).items():
        if root is None:
            continue
        expected = manifest(CONFIGS / f"{name}.sha256")
        errors = verify(root, expected)
        for error in errors:
            print(error, file=sys.stderr)
        print(f"{name}: {len(expected) - len(errors)}/{len(expected)} files verified")
        failed |= bool(errors)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
