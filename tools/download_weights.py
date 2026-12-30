"""Download RestoreJev and the upstream weights used for restoration."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=os.environ.get("RJ_WEIGHT_DIR", "weights"),
                        help="Model directory (default: weights)")
    parser.add_argument("--dry-run", action="store_true", help="List sources and paths without downloading")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--adapter-only", action="store_true", help="Download only RestoreJev")
    subset.add_argument("--core", action="store_true", help="Download the 18 non-diffusion neural tools")
    args = parser.parse_args()
    os.environ["RJ_WEIGHT_DIR"] = str(args.dest.expanduser().resolve())
    script = Path(__file__).resolve().parents[1] / "scripts/deploy.py"
    cmd = [sys.executable, "-B", str(script), "plan" if args.dry_run else "weights"]
    if args.core:
        cmd.append("--core")
    if args.adapter_only:
        cmd.append("--adapter-only")
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
