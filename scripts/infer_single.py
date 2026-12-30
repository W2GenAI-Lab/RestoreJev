#!/usr/bin/env python3
"""Run a single-pass RestoreJev typed decision on an image and inspect action probabilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score all 23 restoration tools and STOP in one forward pass."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input degraded image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Hugging Face repo ID or local LoRA checkpoint directory.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3.5-9B",
        help="Base Qwen3.5-9B model ID or local path.",
    )
    parser.add_argument(
        "--goal",
        type=str,
        default="fidelity",
        choices=("fidelity", "balanced", "perceptual"),
        help="Restoration objective token.",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.0,
        help="Training-free margin gating threshold (stop if max p(tool) - p(STOP) < eta, default 0).",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Target torch device.")
    parser.add_argument("--top-k", type=int, default=8, help="Number of top actions to print.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Input image not found: {args.image}")
    if args.json_out and args.json_out.exists():
        raise SystemExit(f"Choose a new JSON file: {args.json_out}")
    if not 0.0 <= args.eta <= 1.0 or not 1 <= args.top_k <= 24:
        raise SystemExit("Expected --eta in [0, 1] and --top-k in [1, 24]")
    from restorejev import RestoreJevRouter
    router = RestoreJevRouter(
        checkpoint=args.checkpoint,
        base_model=args.base_model,
        device=args.device,
    )
    res = router.select_action(args.image, goal=args.goal, eta=args.eta)

    print(f"\nImage      : {args.image}")
    print(f"Goal       : {args.goal}")
    print(f"Chosen     : {res.action}  (gated_to_stop={res.gated_to_stop}, eta={args.eta})")
    print(f"Margin     : p({res.best_tool})={res.p_best_tool:.4f} - p(stop)={res.p_stop:.4f} = {res.margin:+.4f}")
    print(f"Latency    : {res.latency_seconds * 1000:.1f} ms (1 forward pass)\n")
    print(f"Top-{args.top_k} actions:")
    for rank, (act, prob) in enumerate(res.top_k(args.top_k), start=1):
        bar = "#" * int(round(prob * 40))
        print(f"  {rank:2d}. {act:<20s}  {prob:.4f}  {bar}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "image": str(args.image),
            "goal": args.goal,
            "eta": args.eta,
            "chosen": res.action,
            "best_tool": res.best_tool,
            "p_best_tool": res.p_best_tool,
            "p_stop": res.p_stop,
            "margin": res.margin,
            "gated_to_stop": res.gated_to_stop,
            "latency_seconds": res.latency_seconds,
            "probs": res.probs,
        }
        with args.json_out.open("x", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
