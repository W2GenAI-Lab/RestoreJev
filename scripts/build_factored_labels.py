#!/usr/bin/env python3
"""Reference labels for pre-scored trees with pre-filtered valid edges.

Use one JSON record per independent tree. Node IDs are local to each record.
See docs/training.md for the input format and a runnable example.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Mapping

from restorejev.actions import (
    ACTION_SPACE_24,
    QUESTION,
    TOOL_DESC,
    factored_target_distribution,
    state_text,
)


def backup_tree_values(
    node_scores: Mapping[str, float],
    edges: Mapping[str, Mapping[str, str]],
    step_cost: float = 0.01,
) -> Dict[str, Dict[str, float]]:
    """Compute backed-up Q(s, a) for every expanded node `s` and every action `a` + STOP."""
    if step_cost < 0:
        raise ValueError("Negative step cost")
    active = set()
    memo_v: Dict[str, float] = {}

    def value(nid: str) -> float:
        if nid in memo_v:
            return memo_v[nid]
        base = float(node_scores[nid])
        children = edges.get(nid)
        if not children:
            memo_v[nid] = base
            return base
        if nid in active:
            raise ValueError(f"Cycle at {nid}")
        active.add(nid)
        best_child = max(value(cid) - step_cost for cid in children.values())
        active.remove(nid)
        memo_v[nid] = max(base, best_child)
        return memo_v[nid]

    q_table: Dict[str, Dict[str, float]] = {}
    for nid, children in edges.items():
        if not children:
            continue
        if set(children) - set(ACTION_SPACE_24[:-1]):
            raise ValueError(f"Unknown action or STOP edge at {nid}")
        q_row = {"stop": float(node_scores[nid])}
        for tool, cid in children.items():
            q_row[tool] = value(cid) - step_cost
        q_table[nid] = q_row
    return q_table


def build_samples(
    tree_records: List[Dict],
    goal: str,
    step_cost: float = 0.01,
    tau_group: float = 0.03,
    tau_tool: float = 0.03,
    shuffle_options: bool = True,
    seed: int = 42,
) -> List[Dict]:
    """Convert a list of scored trees into ms-swift decision JSONL rows."""
    rng = random.Random(seed)
    samples: List[Dict] = []

    delta = {"fidelity": 0.05, "balanced": 0.08, "perceptual": 0.15}[goal]
    for tree in tree_records:
        q_table = backup_tree_values(tree["scores"][goal], tree["edges"], step_cost=step_cost)
        for nid, q_row in q_table.items():
            if nid not in tree["supervised_nodes"][goal]:
                continue
            # Local threshold never feeds into an ancestor's value backup.
            q_row["stop"] += delta
            actions = list(ACTION_SPACE_24)
            if shuffle_options:
                rng.shuffle(actions)
            gold = factored_target_distribution(
                q_row, actions=actions, tau_group=tau_group, tau_tool=tau_tool
            )
            samples.append(
                {
                    "images": [tree["image_paths"][nid]],
                    "state": state_text(goal),
                    "questions": [
                        {
                            "kind": "choice",
                            "question": QUESTION,
                            "options": [TOOL_DESC[a] for a in actions],
                            "gold": gold,
                        }
                    ],
                    "meta": {
                        "nid": nid,
                        "goal": goal,
                        "actions": actions,
                        "p_stop": gold[actions.index("stop")] if "stop" in actions else 0.0,
                    },
                }
            )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build factored lookahead JEV labels from scored trees.")
    parser.add_argument("--trees-jsonl", type=Path, required=True, help="Input scored trees JSONL.")
    parser.add_argument("--out-jsonl", type=Path, required=True, help="Output ms-swift decision JSONL.")
    parser.add_argument("--goals", nargs="+", default=["fidelity", "balanced", "perceptual"])
    parser.add_argument("--step-cost", type=float, default=0.01)
    parser.add_argument("--tau-group", type=float, default=0.03)
    parser.add_argument("--tau-tool", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    count = 0
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.trees_jsonl.open() as trees, args.out_jsonl.open("x") as fh:
        for index, line in enumerate(trees):
            if not line.strip():
                continue
            tree = json.loads(line)
            for goal in args.goals:
                for sample in build_samples([tree], goal, args.step_cost, args.tau_group,
                                            args.tau_tool, seed=args.seed + index):
                    print(json.dumps(sample, ensure_ascii=False, allow_nan=False), file=fh)
                    count += 1
    print(f"Wrote {count} samples")


if __name__ == "__main__":
    main()
