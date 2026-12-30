# Fine-tune on your own restoration examples

Start with the [installation and model download](../README.md#quick-start).
The training scripts accept pre-scored restoration trees in JSON Lines format.
For inference with the released checkpoint, use the [quick start](../README.md#quick-start).

## Input format

Supply one independent tree per line. Node IDs are local to that tree.

- `edges` maps each node ID to its available tools and their child nodes.
- `scores[goal]` gives a normalized score for each node, including leaves.
- `image_paths` maps node IDs to image files.
- `supervised_nodes[goal]` lists the nodes to include for that goal.

Check the [sample input](../tests/tree.jsonl) and [expected labels](../tests/expected.jsonl).
Run this example from the repository root to inspect the label format.

```bash
source .venv/bin/activate
python scripts/build_factored_labels.py --trees-jsonl tests/tree.jsonl --goals fidelity --out-jsonl example.jsonl
```

## Train an adapter

Prepare `train.trees.jsonl` and `val.trees.jsonl` with image paths and scores
for all three goals. Choose a fresh output directory and set `NPROC` to the
number of devices you want to use.

```bash
source .venv/bin/activate
export BASE_MODEL="$PWD/weights/qwen"
export RESTOREJEV_DATA_DIR="$PWD/data/restorejev"
for split in train val; do
  python scripts/build_factored_labels.py --trees-jsonl "$split.trees.jsonl" --out-jsonl "$RESTOREJEV_DATA_DIR/$split.jsonl"
done
NPROC=1 OUTPUT_DIR="$PWD/checkpoints/my-adapter" bash scripts/train_lora.sh
```
