# Training & Data Construction

This guide documents how RestoreJev constructs offline trajectory supervision, which scorers are used for training and evaluation, and how to fine-tune the Qwen3.5-9B LoRA policy.

## 1. Training Data & Offline Search

- **Source images** — ~10,000 clean [LSDIR](https://huggingface.co/ofsoundof/LSDIR) training images disjoint from MiO100.
- **Degradation synthesis** — Up to 4 degradations combined from AgenticIR's 8 degradation families (motion blur with centered kernels, defocus blur, haze with depth estimated by [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), rain, noise, JPEG compression, low light, low resolution), plus clean inputs to supervise immediate stopping.
- **Offline search trees** — All three goals share one search tree per input with at most **6 edits** per path. At each labeled node, all 23 tools are evaluated and distinct improving branches are expanded. Once a path applies `osediff_x1`, `pisasr_x1`, or `hat_gan_x1`, a further use of any of these three is valid only if neither LPIPS nor DISTS increases.

## 2. Offline Goal Scorers

Each explored image $x$ is scored against its clean reference $y$ using 6 metrics — four full-reference (**PSNR**, **SSIM**, **LPIPS**, **DISTS** via `pyiqa`) and two no-reference (**[Q-Align](https://github.com/Q-Future/Q-Align)**, **[UniPercept](https://github.com/TencentARC/UniPercept)**) — standardized with fixed search-pool statistics $(\mu_k, \sigma_k)$:

$$S_g(x) = \sum_k w_{g,k}\,\frac{m_k(x) - \mu_k}{\sigma_k}$$

| Metric | Direction | $\mu_k$ | $\sigma_k$ | Fidelity $w$ | Balanced $w$ | Perceptual $w$ |
| --- | :---: | ---: | ---: | :---: | :---: | :---: |
| **PSNR** | ↑ | 18.61 | 4.68 | `+1/2` | `+1/6` | `0` |
| **SSIM** | ↑ | 0.542 | 0.178 | `+1/2` | `+1/6` | `0` |
| **Q-Align** | ↑ | 2.57 | 0.79 | `0` | `+1/6` | `+1/4` |
| **UniPercept** | ↑ | 43.98 | 14.90 | `0` | `+1/6` | `+1/4` |
| **LPIPS** | ↓ | 0.539 | 0.204 | `0` | `-1/6` | `-1/4` |
| **DISTS** | ↓ | 0.297 | 0.092 | `0` | `-1/6` | `-1/4` |

> **Disjoint test-time evaluation scorers:** MiO100 evaluation uses the AgenticIR `pyiqa` scorer (RGB PSNR, YIQ SSIM, LPIPS) and `scikit-image` (BT.601 Y-channel PSNR/SSIM), plus three no-reference metrics **never used in training targets**: **MANIQA**, **CLIP-IQA**, and **MUSIQ**.

## 3. Lookahead Backup & Factored Soft Targets

For each goal $g$, `scripts/build_factored_labels.py` converts scored search trees into training labels:

1. **Leaf-to-root backup** — Every tool $a$ at node $n$ is valued by the best attainable score along its subtree minus step cost $c = 0.01$ per edit: $G_g(n, a) = Q_g(n, a) - S_g(x_n)$.
2. **Local stopping threshold** — `STOP` receives local gain $\delta_g \in \{0.05, 0.08, 0.15\}$ for `{fidelity, balanced, perceptual}` without feeding $\delta_g$ back into ancestors.
3. **Partial-expansion filter** — If both expanded ($E$) and unexpanded ($N$) tools exist at $n$, the `(node, goal)` pair is excluded from the loss when $\max_{a \in N} G_g(n,a) > \max\{\delta_g, \max_{a \in E} G_g(n,a)\} - 0.1$ (while still informing ancestors).
4. **Group-first soft targets** — Actions are partitioned into the 8 restoration tasks plus `{STOP}`. Each group competes via its best valid tool ($\tau = 0.03$), then distributes its probability across valid members inside the group ($\tau = 0.03$).

### Tree JSONL Schema

Supply one tree per line (see [tests/tree.jsonl](../tests/tree.jsonl) and [tests/expected.jsonl](../tests/expected.jsonl)):

- `edges` — `{node_id: {tool_id: child_node_id}}` for valid edges.
- `scores` — `{goal: {node_id: S_g(x)}}` for every node including leaves.
- `image_paths` — `{node_id: path/to/image.png}`.
- `supervised_nodes` — `{goal: [node_id, ...]}` after partial-expansion filtering.

Quick check on the bundled fixture:

```bash
source .venv/bin/activate
python scripts/build_factored_labels.py --trees-jsonl tests/tree.jsonl --goals fidelity --out-jsonl example.jsonl
```

## 4. LoRA Fine-Tuning

After [installation and weight download](../README.md#quick-start), place your tree files under `./data/trees/` and run:

```bash
source .venv/bin/activate
for split in train val; do
  python scripts/build_factored_labels.py \
    --trees-jsonl "data/trees/$split.jsonl" \
    --out-jsonl "data/restorejev/$split.jsonl"
done

NPROC=8 bash scripts/train_lora.sh
```

Default configuration in [scripts/train_lora.sh](../scripts/train_lora.sh) matches the paper (`Qwen3.5-9B`, LoRA `r=256`, `alpha=512`, `dropout=0.05`, `all-linear`, `bfloat16`, AdamW `lr=2.5e-5`, cosine with `3%` warm-up, effective batch size `16`, `6,000` steps, and held-out temperature calibration). Override `BASE_MODEL`, `RESTOREJEV_DATA_DIR`, `OUTPUT_DIR`, or `NPROC` via environment variables as needed.
