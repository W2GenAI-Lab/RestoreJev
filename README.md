<div align="center">

<h1>🖼️ RestoreJev<br/><sub>Learning Agentic Image Restoration with System One Decisions</sub></h1>

### [**🌐 Website**](https://w2genai-lab.github.io/RestoreJev/) · [**📄 Paper**](https://arxiv.org/abs/2612.49100) · [**🤗 Models**](https://huggingface.co/W2GenAI/RestoreJev)

[Quick Start](#quick-start) · [Training & Data](docs/training.md) · [Toolbox](docs/toolbox.md)

</div>

https://github.com/user-attachments/assets/26c2af2e-e007-4b5d-99db-12878e45ca70

## 👥 Authors

[**Song Fei**](https://feisong123.github.io/)¹ · [**Tian Ye**](https://owen718.github.io/)¹ · **Sicheng Yang**¹ · **Wenxue Li**¹ · [**Lei Zhu**](https://sites.google.com/site/indexlzhu/home)<sup>1,2*</sup>

¹ The Hong Kong University of Science and Technology (Guangzhou)  
² The Hong Kong University of Science and Technology  
\* Corresponding author

## 🌟 Overview

**RestoreJev** reformulates agentic image restoration as sequential decision making under Jev's System One paradigm:

- **One forward pass per step** — Given the current image and restoration goal, Qwen3.5-9B + rank-256 LoRA scores **23 tools** (8 degradation types) and **STOP** in parallel without text planning or trial executions.
- **Lookahead supervision** — Trained on offline multi-step trajectories using leaf-to-root value backup and group-first soft targets so the policy anticipates downstream tool interactions and knows when to stop.
- **One checkpoint, three goals** — Supports **`fidelity`**, **`balanced`**, and **`perceptual`** restoration by changing only the goal phrase.

## 📊 Benchmarks

![MiO100 restoration quality and inference time](assets/score_time.png)

- **Quality (1,440 MiO100 images)** — Lowest LPIPS across all three groups in `balanced` mode (`0.247 / 0.229 / 0.318`), highest MANIQA, CLIP-IQA, and MUSIQ across all three groups in `perceptual` mode, and highest reported Y-channel PSNR/SSIM in `fidelity` mode (`21.42 dB` overall RGB PSNR).
- **Speed (48 MiO100 images, 1× H200, preloaded)** — Balanced RestoreJev averages **2.06 s / image** (`1.75` calls, `0%` discarded), achieving **~60×** speedup over 4KAgent (`123.45 s`) and **~15×** over AgenticIR (`30.96 s`), or **32.1×** over 4KAgent under the same 23 tools (`66.06 s`).

Explore the interactive comparisons and full benchmark table on the [**Project Page**](https://w2genai-lab.github.io/RestoreJev/#compare).

## 🎨 Visual Results

### Rain + Haze (`fidelity`)

<table>
  <thead><tr>
    <th align="center" width="33.333%">Input</th>
    <th align="center" width="33.333%">After MPRNet</th>
    <th align="center" width="33.333%">After DehazeFormer</th>
  </tr></thead>
  <tbody>
    <tr>
      <td align="center"><img src="assets/t0_s0.jpg" alt="Rain and haze" width="100%" /></td>
      <td align="center"><img src="assets/t0_s1.jpg" alt="Derained" width="100%" /></td>
      <td align="center"><img src="assets/t0_s2.jpg" alt="Dehazed" width="100%" /></td>
    </tr>
    <tr>
      <td align="center">13.39 dB</td>
      <td align="center">14.52 dB</td>
      <td align="center">21.78 dB · STOP</td>
    </tr>
  </tbody>
</table>

### Low Light + Noise (`fidelity`)

<table>
  <thead><tr>
    <th align="center" width="33.333%">Input</th>
    <th align="center" width="33.333%">After X-Restormer</th>
    <th align="center" width="33.333%">After Gamma</th>
  </tr></thead>
  <tbody>
    <tr>
      <td align="center"><img src="assets/t1_s0.jpg" alt="Low light and noise" width="100%" /></td>
      <td align="center"><img src="assets/t1_s1.jpg" alt="Denoised" width="100%" /></td>
      <td align="center"><img src="assets/t1_s2.jpg" alt="Brightened" width="100%" /></td>
    </tr>
    <tr>
      <td align="center">14.70 dB</td>
      <td align="center">16.58 dB</td>
      <td align="center">25.02 dB · STOP</td>
    </tr>
  </tbody>
</table>

### Multi-Agent Comparison (MiO100)

<table>
  <thead><tr>
    <th align="center" width="20%">Input</th>
    <th align="center" width="20%">AgenticIR</th>
    <th align="center" width="20%">4KAgent</th>
    <th align="center" width="20%">RestoreJev (balanced)</th>
    <th align="center" width="20%">Reference</th>
  </tr></thead>
  <tbody>
    <tr>
      <td align="center"><img src="assets/c3_lq_crop.jpg" alt="Dragon scales, input" width="100%" /></td>
      <td align="center"><img src="assets/c3_air_crop.jpg" alt="Dragon scales, AgenticIR" width="100%" /></td>
      <td align="center"><img src="assets/c3_4ka_crop.jpg" alt="Dragon scales, 4KAgent" width="100%" /></td>
      <td align="center"><img src="assets/c3_bal_crop.jpg" alt="Dragon scales, RestoreJev" width="100%" /></td>
      <td align="center"><img src="assets/c3_gt_crop.jpg" alt="Dragon scales, reference" width="100%" /></td>
    </tr>
    <tr>
      <td align="center"><img src="assets/c1_lq_crop.jpg" alt="Snowy river, input" width="100%" /></td>
      <td align="center"><img src="assets/c1_air_crop.jpg" alt="Snowy river, AgenticIR" width="100%" /></td>
      <td align="center"><img src="assets/c1_4ka_crop.jpg" alt="Snowy river, 4KAgent" width="100%" /></td>
      <td align="center"><img src="assets/c1_bal_crop.jpg" alt="Snowy river, RestoreJev" width="100%" /></td>
      <td align="center"><img src="assets/c1_gt_crop.jpg" alt="Snowy river, reference" width="100%" /></td>
    </tr>
  </tbody>
</table>

## 🧩 Method

![Candidate evaluation and the RestoreJev decision loop](assets/method.png)

At each step, RestoreJev scores all 23 tools and `STOP` in one pass, executes only the chosen tool, and repeats until `STOP` or 6 edits. See [Training & Data Construction](docs/training.md) for the offline trajectory search, goal scorers, and label backup details.

## 🚀 Quick Start

### 1. Installation

Requires Linux x86-64, Git, and Python 3.11 (with `venv`). Creates `.venv` (router + 21 tools) and `.venv-diffusion` (OSEDiff & PiSA-SR) automatically:

```bash
git clone https://github.com/W2GenAI-Lab/RestoreJev.git
cd RestoreJev
bash scripts/deploy.sh install
```

<a id="model-weights"></a>

### 2. Download Weights

Downloads the [RestoreJev checkpoint](https://huggingface.co/W2GenAI/RestoreJev), Qwen3.5-9B, and the 23-tool weights into `./weights/` (~47 GB total; pass `--adapter-only` for just the 3.28 GB RestoreJev adapter):

```bash
python3 -m tools.download_weights --dest weights
```

### 3. Inference

Run the bundled example on a BF16-capable NVIDIA GPU (uses relative paths under `./weights/`):

```bash
bash scripts/inference.sh
```

Restore your own image with `--goal fidelity|balanced|perceptual`:

```bash
bash scripts/inference.sh --input photo.jpg --output outputs/photo.png --goal balanced
```

For persistent serving, single-step prediction, or custom tool backends, see [docs/usage.md](docs/usage.md) and [docs/toolbox.md](docs/toolbox.md).

### 4. Training & Data Construction

Build lookahead soft targets from scored restoration trees and fine-tune Qwen3.5-9B with LoRA:

```bash
source .venv/bin/activate
python scripts/build_factored_labels.py --trees-jsonl data/trees/train.jsonl --out-jsonl data/restorejev/train.jsonl
python scripts/build_factored_labels.py --trees-jsonl data/trees/val.jsonl --out-jsonl data/restorejev/val.jsonl
NPROC=8 bash scripts/train_lora.sh
```

See [docs/training.md](docs/training.md) for the complete data synthesis pipeline, offline scorers, target formulas, and tree JSONL schema.

## 📝 Citation

```bibtex
@article{fei2026restorejev,
  title   = {RestoreJev: Learning Agentic Image Restoration with System One Decisions},
  author  = {Fei, Song and Ye, Tian and Yang, Sicheng and Li, Wenxue and Zhu, Lei},
  journal = {arXiv preprint arXiv:2612.49100},
  year    = {2026}
}
```

## 🪪 License & Acknowledgments

Code is released under the [Apache License 2.0](LICENSE). We build upon [4KAgent](https://github.com/taco-group/4KAgent), [PiSA-SR](https://github.com/csslc/PiSA-SR), and [ms-swift](https://github.com/modelscope/ms-swift); see [docs/toolbox.md](docs/toolbox.md) for pinned upstream revisions.

## 📬 Contact

For research inquiries, contact [Song Fei](mailto:sfei285@connect.hkust-gz.edu.cn). For bugs or setup issues, open a [GitHub Issue](https://github.com/W2GenAI-Lab/RestoreJev/issues).
