<div align="center">

<h1>🖼️ RestoreJev<br/><sub>Learning Agentic Image Restoration with System One Decisions</sub></h1>

### [**🌐 Website**](https://w2genai-lab.github.io/RestoreJev/) · [**📄 Paper**](https://w2genai-lab.github.io/RestoreJev/assets/RestoreJev.pdf) · [**🤗 Models**](https://huggingface.co/W2GenAI/RestoreJev) · [**▶ Video**](https://w2genai-lab.github.io/RestoreJev/#video)

[Quick start](#quick-start) · [Interactive gallery](https://w2genai-lab.github.io/RestoreJev/#gallery) · [Toolbox](docs/toolbox.md)

</div>

<p align="center">
  <a href="https://w2genai-lab.github.io/RestoreJev/#video">
    <img src="assets/video/RestoreJev-film-poster.jpg" width="640" alt="Play the RestoreJev video. Which comes first, removing rain or clearing haze?" />
  </a>
  <br />
  <a href="https://w2genai-lab.github.io/RestoreJev/#video"><strong>▶ Watch the 52-second video</strong></a> · <a href="https://raw.githubusercontent.com/W2GenAI-Lab/RestoreJev/main/assets/video/RestoreJev-film-1080p.mp4">MP4 (1080p)</a> · English visuals with optional Chinese subtitles
</p>

<details>
<summary>See the two edits and the stopping decision</summary>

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
      <td align="center">21.79 dB · STOP</td>
    </tr>
  </tbody>
</table>

*Rain and haze on MiO100. With the fidelity goal, RestoreJev first removes rain, then clears haze and stops. [Inspect each decision](https://w2genai-lab.github.io/RestoreJev/#trace-demo).*

</details>

## 👥 Authors

[**Song Fei**](https://feisong123.github.io/)¹ · [**Tian Ye**](https://owen718.github.io/)¹ · **Sicheng Yang**¹ · **Wenxue Li**¹ · [**Lei Zhu**](https://sites.google.com/site/indexlzhu/home)<sup>1,2*</sup>

¹ The Hong Kong University of Science and Technology (Guangzhou)  
² The Hong Kong University of Science and Technology  
\* Corresponding author

## 🌟 What is RestoreJev?

RestoreJev learns **which restoration tool to run next and when to stop**.
At each step, Jev scores 23 tools and STOP in a single forward pass from
the current image and the selected goal. Only the chosen tool runs.

One checkpoint supports **fidelity**, **balanced** and **perceptual**
restoration. Changing the goal can change the order of edits, even on
the same photograph. [Try the comparison](https://w2genai-lab.github.io/RestoreJev/#compare).

## 📊 Performance benchmarks

![MiO100 restoration quality and inference time](assets/score_time.png)

- **Quality** · On all 1,440 MiO100 images, fidelity mode reaches **21.42 dB** RGB PSNR. Balanced mode has the lowest LPIPS and perceptual mode the highest MANIQA, CLIP-IQA and MUSIQ among the methods compared in the paper.
- **Speed** · On a shared 48-image timing subset, balanced RestoreJev takes **2.06 s** per image, versus **30.96 s** for AgenticIR and **123.45 s** for 4KAgent. All three systems use preloaded models on one H200.

Baseline quality comes from the cited papers. The timing experiments use a
replacement language planner for both baselines. [Explore the results](https://w2genai-lab.github.io/RestoreJev/#results).

## 🎨 Gallery

### Restoring a low-light scene

<table>
  <thead><tr>
    <th align="center" width="33.333%">Input</th>
    <th align="center" width="33.333%">After X-Restormer</th>
    <th align="center" width="33.333%">After gamma correction</th>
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

*In fidelity mode, RestoreJev denoises the image before brightening it. Scores show RGB PSNR on the full image.*

### Comparing restoration agents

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

These MiO100 crops show the same regions from the input, the two baseline
reruns, balanced RestoreJev and the reference. [Compare all three goals on the full images](https://w2genai-lab.github.io/RestoreJev/#compare).

## 🧩 Model architecture

![Candidate evaluation and the RestoreJev decision loop](assets/method.png)

After each edit, Qwen3.5-9B with the RestoreJev adapter scores all actions
again. The loop ends when the model selects STOP or reaches six decisions.

## Quick start

### 1. Installation

Start on Linux x86-64 with Git and Python 3.11 (including `venv`).

```bash
git clone https://github.com/W2GenAI-Lab/RestoreJev.git
cd RestoreJev
bash deploy.sh install
```

The installer creates `.venv` for the [router](requirements.txt)
and 21 tools. Only OSEDiff and PiSA-SR need [older libraries](requirements/diffusion.txt),
so they share `.venv-diffusion`. The installer checks out the upstream code and
applies the ms-swift patch. All commands below select their own environment.

<a id="model-weights"></a>

### 2. Download weights

```bash
python3 -m tools.download_weights --dest weights
```

The downloader fetches the [RestoreJev adapter and scoring head](https://huggingface.co/W2GenAI/RestoreJev),
Qwen3.5-9B, the 4KAgent toolbox, SD 2.1 base and the BERT tokenizer into
`weights/`. Expect about 47 GB of downloads plus space for extraction.
Use `--dry-run` to list [sources and paths](docs/toolbox.md) or
`--adapter-only` to download just RestoreJev (3.28 GB).

### 3. Inference

Run the bundled example on a BF16-capable NVIDIA GPU.

```bash
bash scripts/inference.sh
```

This restores [the sample photo](assets/t0_s0.jpg) in `balanced` mode, prints
the selected actions and saves `outputs/restored.png`. To use your own photo,
choose a new PNG output path and one of `fidelity`, `balanced` or `perceptual`.

```bash
bash scripts/inference.sh --input photo.jpg --output outputs/photo.png --goal fidelity
```

See [additional examples](docs/usage.md) for single-step predictions, repeated
requests and custom tools. For fine-tuning on your own data, see the
[training guide](docs/training.md).

## 📝 Citation

```bibtex
@misc{fei2026restorejev,
  title = {RestoreJev: Learning Agentic Image Restoration with System One Decisions},
  author = {Fei, Song and Ye, Tian and Yang, Sicheng and Li, Wenxue and Zhu, Lei},
  year = {2026},
  note = {Manuscript}
}
```

## License and acknowledgments

The RestoreJev code is available under the [Apache License 2.0](LICENSE).
We build on [4KAgent](https://github.com/taco-group/4KAgent),
[PiSA-SR](https://github.com/csslc/PiSA-SR) and [ms-swift](https://github.com/modelscope/ms-swift).
See the [toolbox references](docs/toolbox.md) for pinned versions. Upstream models
and datasets remain subject to their respective terms.

## Contact

For research questions, contact [Song Fei](mailto:sfei285@connect.hkust-gz.edu.cn).
For installation and inference issues, use [GitHub Issues](https://github.com/W2GenAI-Lab/RestoreJev/issues).
