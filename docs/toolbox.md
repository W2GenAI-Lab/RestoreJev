# Toolbox & Environment Setup

## Environments & Relative Paths

`bash scripts/deploy.sh install` sets up two isolated virtual environments under the repository root without downloading weights:

- **`.venv`** — RestoreJev router (Transformers 5.20, PEFT 0.20), 18 neural tools, and 3 brightness operators.
- **`.venv-diffusion`** — `osediff_x1` and `pisasr_x1` (Transformers 4.38, PEFT 0.10).

Download all models into `./weights/`:

```bash
python3 -m tools.download_weights --dry-run       # Preview sources and target paths
python3 -m tools.download_weights --dest weights  # Download all models (~47 GB)
```

All default paths are relative to the repository root (`./weights/`). Override any path only if you store models elsewhere:

```bash
export RJ_WEIGHT_DIR=./weights                 # Root model directory
export RJ_WEIGHTS=./weights/pretrained_ckpts   # 20 neural tool checkpoints
export RJ_QWEN=./weights/qwen                  # Qwen3.5-9B
export RJ_SD=./weights/sd21                    # SD 2.1 base (for OSEDiff / PiSA-SR)
export RJ_ADAPTER=./weights/RestoreJev-HF      # RestoreJev LoRA + scoring head
```

Set `RJ_HOME` to relocate `.venv`, `.venv-diffusion`, and `.runtime/`. Run `python3 scripts/verify_release.py --toolbox "$RJ_WEIGHTS"` to verify all 22 toolbox files against [toolbox.sha256](../scripts/configs/toolbox.sha256).

## Pinned Upstream Assets

| Asset | Source & Revision |
| --- | --- |
| RestoreJev LoRA & scoring head | [W2GenAI/RestoreJev](https://huggingface.co/W2GenAI/RestoreJev) · [adapter.sha256](../scripts/configs/adapter.sha256) |
| 12 neural tool families | [4KAgent](https://github.com/taco-group/4KAgent/tree/04179ffed12c1db64890a48ac6d51ae4abeaee37) · `04179ff` |
| PiSA-SR VAE helpers | [PiSA-SR](https://github.com/csslc/PiSA-SR/tree/9c76e12e261d1980148738a0cff41e5e27d18c9f) · `9c76e12` |
| Decision template & loss | [ms-swift](https://github.com/modelscope/ms-swift/tree/680df5c670d7e8add906ac49381d603869410612) · `680df5c` + bundled patch |
| Toolbox checkpoints | [4KAgent Toolbox](https://huggingface.co/YSZuo/4KAgent-Toolbox-Pretrained-Models/tree/296428714177474f40a841a1677a935b7ea3bc9c) · `2964287` |
| Decision backbone | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| Diffusion backbone | [SD 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) |
| RAM tokenizer | [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) |

## Verification & Local Server

```bash
bash scripts/deploy.sh doctor   # Check environments and weight digests
bash scripts/deploy.sh smoke    # Run real inference on a 128x128 fixture
bash scripts/deploy.sh serve    # Start persistent local server
```

For preloaded fast serving (matching the benchmark setup on high-VRAM GPUs), use `RJ_KEEP=20 RJ_PRELOAD=1 bash scripts/deploy.sh serve`. For CPU-only tests, use `bash scripts/deploy.sh cpu` (3 classical operators) or `bash scripts/deploy.sh core --device cpu` (non-diffusion tools).

## 23-Tool Research Settings

Checkpoint paths and option order are defined in [toolbox_23.yaml](../scripts/configs/toolbox_23.yaml) and [restorejev/actions.py](../restorejev/actions.py). Low-resolution inputs are bicubic-upsampled to target resolution first, and every tool returns an RGB image of that size.

| Tool ID | Setting |
| --- | --- |
| `dehazeformer_in` | Indoor DehazeFormer-B |
| `xrestormer` | Deraining weights at 155k |
| `restormer_defocus` | 1024-px tiles, 64-px overlap |
| `swinir_dn15`, `swinir_dn50` | Color denoising ($\sigma=15$ / $50$), 1024/64 tile/overlap |
| `swinir_jpeg40` | Color JPEG restoration, 896/56 tile/overlap |
| `fbcnn` | Blind JPEG restoration |
| `ridcp` | Matching weights enabled, $\alpha = -21.25$ (uses torchvision modulated deformable conv for portability) |
| `hat_l_x1`, `hat_gan_x1` | 4× downsample then 4× reconstruction (Real-HAT-GAN sharp variant) |
| `osediff_x1`, `pisasr_x1` | Scale 1, processing size 512, AdaIN alignment |
| `bright_gamma`, `bright_shift`, `bright_clahe` | HSV value-channel $\gamma=1.5$, $+40$ shift, CLAHE |
