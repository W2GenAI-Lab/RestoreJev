# Install and run the toolbox

## First run

Follow the [quick start](../README.md#quick-start) for installation, weights
and a single restoration. `bash scripts/deploy.sh install` checks out the upstream
code under `.runtime/`. It uses uv if available, or Python 3.11 with venv
and pip. The router, 18 neural tools and three brightness operators share
`.venv`. OSEDiff and PiSA-SR use `.venv-diffusion` because they require
Transformers 4.38 and PEFT 0.10, while the router uses 5.20 and 0.20.
Installing dependencies does not download weights.

```bash
python3 -m tools.download_weights --dry-run       # Show sources and paths
python3 -m tools.download_weights --dest weights  # Download all models
```

The default adapter directory is `weights/RestoreJev-HF`. The downloader verifies
all three files against [adapter.sha256](../scripts/configs/adapter.sha256). To change
the destination for both download and inference, set `RJ_WEIGHT_DIR` once.

```bash
export RJ_WEIGHT_DIR=./weights
python3 -m tools.download_weights
bash scripts/inference.sh
```

### Reuse existing assets

All default paths are relative to the repository root (`./weights/`). Override any
entry below only if you store models elsewhere. Set `RJ_HOME` to relocate both
virtual environments and the `.runtime/` source directory.

```bash
export RJ_WEIGHTS=./weights/pretrained_ckpts
export RJ_QWEN=./weights/qwen
export RJ_SD=./weights/sd21
export RJ_ADAPTER=./weights/RestoreJev-HF
bash scripts/deploy.sh
```

To use a downloaded upstream tarball instead, set `RJ_ARCHIVE` to its location.
An explicit `RJ_WEIGHTS` directory with missing files fails the check unless you
also supply an archive. The installer never replaces a file with a different
digest. Run `python3 scripts/verify_release.py --toolbox "$RJ_WEIGHTS"` for a
report covering all 22 files, including the RIDCP and RAM auxiliaries.

### What the installer retrieves

| Asset | Source and revision |
| --- | --- |
| RestoreJev LoRA and scoring head | [W2GenAI/RestoreJev](https://huggingface.co/W2GenAI/RestoreJev) · [file hashes](../scripts/configs/adapter.sha256) |
| 12 neural model families | [4KAgent](https://github.com/taco-group/4KAgent/tree/04179ffed12c1db64890a48ac6d51ae4abeaee37) · 04179ff |
| PiSA-SR VAE helpers | [PiSA-SR](https://github.com/csslc/PiSA-SR/tree/9c76e12e261d1980148738a0cff41e5e27d18c9f) · 9c76e12 |
| Decision template | [ms-swift](https://github.com/modelscope/ms-swift/tree/680df5c670d7e8add906ac49381d603869410612) · 680df5c plus the bundled patch |
| Neural checkpoints | [4KAgent toolbox](https://huggingface.co/YSZuo/4KAgent-Toolbox-Pretrained-Models/tree/296428714177474f40a841a1677a935b7ea3bc9c) · 2964287 |
| Decision backbone | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| Diffusion backbone | [SD 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) |
| RAM tokenizer | [BERT vocabulary](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) |

The Hugging Face page flags the 19.2 GB toolbox archive. Prefer verified local
weights when available. The [downloader](../scripts/fetch_tools.py) pins the
archive revision and SHA-256, copies only regular files named in the
[manifest](../scripts/configs/toolbox.sha256), and verifies each digest before use.
Unrelated entries are skipped. Workers force PyTorch's weights-only loader.
Hash checks establish file identity. Use trusted sources and follow each
upstream project's distribution and access requirements.

The core setup extracts 19 files and skips both diffusion tools. The full setup
extracts 22 files. A fresh download includes the adapter (3.28 GB), Qwen
(19.33 GB), the toolbox archive (19.21 GB), SD 2.1 (5.16 GB) and a BERT
tokenizer. Allow additional space for extraction, environments and caches.
Use `RJ_4K` and `RJ_PISA` for existing upstream checkout roots, `RJ_BERT` for
the tokenizer and `RJ_SWIFT` only for an already patched checkout.

## Test, start and stop

```bash
bash scripts/deploy.sh install
python3 -m tools.download_weights
bash scripts/deploy.sh doctor
bash scripts/deploy.sh smoke
bash scripts/deploy.sh serve
```

For a CPU-only neural tool server on macOS or Linux, run
`bash scripts/deploy.sh core --device cpu`. For only the three brightness operators,
run `bash scripts/deploy.sh cpu`. To prefetch the core model files separately, use
`python3 -m tools.download_weights --core`.
The core server exposes 21 actions through `bash scripts/rj.sh apply`. The full model needs all 23
tools as well as the router. The three classical tools use HSV value-channel
gamma, shift or CLAHE. The other tools run in isolated processes, exchanging
file paths and JSON over private pipes. The local client uses a Unix socket.
Set `RJ_SOCKET` in both terminals to override the default.

`doctor` checks dependencies and files. `smoke` performs real inference on a
128 × 128 numerical fixture and fails on missing models or invalid dimensions.
`status` lists configured tools. A lazy worker loads its model on first use.
Stop the foreground server with Ctrl-C. For preloading, use
`RJ_KEEP=20 RJ_PRELOAD=1 bash scripts/deploy.sh serve` only with adequate GPU memory.
The default holds one neural worker in memory and may reload models between
decisions. The launcher's offline mode applies to `serve` after installation.

## Exact tool settings

The [YAML specification](../scripts/configs/toolbox_23.yaml) maps each tool to its
checkpoint relative to `pretrained_ckpts`. The [action list](../restorejev/actions.py)
sets the option order for inference.

| Tool ID | Research setting |
| --- | --- |
| `dehazeformer_in` | Indoor DehazeFormer-B |
| `xrestormer` | Deraining weights at 155k |
| `restormer_defocus` | 1024-pixel tiles with 64-pixel overlap |
| `swinir_dn15`, `swinir_dn50` | Color denoising with the specified noise level and 1024/64 tile/overlap |
| `swinir_jpeg40` | Color JPEG model with 896/56 tile/overlap |
| `fbcnn` | Blind JPEG restoration |
| `ridcp` | Matching weights enabled, alpha −21.25 |
| `hat_l_x1`, `hat_gan_x1` | Downsample by four before 4× reconstruction. Use the sharper Real-HAT-GAN checkpoint. |
| `osediff_x1`, `pisasr_x1` | Scale 1, processing size 512, AdaIN alignment |

The benchmark first upsamples low-resolution inputs to the target dimensions
with bicubic interpolation. Each tool must return an RGB image of that size.

RIDCP uses torchvision's modulated deformable convolution so deployment does
not require a machine-specific extension. This is a portability change. We have
not verified numerical equivalence to the original compiled CUDA extension.
