# Additional Usage

Run all commands below from the repository root after [installation and weight download](../README.md#quick-start).

## 1. Persistent Local Server

Start the local server once for repeated requests:

```bash
bash scripts/deploy.sh serve
```

From a second terminal, place an image in `photos/` and run:

```bash
bash scripts/rj.sh status
bash scripts/rj.sh decide photo.png --goal balanced
bash scripts/rj.sh restore photo.png restored.png --goal balanced
```

Set `RJ_KEEP=20 RJ_PRELOAD=1` before `serve` to keep all neural workers preloaded on high-VRAM GPUs.

## 2. Single-Step Action Prediction

Score all 23 tools and `STOP` in one forward pass without executing any tool:

```bash
.venv/bin/python scripts/infer_single.py \
  --checkpoint weights/RestoreJev-HF \
  --base-model weights/qwen \
  --image assets/t0_s0.jpg \
  --goal balanced \
  --json-out decision.json
```

## 3. Custom Tool Backends

Supply your own Python module whose zero-argument factory returns `{tool_id: callable}` (each callable maps a PIL RGB image to a PIL RGB image at the same resolution):

```bash
source .venv/bin/activate
restorejev serve \
  --workspace "$PWD/photos" \
  --checkpoint weights/RestoreJev-HF \
  --base-model weights/qwen \
  --backend my_tools:load_tools
```

To connect to already-running local resident tool servers (`{"ridcp": ["127.0.0.1:27003"]}`), set `TOOL_SERVERS` and `RESTOREJEV_WORKER_KEY` and pass `--backend restorejev.resident:load_tools`.

## 4. Optional Pi Skill

```bash
mkdir -p .pi/skills
cp -R tools/skills/restorejev .pi/skills/
```

Activate `.venv` and invoke `/skill:restorejev restore photo.png using the balanced goal`.
