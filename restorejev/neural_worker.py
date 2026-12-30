"""One isolated, reusable 4KAgent executor. Communicates with the local harness over pipes."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
from types import ModuleType, SimpleNamespace


def package(name, path):
    # Several upstream trees provide different packages named basicsr or models.
    # Only import the architecture needed by this process, without training plugins.
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def basicsr(executor):
    core = executor / "dehazing/tools/RIDCP_dehazing/basicsr"
    package("basicsr", core)
    for name in ("utils", "archs", "ops"):
        package("basicsr." + name, core / name)
    return core


def build_ridcp(executor, spec):
    import logging
    from torchvision.ops import deform_conv2d
    basicsr(executor)
    dcn = importlib.import_module("basicsr.ops.dcn")

    def deform(x, offset, mask, weight, bias, stride, padding, dilation, groups, deformable_groups):
        # torchvision infers both group counts from the weight and offset shapes.
        if x.shape[1] != groups * weight.shape[1] or offset.shape[1] != 2 * deformable_groups * weight.shape[2] * weight.shape[3]:
            raise ValueError("RIDCP deformable convolution group mismatch")
        return deform_conv2d(x, offset, weight, bias, stride, padding, dilation, mask)

    dcn.modulated_deform_conv = deform
    arch = importlib.import_module("basicsr.archs.dehaze_vq_weight_arch")
    arch.get_root_logger = logging.getLogger
    return arch.VQWeightDehazeNet(codebook_params=[[64, 1024, 512]], LQ_stage=True,
                                  use_weight=True, weight_alpha=-21.25,
                                  matching_weight_path=spec["auxiliary"])


def build(spec):
    import torch
    import yaml
    from torch.nn.init import trunc_normal_
    from torch.nn.modules.utils import _pair
    name = spec["id"]
    root = Path(spec["source"])
    device = spec["device"]
    sys.path.insert(0, str(root))
    os.chdir(root)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        raise RuntimeError("The tool environment cannot access CUDA")
    if name in ("osediff_x1", "pisasr_x1"):
        if device != "cuda":
            raise RuntimeError(f"{name} needs CUDA")
        return diffusion(spec)
    executor = root.parents[2]
    checkpoint = torch.load(spec["checkpoint"], weights_only=True, map_location="cpu")
    key = None
    if name.startswith("restormer_"):
        cls = runpy.run_path(str(root / "basicsr/models/archs/restormer_arch.py"))["Restormer"]
        model = cls(inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8],
                    num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False)
        key = "params"
    elif name.startswith("xrestormer"):
        basicsr(executor)
        # The upstream architecture imports torchstat only for its __main__ benchmark.
        def unused(*args, **kwargs):
            raise RuntimeError("Profiling is unavailable in the inference worker")
        sys.modules["torchstat"] = SimpleNamespace(stat=unused)
        cls = runpy.run_path(str(root / "xrestormer/archs/xrestormer_arch.py"))["XRestormer"]
        model = cls(inp_channels=3, out_channels=3, dim=48, num_blocks=[2, 4, 4, 4],
                    num_refinement_blocks=4, channel_heads=[1, 2, 4, 8], spatial_heads=[1, 2, 4, 8],
                    overlap_ratio=[0.5] * 4, window_size=8, spatial_dim_head=16,
                    ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias",
                    dual_pixel_task=False, scale=1)
        key = "params"
    elif name == "drbnet":
        model = runpy.run_path(str(root / "models/DRBNet.py"))["DRBNet_single"]()
    elif name == "lakdnet":
        options = yaml.safe_load((root / "options/agentic_restoration.yml").read_text())
        model = runpy.run_path(str(root / "models/LaKDNet.py"))["LaKDNet"](**options["Defocus"]["network_l"])
    elif name == "dehazeformer_in":
        model = runpy.run_path(str(root / "models/dehazeformer.py"))["dehazeformer_b"]()
        key = "state_dict"
    elif name == "mprnet_derain":
        model = runpy.run_path(str(root / "Deraining/MPRNet.py"))["MPRNet"]()
        key = "state_dict"
    elif name.startswith("swinir_"):
        jpeg = name == "swinir_jpeg40"
        cls = runpy.run_path(str(root / "models/network_swinir.py"))["SwinIR"]
        model = cls(upscale=1, in_chans=3, img_size=126 if jpeg else 128,
                    window_size=7 if jpeg else 8, img_range=255.0 if jpeg else 1.0,
                    depths=[6]*6, embed_dim=180, num_heads=[6]*6, mlp_ratio=2,
                    upsampler="", resi_connection="1conv")
        key = "params" if "params" in checkpoint else None
    elif name == "fbcnn":
        cls = runpy.run_path(str(root / "models/network_fbcnn.py"))["FBCNN"]
        model = cls(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R")
    elif name.startswith("hat_"):
        basicsr(executor)
        sys.modules["basicsr.archs.arch_util"] = SimpleNamespace(to_2tuple=_pair, trunc_normal_=trunc_normal_)
        cls = runpy.run_path(str(root / "hat/archs/hat_arch.py"))["HAT"]
        depth = 12 if name == "hat_l_x1" else 6
        model = cls(upscale=4, in_chans=3, img_size=64, window_size=16, compress_ratio=3,
                    squeeze_factor=30, conv_scale=0.01, overlap_ratio=0.5, img_range=1.0,
                    depths=[6]*depth, embed_dim=180, num_heads=[6]*depth, mlp_ratio=2,
                    upsampler="pixelshuffle", resi_connection="1conv")
        key = "params_ema"
    elif name == "ridcp":
        model = build_ridcp(executor, spec)
        key = "params" if "params" in checkpoint else None
    else:
        raise ValueError(f"Unsupported executor {name}")
    state = checkpoint[key] if key else checkpoint
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if name == "ridcp":
        # This parameter is loaded from the separately verified Flickr matching file.
        state["quantize_group.0.weight"] = model.quantize_group[0].weight.detach()
    result = model.load_state_dict(state, strict=name != "ridcp")
    if result.missing_keys:
        raise RuntimeError(f"Required model parameters missing: {result.missing_keys[:4]}")
    model.eval().to(device)
    return lambda image: restore(image, name, model, device)


def tiled(model, x, tile, overlap):
    import torch
    h, w = x.shape[-2:]
    t = min(h, w, tile)
    if h == w == t:
        return model(x)
    stride = t - min(overlap, t // 2)
    total, count = torch.zeros_like(x), torch.zeros_like(x[:, :1])
    for i in [*range(0, h - t, stride), h - t]:
        for j in [*range(0, w - t, stride), w - t]:
            part = (..., slice(i, i+t), slice(j, j+t))
            total[part].add_(model(x[part]))
            count[part].add_(1)
    return total / count


def restore(image, name, model, device):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torchvision.transforms.functional import to_tensor
    from PIL import Image
    original = image.size
    hat = name.startswith("hat_")
    if hat:
        image = image.resize(tuple(max(1, s // 4) for s in original), Image.Resampling.BICUBIC)
    x = to_tensor(image).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    with torch.inference_mode():
        if name.startswith("swinir_"):
            jpeg = name == "swinir_jpeg40"
            window = 7 if jpeg else 8
            hh, ww = (h//window + 1)*window, (w//window + 1)*window
            while x.shape[2] < hh:
                x = torch.cat([x, x.flip(2)], dim=2)
            while x.shape[3] < ww:
                x = torch.cat([x, x.flip(3)], dim=3)
            y = tiled(model, x[..., :hh, :ww], 896 if jpeg else 1024, 56 if jpeg else 64)
        elif name == "ridcp":
            large = h*w >= 1500**2
            if large:
                x = F.interpolate(x, (h//2, w//2), mode="bilinear", align_corners=True)
            y, _ = model.test(x)
            if large:
                y = F.interpolate(y, (h, w), mode="bilinear", align_corners=True)
        elif name == "dehazeformer_in":
            y = (model(x * 2 - 1).clamp(-1, 1) + 1) / 2
        elif name == "drbnet":
            x = F.pad(x, (0, -w % 16, 0, -h % 16))
            y = (model(x * 2 - 1) + 1) / 2
        elif name == "fbcnn":
            y, _ = model(x, None)
        else:
            multiple = 16 if hat else 64 if name.startswith("xrestormer") else 8
            ph, pw = -h % multiple, -w % multiple
            x = F.pad(x, (0, pw, 0, ph), "reflect" if ph < h and pw < w else "replicate")
            if name == "restormer_defocus":
                y = tiled(model, x, 1024, 64)
            elif name == "mprnet_derain":
                y = model(x)[0]
            else:
                y = model(x)
    scale = 4 if hat else 1
    rgb = y[0, :, :h*scale, :w*scale].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    if not np.isfinite(rgb).all():
        raise ValueError(f"Non-finite output from {name}")
    if not hat and name != "lakdnet":
        rgb = rgb.round()
    output = Image.fromarray(rgb.astype("uint8"))
    if hat and output.size != original:
        output = output.resize(original, Image.Resampling.BICUBIC)
    return output


def diffusion(spec):
    import torch
    import torchvision.transforms.functional as tv
    from PIL import Image
    from transformers import BertTokenizer
    args = SimpleNamespace(process_size=512, upscale=1, seed=42, mixed_precision="fp16",
                           align_method="adain", latent_tiled_size=96, latent_tiled_overlap=32,
                           vae_encoder_tiled_size=1024, vae_decoder_tiled_size=224,
                           lambda_pix=1.0, lambda_sem=1.0, default=False, prompt="",
                           merge_and_unload_lora=False, save_prompts=False,
                           pretrained_model_path=spec["sd"], pretrained_model_name_or_path=spec["sd"],
                           pretrained_path=spec["checkpoint"], osediff_path=spec["checkpoint"])
    if spec["id"] == "pisasr_x1":
        sys.path.insert(1, spec["pisa"])
        from pisasr import PiSASR_eval
        from src.my_utils.wavelet_color_fix import adain_color_fix
        model = PiSASR_eval(args)
        model.set_eval()

        def predict(image):
            tensor = tv.to_tensor(image).unsqueeze(0).cuda() * 2 - 1
            return model(False, tensor, prompt="")[1]
    else:
        # RAM uses a fixed BERT vocabulary. Resolve it locally before loading RAM.
        original = BertTokenizer.from_pretrained

        def local_tokenizer(cls, path, *a, **kw):
            return original(spec["bert"] if path == "bert-base-uncased" else path, *a, **kw)

        BertTokenizer.from_pretrained = classmethod(local_tokenizer)
        module = runpy.run_path("infer_osediff_4kagent.py")
        model = module["OSEDiff_test"](args)
        ram = module["ram"](pretrained=spec["auxiliary"], pretrained_condition=None,
                            image_size=384, vit="swin_l").eval().cuda().half()
        adain_color_fix = module["adain_color_fix"]

        def predict(image):
            prompt, x = module["get_validation_prompt"](args, image, ram, torch.float16)
            return model(x * 2 - 1, prompt=prompt)

    @torch.no_grad()
    def apply(image):
        size = image.size
        factor = max(1, args.process_size / min(size))
        if factor > 1:
            image = image.resize(tuple(int(factor * s) for s in size))
        if any(s % 8 for s in image.size):
            image = image.resize(tuple(s - s % 8 for s in image.size), Image.Resampling.LANCZOS)
        tensor = predict(image)[0].cpu()
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite diffusion result")
        out = tv.to_pil_image((tensor * .5 + .5).clamp(0, 1))
        out = adain_color_fix(target=out, source=image)
        return out.resize(size) if out.size != size else out
    return apply


def serve():
    from PIL import Image
    wire = sys.stdout
    sys.stdout = sys.stderr
    runner = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if runner is None:
                runner = build(request)
            else:
                with Image.open(request["input"]) as image:
                    result = runner(image.convert("RGB"))
                    if result.size != image.size:
                        raise ValueError("Executor changed the image dimensions")
                result.save(request["output"], format="PNG")
            print('{"ok":true}', file=wire, flush=True)
        except Exception as exc:
            traceback.print_exc()
            print(json.dumps({"ok": False, "error": str(exc)}), file=wire, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
