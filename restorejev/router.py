"""Single-pass System One router and closed-loop restoration runner for RestoreJev."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from PIL import Image
from swift import get_processor
from swift.template.template_inputs import StdTemplateInputs, TemplateInputs
from transformers import Qwen3_5ForConditionalGeneration

from .actions import ACTION_SPACE_24, QUESTION, TOOL_DESC, state_text
from .template import make_template

ImageInput = Union[str, Path, Image.Image]
ToolExecutor = Callable[[Image.Image, str], Image.Image]


@dataclass
class DecisionResult:
    """Output of a single forward-pass typed decision."""

    action: str
    probs: Dict[str, float]
    p_best_tool: float
    best_tool: str
    p_stop: float
    margin: float
    gated_to_stop: bool
    latency_seconds: float

    def top_k(self, k: int = 5) -> List[Tuple[str, float]]:
        return sorted(self.probs.items(), key=lambda kv: kv[1], reverse=True)[:k]


@dataclass
class RolloutStep:
    step: int
    action: str
    p_action: float
    p_stop: float
    margin: float
    gated_to_stop: bool
    decision_seconds: float
    tool_seconds: float = 0.0
    top3: List[Tuple[str, float]] = field(default_factory=list)


def _load_scoring_head(checkpoint: str) -> Dict:
    ckpt_path = Path(checkpoint)
    if ckpt_path.is_dir():
        for candidate in (ckpt_path / "scoring_head.json", ckpt_path.parent / "scoring_head.json"):
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"scoring_head.json not found in {ckpt_path}")
    local_file = hf_hub_download(repo_id=checkpoint, filename="scoring_head.json")
    return json.loads(Path(local_file).read_text(encoding="utf-8"))


def _prepare_preview(image: ImageInput, preview_px: Optional[int] = None) -> Image.Image:
    img = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
    if preview_px is None or preview_px <= 0:
        return img
    w, h = img.size
    if max(w, h) <= preview_px:
        return img
    scale = preview_px / float(max(w, h))
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BICUBIC)


class RestoreJevRouter:
    """System One typed-decision router backed by Qwen3.5-9B + rank-256 LoRA.

    Scores all 23 specialist restoration tools and STOP in a single forward pass
    with zero text decoding and optional training-free margin gating (eta).
    """

    def __init__(
        self,
        checkpoint: str,
        base_model: str = "Qwen/Qwen3.5-9B",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        preview_px: Optional[int] = None,
    ) -> None:
        head = _load_scoring_head(checkpoint)
        self.bias = torch.tensor(head["bias"], dtype=torch.float32)
        self.verbalizer_ids: List[int] = list(head["verbalizer_ids"])
        self.choice_offset: int = int(head["ranges"]["choice"][0])
        self.temperature: float = float(head["head_temperature"]) * float(head["temperatures"]["choice"])
        self.prompt_layout: str = head.get("prompt_layout", "kind_first")
        self.preview_px = preview_px
        self.device = device

        processor = get_processor(base_model, model_type="qwen3_5")
        self.template = make_template(processor, layout=self.prompt_layout)

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_model,
            dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(model, checkpoint).eval()
        self.base = self.model.base_model.model

    @torch.inference_mode()
    def score_actions(
        self,
        image: ImageInput,
        goal: str = "fidelity",
        actions: Sequence[str] = ACTION_SPACE_24,
    ) -> Tuple[Dict[str, float], float]:
        """Run one forward pass and return calibrated probabilities over `actions`."""
        t0 = time.perf_counter()
        view = _prepare_preview(image, self.preview_px)
        option_texts = [TOOL_DESC[a] for a in actions]
        inp = StdTemplateInputs(
            messages=[{"role": "user", "content": state_text(goal)}],
            images=[view],
            extra_kwargs={
                "questions": [QUESTION],
                "kinds": ["choice"],
                "options": [option_texts],
            },
        )
        enc = self.template.encode(TemplateInputs(chosen=inp))

        input_ids = torch.as_tensor(enc["input_ids"], dtype=torch.long, device=self.device).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
        if enc.get("mm_token_type_ids") is not None:
            kwargs["mm_token_type_ids"] = torch.as_tensor(
                enc["mm_token_type_ids"], dtype=torch.long, device=self.device
            ).reshape(1, -1)
        if "pixel_values" in enc:
            kwargs["pixel_values"] = torch.as_tensor(enc["pixel_values"], device=self.device)
            kwargs["image_grid_thw"] = torch.as_tensor(
                enc["image_grid_thw"], dtype=torch.long, device=self.device
            ).reshape(-1, 3)

        hidden = self.base.model(**kwargs)[0]
        last_hidden = hidden[0, -1]
        logits_full = self.base.lm_head(last_hidden).float()

        k = len(actions)
        c0 = self.choice_offset
        vids = torch.tensor(self.verbalizer_ids[c0 : c0 + k], dtype=torch.long, device=logits_full.device)
        bias = self.bias[c0 : c0 + k].to(logits_full.device)
        logits = logits_full[vids] + bias
        probs_tensor = torch.softmax(logits / self.temperature, dim=-1).cpu()

        probs = {act: float(probs_tensor[i]) for i, act in enumerate(actions)}
        return probs, time.perf_counter() - t0

    def select_action(
        self,
        image: ImageInput,
        goal: str = "fidelity",
        eta: float = 0.0,
        actions: Sequence[str] = ACTION_SPACE_24,
    ) -> DecisionResult:
        """Score all actions in one pass and apply optional training-free margin gating (eta).

        When `eta > 0`, the router stops early whenever:
            max_{t != STOP} p(t) - p(STOP) < eta
        (default eta = 0.0 matches the main paper results; optional stopping
        sensitivity evaluates eta > 0).
        """
        probs, dt = self.score_actions(image=image, goal=goal, actions=actions)
        p_stop = probs.get("stop", 0.0)
        tool_items = [(a, p) for a, p in probs.items() if a != "stop"]
        best_tool, p_best_tool = max(tool_items, key=lambda kv: kv[1])
        margin = p_best_tool - p_stop

        gated = False
        if "stop" in probs and p_stop >= p_best_tool:
            chosen = "stop"
        elif "stop" in probs and eta > 0.0 and margin < eta:
            chosen = "stop"
            gated = True
        else:
            chosen = best_tool

        return DecisionResult(
            action=chosen,
            probs=probs,
            p_best_tool=p_best_tool,
            best_tool=best_tool,
            p_stop=p_stop,
            margin=margin,
            gated_to_stop=gated,
            latency_seconds=dt,
        )

    def restore(
        self,
        image: ImageInput,
        executor: ToolExecutor,
        goal: str = "fidelity",
        max_steps: int = 6,
        eta: float = 0.0,
        actions: Sequence[str] = ACTION_SPACE_24,
    ) -> Tuple[Image.Image, List[RolloutStep]]:
        """Run stateless closed-loop restoration until STOP or `max_steps`."""
        cur = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        trace: List[RolloutStep] = []

        for step in range(max_steps):
            dec = self.select_action(cur, goal=goal, eta=eta, actions=actions)
            entry = RolloutStep(
                step=step,
                action=dec.action,
                p_action=dec.probs[dec.action],
                p_stop=dec.p_stop,
                margin=dec.margin,
                gated_to_stop=dec.gated_to_stop,
                decision_seconds=dec.latency_seconds,
                top3=dec.top_k(3),
            )
            if dec.action == "stop":
                trace.append(entry)
                break

            t_tool = time.perf_counter()
            cur = executor(cur, dec.action).convert("RGB")
            entry.tool_seconds = time.perf_counter() - t_tool
            trace.append(entry)

        return cur, trace
