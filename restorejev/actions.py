"""Action space definitions, prompt strings, and factored target construction for RestoreJev."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence

POOL_23: List[str] = [
    # Motion deblurring
    "restormer_motion",
    "xrestormer_motion",
    # Defocus deblurring
    "lakdnet",
    "restormer_defocus",
    "drbnet",
    # Dehazing
    "dehazeformer_in",
    "xrestormer_dehaze",
    "ridcp",
    # Deraining
    "xrestormer",
    "restormer_derain",
    # Denoising
    "xrestormer_dn",
    "swinir_dn50",
    "swinir_dn15",
    # JPEG artifact removal
    "fbcnn",
    "swinir_jpeg40",
    # Brightening
    "bright_gamma",
    "bright_shift",
    "bright_clahe",
    # Super-resolution / detail restoration
    "hat_l_x1",
    "hat_gan_x1",
    "osediff_x1",
    "pisasr_x1",
    # Appended after the two diffusion tools in the evaluation prompts.
    "mprnet_derain",
]

ACTION_SPACE_24: List[str] = POOL_23 + ["stop"]

TOOL_GROUP: Dict[str, str] = {
    "restormer_motion": "motion",
    "xrestormer_motion": "motion",
    "restormer_defocus": "defocus",
    "lakdnet": "defocus",
    "drbnet": "defocus",
    "dehazeformer_in": "haze",
    "xrestormer_dehaze": "haze",
    "ridcp": "haze",
    "xrestormer": "rain",
    "restormer_derain": "rain",
    "mprnet_derain": "rain",
    "xrestormer_dn": "noise",
    "swinir_dn50": "noise",
    "swinir_dn15": "noise",
    "fbcnn": "jpeg",
    "swinir_jpeg40": "jpeg",
    "bright_gamma": "brighten",
    "bright_shift": "brighten",
    "bright_clahe": "brighten",
    "hat_l_x1": "sr",
    "hat_gan_x1": "sr",
    "osediff_x1": "sr",
    "pisasr_x1": "sr",
    "stop": "stop",
}

TOOL_DESC: Dict[str, str] = {
    "restormer_motion": "motion deblurring (Restormer)",
    "xrestormer_motion": "motion deblurring (X-Restormer)",
    "restormer_defocus": "defocus deblurring (Restormer)",
    "lakdnet": "defocus deblurring (LaKDNet)",
    "drbnet": "defocus deblurring (DRBNet)",
    "dehazeformer_in": "dehazing (DehazeFormer)",
    "xrestormer_dehaze": "dehazing (X-Restormer)",
    "ridcp": "dehazing (RIDCP)",
    "xrestormer": "rain streak removal (X-Restormer)",
    "restormer_derain": "rain streak removal (Restormer)",
    "mprnet_derain": "rain streak removal (MPRNet)",
    "xrestormer_dn": "denoising (X-Restormer)",
    "swinir_dn50": "denoising, strong noise (SwinIR, sigma 50)",
    "swinir_dn15": "denoising, mild noise (SwinIR, sigma 15)",
    "fbcnn": "JPEG artifact removal (FBCNN)",
    "swinir_jpeg40": "JPEG artifact removal (SwinIR)",
    "bright_gamma": "brightening by gamma correction (gamma 1.5)",
    "bright_shift": "brightening by a constant brightness shift (+40)",
    "bright_clahe": "contrast-limited histogram equalization (CLAHE)",
    "hat_l_x1": "super-resolution detail restoration, fidelity oriented (HAT-L)",
    "hat_gan_x1": "super-resolution detail restoration, generative (Real-HAT-GAN)",
    "osediff_x1": "super-resolution detail restoration, one-step diffusion (OSEDiff)",
    "pisasr_x1": "super-resolution detail restoration, one-step diffusion (PiSA-SR)",
    "stop": "stop: return the current image without further processing",
}

GOAL_TEXT: Dict[str, str] = {
    "fidelity": "fidelity (stay faithful to the true content)",
    "balanced": "balanced (faithful to the true content and good-looking)",
    "perceptual": "perceptual quality (best-looking result)",
}

QUESTION: str = "Which action should be applied to the current image next?"


def state_text(goal: str) -> str:
    """Format the stateless state prompt (current image + goal only, no tool history)."""
    if goal not in GOAL_TEXT:
        raise ValueError(f"Unknown goal {goal!r}; expected one of {tuple(GOAL_TEXT)}")
    return f"Goal: {GOAL_TEXT[goal]}\nCurrent image: <image>"


def _softmax(values: Sequence[float], temperature: float) -> List[float]:
    if not values:
        return []
    inv_t = 1.0 / max(temperature, 1e-8)
    scaled = [v * inv_t for v in values]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


def factored_target_distribution(
    action_values: Mapping[str, float],
    actions: Sequence[str] = ACTION_SPACE_24,
    tau_group: float = 0.03,
    tau_tool: float = 0.03,
    tool_group: Mapping[str, str] = TOOL_GROUP,
) -> List[float]:
    """Build the factored target (Eq. 4) from valid tool scores and STOP.

    Each group competes using its best score. Its conditional softmax uses
    only the actions in action_values, regardless of the group's mass.
    Unscored options keep their slots and receive zero probability.
    """
    if min(tau_group, tau_tool) <= 0 or len(actions) != len(set(actions)):
        raise ValueError("Temperatures must be positive and options must be unique")
    if set(action_values) - set(actions) or "stop" not in action_values:
        raise ValueError("Expected a subset of the actions including STOP")
    if any(not math.isfinite(x) for x in action_values.values()):
        raise ValueError("Non-finite action value")
    groups: Dict[str, List[str]] = {}
    for act in actions:
        if act not in action_values:
            continue
        grp = tool_group.get(act, act)
        groups.setdefault(grp, []).append(act)

    group_best = [max(action_values[a] for a in members) for members in groups.values()]
    group_probs = _softmax(group_best, tau_group)

    prob_by_action: Dict[str, float] = {}
    for members, mass in zip(groups.values(), group_probs, strict=True):
        within = _softmax([action_values[a] for a in members], tau_tool)
        for action, conditional in zip(members, within, strict=True):
            prob_by_action[action] = mass * conditional

    return [prob_by_action.get(a, 0.0) for a in actions]
