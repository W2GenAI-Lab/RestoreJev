"""Decision prompt templates for ms-swift (kind-first and state-first layouts)."""

from __future__ import annotations

from swift.template.register import TEMPLATE_MAPPING
from swift.template.templates.decision import GenericDecisionVLTemplate, _OPTION_LETTERS

LAYOUTS = ("kind_first", "state_first")


class StateFirstDecisionVLTemplate(GenericDecisionVLTemplate):
    """Places [state] (with image) before [kind] so multiple queries can share visual KV cache."""

    def _render_s1_prompt(self, fields):
        kind, options = fields["kind"], fields["options"]
        if kind == "choice":
            lines = [f"{_OPTION_LETTERS[i]}) {opt}" for i, opt in enumerate(options)]
        else:
            lines = [str(opt) for opt in options]
        return (
            f"[state] {fields['state']}\n"
            f"[kind] {kind}\n"
            f"[question] {fields['question']}\n"
            "[options]\n"
            + "\n".join(lines)
            + "\n[decision]:"
        )


def make_template(processor, layout: str = "kind_first", max_len: int = 4096):
    """Build the matching ms-swift decision template for a RestoreJev checkpoint."""
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown prompt layout {layout!r}; expected one of {LAYOUTS}")
    meta = TEMPLATE_MAPPING["generic_decision_vl"]
    cls = StateFirstDecisionVLTemplate if layout == "state_first" else meta.template_cls
    return cls(processor, meta, None, max_len, truncation_strategy="raise", enable_thinking=False)
