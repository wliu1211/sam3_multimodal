"""
ScoredSam3Processor: upstream Sam3Processor, plus the best score *before* its 0.5 cutoff.

The vendored sam3/ package stays untouched. Sam3Processor drops every query below
confidence_threshold, so a caller can't tell "absent" (best score 0.02) from "weak"
(best score 0.45). Prove-it's presence verdict needs that difference.

This subclass wraps the model in a thin proxy that keeps the raw grounding outputs
of the last call, lets the upstream _forward_grounding run unchanged, then adds:
    state["max_prob"]        best presence-weighted query score (same formula as upstream)
    state["presence_score"]  the image-level presence probability
masks/boxes/scores are exactly what upstream returns, so /query is unaffected.
"""

from __future__ import annotations

import torch
from sam3.model.sam3_image_processor import Sam3Processor


class _RecordingModel:
    """Forwards everything to the real model; remembers forward_grounding's outputs."""

    def __init__(self, model):
        self._model = model
        self.last_outputs = None

    def forward_grounding(self, *args, **kwargs):
        out = self._model.forward_grounding(*args, **kwargs)
        self.last_outputs = out
        return out

    def __getattr__(self, name):
        return getattr(self._model, name)


class ScoredSam3Processor(Sam3Processor):
    def __init__(self, model, **kwargs):
        super().__init__(_RecordingModel(model), **kwargs)

    @torch.inference_mode()
    def _forward_grounding(self, state):
        state = super()._forward_grounding(state)
        out, self.model.last_outputs = self.model.last_outputs, None   # don't hold tensors between calls
        if out is not None:
            presence = out["presence_logit_dec"].sigmoid().unsqueeze(1)
            probs = (out["pred_logits"].sigmoid() * presence).squeeze(-1)
            state["max_prob"] = float(probs.max().item()) if probs.numel() else 0.0
            state["presence_score"] = float(presence.max().item()) if presence.numel() else 0.0
        return state
