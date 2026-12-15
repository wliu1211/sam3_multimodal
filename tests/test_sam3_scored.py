"""ScoredSam3Processor: max_prob/presence_score recorded before the cutoff; upstream outputs unchanged; sam3/ untouched."""
import pytest

torch = pytest.importorskip("torch")
proc_mod = pytest.importorskip("sam3.model.sam3_image_processor")
from services.sam3_scored import ScoredSam3Processor  # noqa: E402


class FakeModel:
    def __init__(self, logits, presence_logit):
        self.logits = torch.tensor(logits, dtype=torch.float32).reshape(1, -1, 1)
        self.presence = torch.tensor([[presence_logit]], dtype=torch.float32)

    def forward_grounding(self, backbone_out, find_input, geometric_prompt, find_target):
        q = self.logits.shape[1]
        return {
            "pred_boxes": torch.full((1, q, 4), 0.5),
            "pred_logits": self.logits,
            "pred_masks": torch.ones((1, q, 4, 4)),
            "presence_logit_dec": self.presence,
        }


def make_processor(model, cls=ScoredSam3Processor):
    return cls(model, device="cpu")


def state():
    return {"backbone_out": {}, "geometric_prompt": None, "original_height": 8, "original_width": 8}


def test_max_prob_set_when_nothing_passes_cutoff():
    p = make_processor(FakeModel([-3.0, -1.0], presence_logit=0.0))   # probs .047, .269 × presence .5
    s = p._forward_grounding(state())
    assert s["max_prob"] == pytest.approx(torch.sigmoid(torch.tensor(-1.0)).item() * 0.5, rel=1e-4)
    assert s["presence_score"] == pytest.approx(0.5)
    assert s["scores"].numel() == 0 and s["masks"].shape[0] == 0


def test_outputs_match_upstream_processor():
    p = make_processor(FakeModel([4.0, -4.0], presence_logit=6.0))
    s = p._forward_grounding(state())
    expected = torch.sigmoid(torch.tensor(4.0)) * torch.sigmoid(torch.tensor(6.0))
    assert s["scores"].shape == (1,) and s["scores"][0].item() == pytest.approx(expected.item(), rel=1e-5)
    assert s["masks"].shape == (1, 1, 8, 8) and s["boxes"].shape == (1, 4)
    assert p.confidence_threshold == 0.5
    up = make_processor(FakeModel([4.0, -4.0], presence_logit=6.0), cls=proc_mod.Sam3Processor)._forward_grounding(state())
    assert torch.equal(s["scores"], up["scores"]) and torch.equal(s["masks"], up["masks"])
    assert torch.equal(s["boxes"], up["boxes"])
    assert "max_prob" not in up                      # upstream sam3/ is unmodified


def test_proxy_forwards_other_attributes_and_releases_outputs():
    model = FakeModel([0.0], presence_logit=0.0)
    model.backbone = "bb"
    p = make_processor(model)
    assert p.model.backbone == "bb"
    p._forward_grounding(state())
    assert p.model.last_outputs is None
