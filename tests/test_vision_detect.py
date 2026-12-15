"""vision.detect_nouns with a fake SAM 3 processor (needs torch; skipped otherwise)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from services import vision  # noqa: E402


class FakeProcessor:
    """Returns canned detections per prompt on the (downscaled) image it was given."""

    def __init__(self, per_noun):
        self.per_noun = per_noun     # noun -> (boxes[list], scores[list], max_prob|None)
        self.set_image_calls = 0
        self.prompts = []

    def set_image(self, img, state=None):
        self.set_image_calls += 1
        self.size = img.size  # (w, h) of the downscaled image
        return {"backbone_out": {}}

    def set_text_prompt(self, prompt, state):
        self.prompts.append(prompt)
        w, h = self.size
        boxes, scores, max_prob = self.per_noun.get(prompt, ([], [], 0.0))
        masks = torch.zeros((len(boxes), h, w), dtype=torch.bool)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            masks[i, y1:y2, x1:x2] = True
        state = dict(state)
        state["masks"] = masks
        state["boxes"] = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        state["scores"] = torch.tensor(scores, dtype=torch.float32)
        if max_prob is not None:
            state["max_prob"] = max_prob
        return state


def test_encodes_image_once_for_many_nouns():
    proc = FakeProcessor({"dog": ([[10, 10, 50, 50]], [0.9], 0.9)})
    out = vision.detect_nouns(Image.new("RGB", (200, 100)), ["Dog", "cat", "dog", "table"], {"sam3": proc})
    assert proc.set_image_calls == 1
    assert proc.prompts == ["dog", "cat", "table"]
    assert set(out) == {"dog", "cat", "table"}
    assert out["cat"]["instances"] == [] and out["cat"]["max_prob"] == 0.0


def test_masks_returned_at_original_size_after_downscale():
    # 2048x1024 image is downscaled to 1024x512 for SAM 3; masks must come back at 2048x1024.
    proc = FakeProcessor({"car": ([[100, 100, 300, 200]], [0.8], 0.8)})
    out = vision.detect_nouns(Image.new("RGB", (2048, 1024)), ["car"], {"sam3": proc})
    inst = out["car"]["instances"][0]
    assert inst["mask"].shape == (1024, 2048)
    assert inst["bounding_box"] == {"x1": 200, "y1": 200, "x2": 600, "y2": 400}
    assert inst["mask"][300, 400] == 1 and inst["mask"][100, 100] == 0


def test_low_scores_dropped_and_duplicates_deduped():
    boxes = [[10, 10, 60, 60], [11, 11, 61, 61], [120, 10, 170, 60]]
    proc = FakeProcessor({"cup": (boxes + [[150, 70, 190, 95]], [0.9, 0.85, 0.7, 0.3], 0.9)})
    out = vision.detect_nouns(Image.new("RGB", (200, 100)), ["cup"], {"sam3": proc})
    scores = sorted(i["confidence"] for i in out["cup"]["instances"])
    assert scores == pytest.approx([0.7, 0.9])          # duplicate 0.85 merged, 0.3 dropped
    ids = [i["id"] for i in out["cup"]["instances"]]
    assert len(set(ids)) == len(ids)


def test_max_prob_from_fork_patch_and_fallback():
    proc = FakeProcessor({"ghost": ([], [], 0.12), "cat": ([[10, 10, 50, 50]], [0.77], None)})
    out = vision.detect_nouns(Image.new("RGB", (100, 100)), ["ghost", "cat"], {"sam3": proc})
    assert out["ghost"]["max_prob"] == pytest.approx(0.12)
    assert out["cat"]["max_prob"] == pytest.approx(0.77)   # no patch key -> max of returned scores


def test_duplicate_masks_do_not_create_extra_supported_pairs():
    from services.geometry import Claim, judge, to_instances, CONTRADICTED
    # Two near-identical "cat" detections right of the dog; after dedup only one pair exists.
    proc = FakeProcessor({
        "cat": ([[150, 40, 180, 70], [151, 41, 181, 71]], [0.9, 0.88], 0.9),
        "dog": ([[10, 40, 40, 70]], [0.9], 0.9),
    })
    raw = vision.detect_nouns(Image.new("RGB", (200, 100)), ["cat", "dog"], {"sam3": proc})
    d = to_instances(raw)
    v = judge(Claim("cat", "left_of", "dog"), d)
    assert v.status == CONTRADICTED and v.measurements["pairs"] == 1


@pytest.mark.parametrize("device,expect_autocast", [("cuda", True), ("cuda:0", True), ("cpu", False)])
def test_sam3_runs_under_bf16_autocast_on_cuda(monkeypatch, device, expect_autocast):
    # SAM 3's fused ViT MLP always casts to bf16; without CUDA autocast the next fp32 layer crashes.
    import contextlib
    seen = []

    @contextlib.contextmanager
    def fake_autocast(device_type, dtype):
        seen.append((device_type, dtype))
        yield

    monkeypatch.setattr(vision.torch, "autocast", fake_autocast)
    proc = FakeProcessor({"dog": ([[10, 10, 50, 50]], [0.9], 0.9)})
    proc.device = device
    vision.detect_nouns(Image.new("RGB", (100, 100)), ["dog"], {"sam3": proc})
    assert seen == ([("cuda", vision.torch.bfloat16)] if expect_autocast else [])


def test_mask_to_uint8_hw_drops_leading_channel():
    import torch
    m = torch.zeros(1, 4, 6, dtype=torch.bool)
    out = vision._mask_to_uint8_hw(m)
    assert out.shape == (4, 6) and out.dtype == np.uint8
