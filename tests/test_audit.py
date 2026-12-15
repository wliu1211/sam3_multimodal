"""audit.py orchestration with stub providers. No network, no GPU, no real API keys."""
import asyncio
import time
from contextlib import asynccontextmanager

import numpy as np
import pytest

from services import audit
from services.geometry import Claim, Instance, all_relations, judge, SUPPORTED, CONTRADICTED


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    events: list[str] = []

    def make_provider(name, text="the cat is on the bed", delay=0.0, exc=None):
        async def ask(image_bytes, media_type, prompt):
            events.append(f"describe:{name}")
            await asyncio.sleep(delay)
            if exc:
                raise exc
            return text
        return ask

    async def fake_extract(text):
        events.append("extract")
        return [Claim("cat", "on", "bed", text="cat on bed")]

    @asynccontextmanager
    async def fake_gpu():
        events.append("lock")
        yield
        events.append("unlock")

    def fake_verify(claims, image_bytes, models):
        events.append("verify")
        m_cat = np.zeros((10, 10), bool); m_cat[2:4, 4:6] = True
        m_bed = np.zeros((10, 10), bool); m_bed[3:9, 0:10] = True
        dets = {"cat": {"max_prob": .9, "instances": [Instance("cat#0", "cat", m_cat, .9)]},
                "bed": {"max_prob": .9, "instances": [Instance("bed#0", "bed", m_bed, .9)]}}
        return [judge(c, dets) for c in claims], dets, (10, 10)

    monkeypatch.setattr(audit, "PROVIDERS", {"claude": make_provider("claude"), "openai": make_provider("openai")})
    monkeypatch.setattr(audit, "extract_claims", fake_extract)
    monkeypatch.setattr(audit, "gpu_section", fake_gpu)
    monkeypatch.setattr(audit, "_verify", fake_verify)
    return {"events": events, "make_provider": make_provider, "mp": monkeypatch}


async def test_network_calls_happen_before_gpu_lock(env):
    out = await audit.run_audit(b"img", "image/png", ["claude", "openai"], "", {})
    ev = env["events"]
    lock = ev.index("lock")
    assert all(ev.index(e) < lock for e in ev if e.startswith("describe") or e == "extract")
    assert ev[lock + 1] == "verify" and ev.count("lock") == 1
    assert [p["status"] for p in out["providers"]] == ["ok", "ok"]
    assert out["summary"][SUPPORTED] == 2


async def test_providers_run_concurrently(env):
    env["mp"].setattr(audit, "PROVIDERS", {"claude": env["make_provider"]("claude", delay=0.2),
                                           "openai": env["make_provider"]("openai", delay=0.2)})
    t = time.perf_counter()
    await audit.run_audit(b"img", "image/png", ["claude", "openai"], "", {})
    assert time.perf_counter() - t < 0.35


async def test_failing_provider_does_not_kill_audit(env):
    env["mp"].setattr(audit, "PROVIDERS", {"claude": env["make_provider"]("claude"),
                                           "openai": env["make_provider"]("openai", exc=RuntimeError("boom"))})
    out = await audit.run_audit(b"img", "image/png", ["claude", "openai"], "", {})
    by = {p["provider"]: p for p in out["providers"]}
    assert by["claude"]["status"] == "ok" and by["openai"]["status"] == "error"
    assert "boom" in by["openai"]["error"]


async def test_provider_timeout_becomes_error_entry(env):
    env["mp"].setattr(audit, "PROVIDER_DEADLINE_S", 0.05)
    env["mp"].setattr(audit, "PROVIDERS", {"claude": env["make_provider"]("claude", delay=1.0),
                                           "openai": env["make_provider"]("openai")})
    out = await audit.run_audit(b"img", "image/png", ["claude", "openai"], "", {})
    by = {p["provider"]: p for p in out["providers"]}
    assert by["claude"]["status"] == "error" and "timed out" in by["claude"]["error"]
    assert by["openai"]["status"] == "ok"


async def test_malformed_extraction_is_an_error_entry(env):
    async def bad_extract(text):
        return audit.parse_claims_json("sorry, I can't produce JSON")
    env["mp"].setattr(audit, "extract_claims", bad_extract)
    out = await audit.run_audit(b"img", "image/png", ["claude"], "", {})
    assert out["providers"][0]["status"] == "error"
    assert out["providers"][0]["error"].startswith("claim_extraction_failed")
    assert "lock" not in env["events"]          # nothing to verify, GPU never touched


async def test_user_claims_verified_as_you(env):
    out = await audit.run_audit(b"img", "image/png", [], "the cat is on the bed", {})
    assert [p["provider"] for p in out["providers"]] == ["you"]
    c = out["providers"][0]["claims"][0]
    assert c["status"] == SUPPORTED and c["subject_id"] == "cat#0"
    inst = out["instances"]["cat#0"]
    assert sum(inst["mask_rle"]) == 100 and inst["mask_rle"][1] == 2


async def test_no_keys(env):
    env["mp"].delenv("ANTHROPIC_API_KEY")
    env["mp"].delenv("OPENAI_API_KEY")
    assert audit.available_providers() == {"claude": False, "openai": False}
    out = await audit.run_audit(b"img", "image/png", ["claude", "openai"], "x", {})
    assert {p["provider"] for p in out["providers"]} == {"claude", "openai", "you"}
    assert all(p["error"] == audit.NO_ANTHROPIC_KEY for p in out["providers"])
    assert env["events"] == []


async def test_missing_openai_key_only_disables_openai(env):
    env["mp"].delenv("OPENAI_API_KEY")
    out = await audit.run_audit(b"img", "image/png", ["claude", "openai"], "", {})
    by = {p["provider"]: p for p in out["providers"]}
    assert by["claude"]["status"] == "ok"
    assert by["openai"]["error"] == "OPENAI_API_KEY is not set"


def test_extraction_prompt_lists_exactly_the_geometry_relations():
    listed = audit.EXTRACTION_PROMPT.split("Allowed relations: ")[1].split(".\n")[0].split(", ")
    assert listed == all_relations()


def test_parse_claims_json():
    claims = audit.parse_claims_json('Here: [{"subject": "Cat", "relation": "left of", "object": "Dog", "text": "t"},'
                                     ' {"subject": "", "relation": "on"}, {"subject": "lamp", "relation": "exists", "object": null}]')
    assert [(c.subject, c.relation, c.object) for c in claims] == [("cat", "left_of", "dog"), ("lamp", "exists", None)]
    with pytest.raises(audit.ClaimExtractionError):
        audit.parse_claims_json('[{"subject": ')


def test_encode_rle_matches_reference_format():
    def reference(mask):           # same algorithm as vision._encode_mask_rle
        flat, rle, cur, cnt = mask.flatten(), [], 0, 0
        for px in flat:
            if px == cur:
                cnt += 1
            else:
                rle.append(cnt); cnt, cur = 1, px
        rle.append(cnt)
        return rle
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = (rng.random((7, 9)) > 0.6).astype(np.uint8)
        assert audit.encode_rle(m) == reference(m)
    full = np.ones((3, 3), np.uint8)
    assert audit.encode_rle(full) == reference(full) == [0, 9]


def test_lazy_clients_import_without_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import importlib
    from services import openai_provider
    importlib.reload(openai_provider)
    importlib.reload(audit)
    assert audit._anthropic_client is None and openai_provider._client is None
