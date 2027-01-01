import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import gpu, pipeline

REGISTRY = json.loads((Path(__file__).parent.parent / "k8s/models.json").read_text())
ALL = list(pipeline.PURPOSES)


def step(id, purpose, *inputs):
    return {"id": id, "purpose": purpose, "instruction": f"do {id}", "inputs": list(inputs)}


def png():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    return buf.getvalue()


def test_select_uses_best_model_that_fits():
    assert gpu.select(REGISTRY, "code", 14000) == "qwen2.5-coder-14b"
    assert gpu.select(REGISTRY, "code", 8000) == "qwen3-8b"
    with pytest.raises(gpu.ModelError):
        gpu.select(REGISTRY, "image", 2000)


def test_plan_is_reordered_by_dependencies():
    plan = [step("s3", "vision", "s2"), step("s2", "image", "s1"), step("s1", "text")]
    assert [s["id"] for s in pipeline.order_plan(plan, {}, ALL)] == ["s1", "s2", "s3"]


@pytest.mark.parametrize("plan", [
    [],
    [step("s1", "text", "s9")],
    [step("s1", "text"), step("s1", "code")],
    [step("s1", "text", "s2"), step("s2", "text", "s1")],
    [step("s1", "vision")],
    [step("s1", "image", "a1")],
])
def test_bad_plans_are_rejected(plan):
    with pytest.raises(pipeline.PlanError):
        pipeline.order_plan(plan, {"a1": "image"}, ALL)


STUB = """
import sys, http.server
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def test_swap_replaces_process_and_reuses_active_model(monkeypatch):
    monkeypatch.setattr(gpu, "free_vram_mb", lambda: 14000)
    monkeypatch.setattr(gpu, "command", lambda name, m: [sys.executable, "-c", STUB, str(gpu.PORT)])
    g = gpu.Gpu(REGISTRY)
    try:
        assert g.ensure("text") == "qwen3-8b"
        first = g.proc
        assert g.ensure("text") == "qwen3-8b" and g.proc is first
        assert g.ensure("code") == "qwen2.5-coder-14b"
        assert first.poll() is not None and g.proc.poll() is None
        g.proc.kill(); g.proc.wait()
        assert g.ensure("code") == "qwen2.5-coder-14b" and g.proc.poll() is None
    finally:
        g.stop()


def test_model_that_dies_while_loading_is_reported(monkeypatch):
    monkeypatch.setattr(gpu, "free_vram_mb", lambda: 14000)
    monkeypatch.setattr(gpu, "command", lambda name, m: [sys.executable, "-c", "raise SystemExit(3)"])
    g = gpu.Gpu(REGISTRY)
    with pytest.raises(gpu.ModelError, match="code 3"):
        g.ensure("text")
    assert g.active is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REGISTRY", str(Path(__file__).parent.parent / "k8s/models.json"))
    monkeypatch.setattr(gpu.Gpu, "ensure", lambda self, purpose: f"{purpose}-model")
    monkeypatch.setattr(gpu, "generate_image", lambda prompt: png())
    from app.main import app
    with TestClient(app) as c:
        yield c


def fake_chat(monkeypatch, plans):
    """Replies with the given plans in turn; records the prompt of every other call."""
    seen, plans = [], iter(plans)

    def chat(messages, schema=None):
        if schema:
            seen.append(("plan", messages[0]["content"]))
            return json.dumps({"steps": next(plans)}), False
        seen.append(("step", messages[-1]["content"]))
        return f"output {len(seen)}", False
    monkeypatch.setattr(gpu, "chat", chat)
    return seen


def test_outputs_flow_between_steps_and_across_requests(client, monkeypatch):
    seen = fake_chat(monkeypatch, [
        [step("s2", "image", "s1"), step("s1", "text"), step("s3", "vision", "s2")],
        [step("s1", "text", "a1")],
    ])
    r = client.post("/run", data={"prompt": "draw and check a cat"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [s["id"] for s in body["steps"]] == ["plan", "s1", "s2", "s3"]
    assert [o["name"] for o in body["outputs"]] == ["a3"]
    assert "at most 45 words" in seen[1][1]
    assert seen[2][1][1]["type"] == "image_url"
    sid = body["session_id"]
    assert client.get(f"/sessions/{sid}/images/a2").content == png()

    r = client.post("/run", data={"prompt": "shorten it", "session_id": sid})
    assert r.status_code == 200, r.text
    assert "a1 (text)" in seen[3][1]
    assert "output 2" in seen[4][1]
    assert len(client.get(f"/sessions/{sid}").json()["runs"]) == 2


def test_invalid_plan_is_retried_once_then_reported(client, monkeypatch):
    bad, good = [step("s1", "vision")], [step("s1", "text")]
    fake_chat(monkeypatch, [bad, good, bad, bad])
    assert client.post("/run", data={"prompt": "x"}).status_code == 200
    r = client.post("/run", data={"prompt": "x"})
    assert r.status_code == 422
    runs = client.get(f"/sessions/{r.json()['detail']['session_id']}").json()["runs"]
    assert runs[0]["status"] == "failed"


def test_bad_requests_are_rejected(client):
    assert client.post("/run", data={"prompt": "x", "session_id": "nope"}).status_code == 404
    assert client.post("/run", data={"prompt": "x"}, files={"images": ("x.png", b"junk")}).status_code == 400
    assert client.get("/sessions/nope/images/..%2Fsessions.db").status_code == 404
