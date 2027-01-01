"""Owns the GPU: at most one model process is alive at any time."""
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
LLAMA_SERVER = os.environ.get("LLAMA_SERVER", "/app/llama-server")
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"
CONTEXT_TOKENS = 8192
START_TIMEOUT_S = 300


class ModelError(Exception):
    pass


def free_vram_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    ).stdout
    return int(out.splitlines()[0])


def select(registry: dict, purpose: str, available_mb: int) -> str:
    """Best-ranked model for the purpose that fits in the available VRAM."""
    fits = [n for n, m in registry.items() if purpose in m["rank"] and m["vram_mb"] <= available_mb]
    if not fits:
        raise ModelError(f"no '{purpose}' model fits in {available_mb} MB of free VRAM")
    return max(fits, key=lambda n: registry[n]["rank"][purpose])


def command(name: str, m: dict) -> list[str]:
    folder = MODELS_DIR / name
    if m["runtime"] == "diffusers":
        return [sys.executable, "-m", "app.diffusion_server", str(folder), str(PORT)]
    cmd = [LLAMA_SERVER, "-m", str(folder / m["model"]), "--host", "127.0.0.1", "--port", str(PORT),
           "-ngl", "99", "-c", str(CONTEXT_TOKENS), "--parallel", "1", "--jinja"]
    if "mmproj" in m:
        cmd += ["--mmproj", str(folder / m["mmproj"])]
    return cmd


class Gpu:
    """Not thread-safe: callers hold the pipeline lock."""

    def __init__(self, registry: dict):
        self.registry = registry
        self.active: str | None = None
        self.proc: subprocess.Popen | None = None

    def ensure(self, purpose: str) -> str:
        """Make a model for this purpose active, swapping if needed. Returns its name."""
        if self.proc and self.proc.poll() is not None:
            self.stop()
        available = free_vram_mb()
        if self.active:
            available += self.registry[self.active]["vram_mb"]
            if select(self.registry, purpose, available) == self.active:
                return self.active
        self.stop()
        # Choose again from the measured value: the sum above relied on an estimate.
        name = select(self.registry, purpose, free_vram_mb())
        self._start(name)
        return name

    def stop(self) -> None:
        if not self.proc:
            return
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = self.active = None
        # The driver can release memory slightly after the process exits.
        free = free_vram_mb()
        for _ in range(20):
            time.sleep(0.25)
            now = free_vram_mb()
            if now - free < 100:
                break
            free = now

    def _start(self, name: str) -> None:
        self.proc = subprocess.Popen(command(name, self.registry[name]))
        self.active = name
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.stop()
                raise ModelError(f"{name} exited with code {code} while loading")
            try:
                if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        self.stop()
        raise ModelError(f"{name} did not load within {START_TIMEOUT_S}s")


def _post(path: str, body: dict) -> requests.Response:
    try:
        r = requests.post(URL + path, json=body, timeout=600)
    except requests.RequestException as e:
        raise ModelError(f"model call failed: {e}") from e
    if r.status_code != 200:
        raise ModelError(f"model returned {r.status_code}: {r.text[:500]}")
    return r


def chat(messages: list[dict], schema: dict | None = None) -> tuple[str, bool]:
    """Returns the reply and whether it was cut off by the context limit."""
    body = {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        body |= {"temperature": 0, "response_format": {
            "type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": schema}}}
    choice = _post("/v1/chat/completions", body).json()["choices"][0]
    return choice["message"]["content"].strip(), choice["finish_reason"] == "length"


def generate_image(prompt: str) -> bytes:
    return _post("/generate", {"prompt": prompt}).content
