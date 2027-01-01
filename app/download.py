"""Init container: fetch every model in the registry onto the models volume."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))


def fetch(item: tuple[str, dict]) -> None:
    name, m = item
    print(f"checking {name}", flush=True)
    snapshot_download(m["repo"], revision=m["revision"], allow_patterns=m["files"], local_dir=MODELS_DIR / name)
    print(f"{name} ready", flush=True)


if __name__ == "__main__":
    registry = json.loads(Path(os.environ.get("REGISTRY", "/config/models.json")).read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, registry.items()))
