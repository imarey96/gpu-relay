# gpu-relay

Answers one request with several AI models on a single GPU, swapping them in and out as needed.

Send a prompt such as *"Draw a lighthouse, then check the picture and write a caption for it"*. gpu-relay:

1. asks a small local LLM for a plan: which kinds of model to use, and which outputs each one needs
2. checks the plan and puts the steps in dependency order
3. for each step, reads free VRAM, picks the best model that fits, and swaps it onto the GPU
4. passes the chosen outputs along, and keeps them in the session for later requests

Everything runs in one pod on k3s. Each model is a child process (`llama-server` or a `diffusers` server), so ending the process frees its VRAM.

## Example

One prompt, three models, 33 seconds on an RTX 4080:

> Write a short visual description of a lighthouse at dusk, draw it, then look at the finished picture and tell me what you see in it.

**1. Qwen3 8B wrote the description**

> A lighthouse stands solitary on a cliff at dusk, its red light piercing the gathering dark. The sky is a blend of oranges and purples, waves crash below, and mist curls around its base, creating a quiet, mysterious atmosphere.

**2. SDXL drew it**

<img src="docs/lighthouse.jpg" width="480" alt="Painting of a lighthouse on a rocky cliff at dusk, with waves breaking below under an orange and purple sky">

**3. Qwen3-VL 8B looked at the picture**

> I see a dramatic, painterly scene at dusk. A tall, dark lighthouse stands proudly on the edge of a steep, rocky cliff, its lantern room glowing warmly against the twilight. The sky is ablaze with fiery oranges and deep purples, with a large, soft sun low on the horizon. Below, the ocean reflects this fiery glow, its waves crashing powerfully against the cliff face, sending up plumes of white spray that blend with the misty atmosphere. The cliff itself is rugged and imposing, with layers of rock illuminated by the sunset. In the distance, a faint silhouette of a ship is visible on the water, and a few birds are silhouetted against the vibrant sky. The overall mood is one of awe and solitude, capturing the raw beauty and power of the coast at twilight.

## Requirements

Windows with WSL2, Docker Desktop, an NVIDIA GPU and about 80 GB of free disk. Built for a 16 GB card.

## Use it

Set up once, choosing a folder on a fast disk:

```powershell
.\scripts\setup.ps1 -Location F:\wsl\gpu-relay
```

Build and deploy, also after code changes. The first run downloads about 27 GB of models:

```powershell
.\scripts\deploy.ps1
```

Expose the API on `http://localhost:8080`, and leave this running:

```powershell
.\scripts\serve.ps1
```

Then send a request:

```powershell
curl.exe http://localhost:8080/run -F "prompt=Draw a lighthouse at dusk, then look at the picture and write a caption for it"
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /run` | Form fields: `prompt`, optional `session_id`, and up to 4 `images`. Responds when the pipeline finishes. |
| `GET /sessions/{id}` | Every run, plan and output in a session |
| `GET /sessions/{id}/images/{name}` | One image as PNG |
| `GET /status` | Active model, free VRAM, and whether a pipeline is running |

Requests run one at a time; others wait. Pass `session_id` from an earlier response to build on its outputs. There is no login, so don't expose the API beyond your own machine.

## Models

[k8s/models.json](k8s/models.json) lists the models. `rank` says what a model is for and how good it is at it (higher wins), and `vram_mb` is what it needs while running. Edit the file and redeploy to add or change models.

| Purpose | Model | If VRAM is short |
|---|---|---|
| Planning, text | Qwen3 8B | – |
| Code | Qwen2.5 Coder 14B | Qwen3 8B |
| Vision | Qwen3-VL 8B | – |
| Images | SDXL base | – |

## Tests

```powershell
pip install pytest httpx fastapi pillow python-multipart requests uvicorn
python -m pytest
```

These use fake models and need no GPU.

## Remove it

This deletes the cluster, models and sessions:

```powershell
wsl --unregister gpu-relay
```
