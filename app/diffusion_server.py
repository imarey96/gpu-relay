"""Child process serving one diffusers pipeline. Usage: python -m app.diffusion_server <folder> <port>"""
import io
import sys

import torch
import uvicorn
from diffusers import AutoPipelineForText2Image
from fastapi import Body, FastAPI, Response

app = FastAPI()
pipe = None


@app.get("/health")
def health():
    return "ok"


@app.post("/generate")
def generate(prompt: str = Body(embed=True)):
    buf = io.BytesIO()
    pipe(prompt, num_inference_steps=30).images[0].save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


if __name__ == "__main__":
    pipe = AutoPipelineForText2Image.from_pretrained(
        sys.argv[1], torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    # SDXL's VAE runs in fp32, and decoding a whole 1024px image would need about 14 GB. Decode 512px tiles instead.
    pipe.vae.enable_tiling()
    pipe.vae.tile_sample_min_size = 512
    pipe.vae.tile_latent_min_size = 64
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
