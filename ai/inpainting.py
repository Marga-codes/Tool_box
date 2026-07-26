from PIL import Image
import numpy as np

HAS_DIFFUSERS = False
_inpaint_pipe = None

def _check_diffusers():
    global HAS_DIFFUSERS
    if HAS_DIFFUSERS:
        return True
    try:
        import importlib
        spec = importlib.util.find_spec("diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint")
        if spec is None:
            return False
        import torch
        from torch.distributed.tensor import DTensor
        HAS_DIFFUSERS = True
        return True
    except (ImportError, Exception):
        HAS_DIFFUSERS = False
        return False

def _get_pipe():
    global _inpaint_pipe
    if not _check_diffusers():
        return None
    if _inpaint_pipe is not None:
        return _inpaint_pipe
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        _inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float32,
        )
        device = _detect_device()
        _inpaint_pipe = _inpaint_pipe.to(device)
        return _inpaint_pipe
    except Exception:
        return None

def _detect_device():
    try:
        import torch
        import torch_directml
        return torch_directml.device()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

def inpaint(img: Image.Image, mask: Image.Image, prompt: str,
            negative_prompt: str = "blurry, low quality",
            num_inference_steps: int = 50, guidance_scale: float = 7.5,
            strength: float = 0.75) -> Image.Image:
    pipe = _get_pipe()
    if pipe is None:
        return img
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=img.convert('RGB'),
        mask_image=mask.convert('L'),
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
    ).images[0]
    if img.mode == 'RGBA':
        result = result.convert('RGBA')
        result.putalpha(img.split()[3])
    return result

def inpaint_simple(img: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
    return inpaint(img, mask, prompt, num_inference_steps=30, strength=0.6)

def fill_mask(img: Image.Image, mask: Image.Image, prompt: str = "") -> Image.Image:
    if not prompt:
        prompt = "seamless background, high quality"
    return inpaint(img, mask, prompt, strength=0.8)
