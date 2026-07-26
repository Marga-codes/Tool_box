import numpy as np
from PIL import Image, ImageEnhance
import cv2
from typing import Optional

def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    factor = 1.0 + (factor / 100.0)
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)

def adjust_contrast(img: Image.Image, factor: float) -> Image.Image:
    factor = 1.0 + (factor / 100.0)
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor)

def adjust_saturation(img: Image.Image, factor: float) -> Image.Image:
    factor = 1.0 + (factor / 100.0)
    enhancer = ImageEnhance.Color(img)
    return enhancer.enhance(factor)

def adjust_sharpness(img: Image.Image, factor: float) -> Image.Image:
    factor = 1.0 + (factor / 100.0)
    enhancer = ImageEnhance.Sharpness(img)
    return enhancer.enhance(factor)

def adjust_hue(img: Image.Image, shift: float) -> Image.Image:
    rgb = img.convert('RGB')
    arr = np.array(rgb, dtype=np.float32)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180.0
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

def adjust_temperature(img: Image.Image, warmth: float) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] + warmth, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] - warmth, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

def adjust_tint(img: Image.Image, tint: float) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + tint, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

def adjust_gamma(img: Image.Image, gamma: float) -> Image.Image:
    if gamma <= 0:
        gamma = 0.1
    arr = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    arr = np.power(arr, 1.0 / gamma)
    return Image.fromarray((arr * 255).astype(np.uint8))

def adjust_exposure(img: Image.Image, stops: float) -> Image.Image:
    factor = 2.0 ** (stops / 100.0)
    arr = np.array(img.convert('RGB'), dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def adjust_highlights(img: Image.Image, amount: float) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    luminance = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    highlight_mask = (luminance / 255.0) ** 2
    adjustment = highlight_mask[:, :, np.newaxis] * (amount / 100.0) * 50.0
    arr = np.clip(arr + adjustment, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

def adjust_shadows(img: Image.Image, amount: float) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    luminance = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    shadow_mask = 1.0 - (luminance / 255.0)
    shadow_mask = shadow_mask ** 2
    adjustment = shadow_mask[:, :, np.newaxis] * (amount / 100.0) * 50.0
    arr = np.clip(arr + adjustment, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

def adjust_clarity(img: Image.Image, amount: float) -> Image.Image:
    if amount == 0:
        return img
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=3)
    detail = arr - blurred
    factor = amount / 100.0
    result = arr + detail * factor
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

def apply_lut_1d(img: Image.Image, lut_r: np.ndarray, lut_g: np.ndarray, lut_b: np.ndarray) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.uint8)
    result = np.zeros_like(arr)
    result[:, :, 0] = lut_r[arr[:, :, 0]]
    result[:, :, 1] = lut_g[arr[:, :, 1]]
    result[:, :, 2] = lut_b[arr[:, :, 2]]
    return Image.fromarray(result)

def apply_color_balance(img: Image.Image, shadows_r: float = 0, shadows_g: float = 0, shadows_b: float = 0,
                        midtones_r: float = 0, midtones_g: float = 0, midtones_b: float = 0,
                        highlights_r: float = 0, highlights_g: float = 0, highlights_b: float = 0) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    luminance = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    shadow_mask = np.clip(1.0 - luminance / 128.0, 0, 1)[:, :, np.newaxis]
    midtone_mask = (1.0 - np.abs(luminance - 128.0) / 128.0)[:, :, np.newaxis]
    highlight_mask = np.clip(luminance / 128.0 - 1.0, 0, 1)[:, :, np.newaxis]
    shadows = np.array([shadows_r, shadows_g, shadows_b]) / 100.0 * 50.0
    midtones = np.array([midtones_r, midtones_g, midtones_b]) / 100.0 * 50.0
    highlights = np.array([highlights_r, highlights_g, highlights_b]) / 100.0 * 50.0
    result = arr + shadow_mask * shadows + midtone_mask * midtones + highlight_mask * highlights
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

def load_cube_lut(path: str) -> Optional[np.ndarray]:
    try:
        with open(path, 'r') as f:
            lines = f.readlines()
        lut_size = 0
        data_lines = []
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('TITLE') or line.startswith('LUT_3D_SIZE'):
                if line.startswith('LUT_3D_SIZE'):
                    lut_size = int(line.split()[-1])
                continue
            if line.startswith('DOMAIN_') or line.startswith('DATA_'):
                continue
            parts = line.split()
            if len(parts) == 3:
                try:
                    vals = [float(p) for p in parts]
                    data_lines.append(vals)
                except ValueError:
                    continue
        if not data_lines or lut_size == 0:
            return None
        lut = np.array(data_lines, dtype=np.float32)
        return lut.reshape(lut_size, lut_size, lut_size, 3)
    except Exception:
        return None

def apply_3d_lut(img: Image.Image, lut: np.ndarray) -> Image.Image:
    lut_size = lut.shape[0]
    arr = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    indices = arr * (lut_size - 1)
    i0 = np.floor(indices).astype(int)
    i1 = np.minimum(i0 + 1, lut_size - 1)
    frac = indices - i0
    result = np.zeros_like(arr)
    for c in range(3):
        v000 = lut[i0[:, :, 0], i0[:, :, 1], i0[:, :, 2], c]
        v001 = lut[i0[:, :, 0], i0[:, :, 1], i1[:, :, 2], c]
        v010 = lut[i0[:, :, 0], i1[:, :, 1], i0[:, :, 2], c]
        v011 = lut[i0[:, :, 0], i1[:, :, 1], i1[:, :, 2], c]
        v100 = lut[i1[:, :, 0], i0[:, :, 1], i0[:, :, 2], c]
        v101 = lut[i1[:, :, 0], i0[:, :, 1], i1[:, :, 2], c]
        v110 = lut[i1[:, :, 0], i1[:, :, 1], i0[:, :, 2], c]
        v111 = lut[i1[:, :, 0], i1[:, :, 1], i1[:, :, 2], c]
        fx, fy, fz = frac[:, :, 0], frac[:, :, 1], frac[:, :, 2]
        interp = (v000 * (1-fx) * (1-fy) * (1-fz) + v001 * (1-fx) * (1-fy) * fz +
                  v010 * (1-fx) * fy * (1-fz) + v011 * (1-fx) * fy * fz +
                  v100 * fx * (1-fy) * (1-fz) + v101 * fx * (1-fy) * fz +
                  v110 * fx * fy * (1-fz) + v111 * fx * fy * fz)
        result[:, :, c] = interp
    return Image.fromarray(np.clip(result * 255, 0, 255).astype(np.uint8))

def solarize(img: Image.Image, threshold: int = 128) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.uint8)
    mask = arr > threshold
    arr[mask] = 255 - arr[mask]
    return Image.fromarray(arr)

def posterize(img: Image.Image, bits: int = 4) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.uint8)
    factor = 2 ** (8 - bits)
    arr = (arr // factor) * factor + factor // 2
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def invert(img: Image.Image) -> Image.Image:
    return Image.fromarray(255 - np.array(img.convert('RGB')))
