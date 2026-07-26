import numpy as np
from PIL import Image, ImageOps
import cv2
import os

SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}

def load_image(path: str) -> Image.Image:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Imagen no encontrada: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Formato no soportado: {ext}")
    img = Image.open(path)
    if img.mode == 'P':
        img = img.convert('RGBA')
    elif img.mode not in ('RGB', 'RGBA'):
        img = img.convert('RGB')
    return img

def save_image(img: Image.Image, path: str, quality: int = 95) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jpg', '.jpeg'):
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        img.save(path, 'JPEG', quality=quality)
    elif ext == '.png':
        img.save(path, 'PNG', optimize=True)
    elif ext == '.webp':
        img.save(path, 'WEBP', quality=quality)
    elif ext in ('.bmp', '.tiff', '.tif'):
        img.save(path)
    else:
        raise ValueError(f"Formato de guardado no soportado: {ext}")
    return path

def to_cv2(img: Image.Image) -> np.ndarray:
    if img.mode == 'RGBA':
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    elif img.mode == 'RGB':
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    elif img.mode == 'L':
        return np.array(img)
    return cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)

def to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr, mode='L')
    if arr.shape[2] == 4:
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA), mode='RGBA')
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), mode='RGB')

def to_float32(img: Image.Image) -> np.ndarray:
    arr = np.array(img, dtype=np.float32)
    if arr.max() > 1.0:
        arr /= 255.0
    return arr

def from_float32(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode='L')
    return Image.fromarray(arr, mode='RGB')

def get_image_info(img: Image.Image) -> dict:
    return {
        'width': img.width,
        'height': img.height,
        'mode': img.mode,
        'format': img.format or 'N/A',
        'size': f"{img.width}x{img.height}",
    }

def clone_image(img: Image.Image) -> Image.Image:
    return img.copy()

def split_alpha(img: Image.Image):
    if img.mode == 'RGBA':
        rgb = img.convert('RGB')
        alpha = img.split()[3]
        return rgb, alpha
    return img, None

def merge_alpha(rgb: Image.Image, alpha: Image.Image) -> Image.Image:
    if alpha is None:
        return rgb
    r, g, b = rgb.split()
    return Image.merge('RGBA', (r, g, b, alpha))

def ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != 'RGB':
        return img.convert('RGB')
    return img

def ensure_rgba(img: Image.Image) -> Image.Image:
    if img.mode != 'RGBA':
        return img.convert('RGBA')
    return img

def create_checkerboard(width: int, height: int, square_size: int = 10) -> Image.Image:
    checker = Image.new('RGBA', (width, height), (255, 255, 255, 255))
    pixels = checker.load()
    for y in range(height):
        for x in range(width):
            if ((x // square_size) + (y // square_size)) % 2 == 0:
                pixels[x, y] = (200, 200, 200, 255)
            else:
                pixels[x, y] = (255, 255, 255, 255)
    return checker
