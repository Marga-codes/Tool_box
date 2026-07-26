import numpy as np
from PIL import Image, ImageFilter
import cv2
from typing import Tuple, Optional


def gaussian_blur(img: Image.Image, radius: float = 5.0) -> Image.Image:
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        blurred = Image.merge('RGB', (r, g, b)).filter(ImageFilter.GaussianBlur(radius=radius))
        return Image.merge('RGBA', (*blurred.split(), a))
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def bilateral_blur(img: Image.Image, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> Image.Image:
    if img.mode == 'RGBA':
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        blurred = cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)
        alpha = arr[:, :, 3]
        result = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
        return Image.fromarray(np.dstack([result, alpha]), 'RGBA')
    arr = np.array(img.convert('RGB'))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    blurred = cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)
    return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))

def motion_blur(img: Image.Image, size: int = 15, angle: float = 0.0) -> Image.Image:
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    cos_a = np.cos(np.radians(angle))
    sin_a = np.sin(np.radians(angle))
    for i in range(size):
        x = int(center + (i - center) * cos_a)
        y = int(center + (i - center) * sin_a)
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    kernel /= kernel.sum() if kernel.sum() > 0 else 1.0
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = Image.merge('RGB', (r, g, b))
        arr = np.array(rgb)
        blurred = cv2.filter2D(arr, -1, kernel)
        return Image.merge('RGBA', (Image.fromarray(blurred), a))
    arr = np.array(img.convert('RGB'))
    blurred = cv2.filter2D(arr, -1, kernel)
    return Image.fromarray(blurred)

def lens_blur(img: Image.Image, radius: int = 5) -> Image.Image:
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), dtype=np.float32)
    kernel /= kernel.sum()
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = Image.merge('RGB', (r, g, b))
        arr = np.array(rgb)
        blurred = cv2.filter2D(arr, -1, kernel)
        return Image.merge('RGBA', (Image.fromarray(blurred), a))
    arr = np.array(img.convert('RGB'))
    blurred = cv2.filter2D(arr, -1, kernel)
    return Image.fromarray(blurred)

def sharpen(img: Image.Image, amount: float = 1.0) -> Image.Image:
    kernel = np.array([
        [0, -1, 0],
        [-1, 5 + amount, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = Image.merge('RGB', (r, g, b))
        arr = np.array(rgb, dtype=np.float32)
        sharpened = cv2.filter2D(arr, -1, kernel)
        return Image.merge('RGBA', (Image.fromarray(np.clip(sharpened, 0, 255).astype(np.uint8)), a))
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    sharpened = cv2.filter2D(arr, -1, kernel)
    return Image.fromarray(np.clip(sharpened, 0, 255).astype(np.uint8))

def unsharp_mask(img: Image.Image, radius: float = 5.0, percent: int = 150, threshold: int = 0) -> Image.Image:
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))

def edge_detect_canny(img: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    arr = np.array(img.convert('L'))
    edges = cv2.Canny(arr, low, high)
    return Image.fromarray(edges)

def edge_detect_sobel(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert('L'), dtype=np.float32)
    sobelx = cv2.Sobel(arr, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(arr, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    return Image.fromarray(magnitude)

def edge_detect_laplacian(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert('L'), dtype=np.float32)
    laplacian = cv2.Laplacian(arr, cv2.CV_32F)
    magnitude = np.abs(laplacian)
    magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
    return Image.fromarray(magnitude)

def emboss(img: Image.Image, strength: float = 1.0) -> Image.Image:
    kernel = np.array([
        [-2, -1, 0],
        [-1,  1, 1],
        [ 0,  1, 2]
    ], dtype=np.float32) * strength
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = Image.merge('RGB', (r, g, b))
        arr = np.array(rgb, dtype=np.float32)
        embossed = cv2.filter2D(arr, -1, kernel + 128)
        return Image.merge('RGBA', (Image.fromarray(np.clip(embossed, 0, 255).astype(np.uint8)), a))
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    embossed = cv2.filter2D(arr, -1, kernel + 128)
    return Image.fromarray(np.clip(embossed, 0, 255).astype(np.uint8))

def custom_convolution(img: Image.Image, kernel: np.ndarray) -> Image.Image:
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        rgb = Image.merge('RGB', (r, g, b))
        arr = np.array(rgb, dtype=np.float32)
        result = cv2.filter2D(arr, -1, kernel.astype(np.float32))
        return Image.merge('RGBA', (Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)), a))
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    result = cv2.filter2D(arr, -1, kernel.astype(np.float32))
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

def denoise(img: Image.Image, h: float = 10.0) -> Image.Image:
    if img.mode == 'RGBA':
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
        rgb = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
        alpha = arr[:, :, 3]
        return Image.fromarray(np.dstack([rgb, alpha]), 'RGBA')
    arr = np.array(img.convert('RGB'))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    return Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))

def pixelate(img: Image.Image, block_size: int = 8) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, w // block_size), max(1, h // block_size)), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST)

def vignette(img: Image.Image, strength: float = 0.5) -> Image.Image:
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    rows, cols = arr.shape[:2]
    X = cv2.getGaussianKernel(cols, cols * 0.5)
    Y = cv2.getGaussianKernel(rows, rows * 0.5)
    mask = Y * X.T
    mask = mask / mask.max()
    mask = 1.0 - (1.0 - mask) * strength
    arr *= mask[:, :, np.newaxis]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def oil_painting(img: Image.Image, size: int = 7, dynRatio: int = 1) -> Image.Image:
    if img.mode == 'RGBA':
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        painted = cv2.stylization(bgr, sigma_s=60, sigma_r=0.07)
        rgb = cv2.cvtColor(painted, cv2.COLOR_BGR2RGB)
        alpha = arr[:, :, 3]
        return Image.fromarray(np.dstack([rgb, alpha]), 'RGBA')
    arr = np.array(img.convert('RGB'))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    painted = cv2.stylization(bgr, sigma_s=60, sigma_r=0.07)
    return Image.fromarray(cv2.cvtColor(painted, cv2.COLOR_BGR2RGB))

def cartoon(img: Image.Image) -> Image.Image:
    if img.mode == 'RGBA':
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        cartoon_img = cv2.stylization(bgr, sigma_s=150, sigma_r=0.25)
        rgb = cv2.cvtColor(cartoon_img, cv2.COLOR_BGR2RGB)
        alpha = arr[:, :, 3]
        return Image.fromarray(np.dstack([rgb, alpha]), 'RGBA')
    arr = np.array(img.convert('RGB'))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cartoon_img = cv2.stylization(bgr, sigma_s=150, sigma_r=0.25)
    return Image.fromarray(cv2.cvtColor(cartoon_img, cv2.COLOR_BGR2RGB))

def sketch(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert('L'))
    inv = 255 - arr
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch_img = cv2.divide(arr, 255 - blur, scale=256)
    return Image.fromarray(sketch_img)
