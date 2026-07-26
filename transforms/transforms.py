import numpy as np
from PIL import Image, ImageFilter, ImageTransform
import cv2
import math

RESIZE_DOWN = Image.LANCZOS
RESIZE_UP = Image.LANCZOS

def resize(img: Image.Image, width: int, height: int, maintain_aspect: bool = True) -> Image.Image:
    if maintain_aspect:
        ratio = min(width / img.width, height / img.height)
        new_w = int(img.width * ratio)
        new_h = int(img.height * ratio)
    else:
        new_w, new_h = width, height
    method = RESIZE_DOWN if new_w < img.width or new_h < img.height else RESIZE_UP
    return img.resize((new_w, new_h), method)

def resize_exact(img: Image.Image, width: int, height: int) -> Image.Image:
    method = RESIZE_DOWN if width < img.width or height < img.height else RESIZE_UP
    return img.resize((width, height), method)

def resize_by_factor(img: Image.Image, factor: float) -> Image.Image:
    new_w = int(img.width * factor)
    new_h = int(img.height * factor)
    method = RESIZE_DOWN if factor < 1.0 else RESIZE_UP
    return img.resize((new_w, new_h), method)

def rotate(img: Image.Image, angle: float, expand: bool = True, fill_color=(0, 0, 0, 0)) -> Image.Image:
    return img.rotate(-angle, expand=expand, resample=Image.BICUBIC, fillcolor=fill_color)

def rotate_90(img: Image.Image, times: int = 1) -> Image.Image:
    k = times % 4
    return img.rotate(-90 * k, expand=True)

def flip_horizontal(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def flip_vertical(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_TOP_BOTTOM)

def crop(img: Image.Image, left: int, top: int, right: int, bottom: int) -> Image.Image:
    left = max(0, min(left, img.width))
    top = max(0, min(top, img.height))
    right = max(0, min(right, img.width))
    bottom = max(0, min(bottom, img.height))
    return img.crop((left, top, right, bottom))

def crop_center(img: Image.Image, width: int, height: int) -> Image.Image:
    left = (img.width - width) // 2
    top = (img.height - height) // 2
    return crop(img, left, top, left + width, top + height)

def crop_to_square(img: Image.Image) -> Image.Image:
    side = min(img.width, img.height)
    return crop_center(img, side, side)

def perspective_transform(img: Image.Image, coeffs) -> Image.Image:
    if img.mode == 'RGBA':
        r, g, b, a = img.split()
        channels = [r, g, b, a]
    else:
        channels = img.convert('RGB').split()
    result_channels = []
    for ch in channels:
        arr = np.array(ch)
        warped = cv2.warpPerspective(arr, np.array(coeffs, dtype=np.float32), (img.width, img.height))
        result_channels.append(Image.fromarray(warped))
    if len(result_channels) == 4:
        return Image.merge('RGBA', result_channels)
    return Image.merge('RGB', result_channels)

def affine_transform(img: Image.Image, src_points, dst_points) -> Image.Image:
    src = np.float32(src_points)
    dst = np.float32(dst_points)
    matrix = cv2.getAffineTransform(src, dst)
    if img.mode == 'RGBA':
        arr = np.array(img)
        warped = cv2.warpAffine(arr, matrix, (img.width, img.height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    else:
        arr = to_cv2_safe(img)
        warped = cv2.warpAffine(arr, matrix, (img.width, img.height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(warped)

def shear(img: Image.Image, shear_x: float = 0.0, shear_y: float = 0.0) -> Image.Image:
    coeffs = [1, shear_x, 0, shear_y, 1, 0]
    return img.transform(img.size, Image.AFFINE, coeffs, resample=Image.LANCZOS)

def perspective_shift(img: Image.Image, shift_x: float = 0.0, shift_y: float = 0.0) -> Image.Image:
    w, h = img.size
    dx = shift_x * w
    dy = shift_y * h
    coeffs = [
        1.0, dx / w, 0,
        dy / h, 1.0, 0,
        dx / (w * h) if h else 0, dy / (w * h) if w else 0, 1.0
    ]
    return img.transform(img.size, Image.PERSPECTIVE, coeffs, resample=Image.LANCZOS)

def straighten(img: Image.Image, angle: float) -> Image.Image:
    return rotate(img, angle, expand=False, fill_color=(0, 0, 0, 0))

def thumbnail(img: Image.Image, width: int, height: int) -> Image.Image:
    thumb = img.copy()
    thumb.thumbnail((width, height), Image.LANCZOS)
    return thumb

def pad_to_ratio(img: Image.Image, target_width: int, target_height: int, fill_color=(0, 0, 0, 0)) -> Image.Image:
    ratio_w = target_width / img.width
    ratio_h = target_height / img.height
    ratio = min(ratio_w, ratio_h)
    new_w = int(img.width * ratio)
    new_h = int(img.height * ratio)
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new(resized.mode, (target_width, target_height), fill_color)
    offset_x = (target_width - new_w) // 2
    offset_y = (target_height - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def to_cv2_safe(img: Image.Image) -> np.ndarray:
    if img.mode == 'RGBA':
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    return cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
