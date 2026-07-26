from PIL import Image
from rembg import remove as rembg_remove
from rembg.session_factory import new_session
import numpy as np

_session = None

def _get_session():
    global _session
    if _session is None:
        _session = new_session("u2net")
    return _session

def remove_background(img: Image.Image, alpha_matting: bool = False,
                      alpha_matting_foreground_threshold: int = 240,
                      alpha_matting_background_threshold: int = 10) -> Image.Image:
    session = _get_session()
    result = rembg_remove(
        img,
        session=session,
        alpha_matting=alpha_matting,
        alpha_matting_foreground_threshold=alpha_matting_foreground_threshold,
        alpha_matting_background_threshold=alpha_matting_background_threshold,
    )
    return result

def remove_background_simple(img: Image.Image) -> Image.Image:
    session = _get_session()
    result = rembg_remove(img, session=session)
    return result

def get_foreground(img: Image.Image) -> Image.Image:
    result = remove_background(img)
    return result

def create_background_mask(img: Image.Image) -> Image.Image:
    result = remove_background(img)
    if result.mode == 'RGBA':
        alpha = result.split()[3]
        mask = Image.fromarray(np.array(alpha))
        return mask
    return result.convert('L')

def replace_background(img: Image.Image, background: Image.Image) -> Image.Image:
    fg = remove_background(img)
    if fg.mode != 'RGBA':
        fg = fg.convert('RGBA')
    bg = background.copy()
    bg = bg.resize(fg.size, Image.LANCZOS)
    if bg.mode != 'RGBA':
        bg = bg.convert('RGBA')
    result = Image.new('RGBA', fg.size, (0, 0, 0, 0))
    result.paste(bg, (0, 0))
    result.paste(fg, (0, 0), fg)
    return result
