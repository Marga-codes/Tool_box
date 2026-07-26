from PIL import Image
import numpy as np

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils.download_util import load_file_from_url
    from realesrgan import RealESRGANer
    HAS_REAL_ESRGAN = True
except ImportError:
    HAS_REAL_ESRGAN = False

_upsampler_x2 = None
_upsampler_x4 = None

def _get_upsampler(scale: int = 4):
    global _upsampler_x2, _upsampler_x4
    if not HAS_REAL_ESRGAN:
        return None
    if scale == 2 and _upsampler_x2 is not None:
        return _upsampler_x2
    if scale == 4 and _upsampler_x4 is not None:
        return _upsampler_x4
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
    model_path = None
    if scale == 4:
        model_path = str(load_file_from_url(
            url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
            model_dir='weights/real_esrgan', progress=True, file_name='RealESRGAN_x4plus.pth'))
    elif scale == 2:
        model_path = str(load_file_from_url(
            url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
            model_dir='weights/real_esrgan', progress=True, file_name='RealESRGAN_x2plus.pth'))
    if model_path is None:
        return None
    upsampler = RealESRGANer(
        scale=scale, model_path=model_path, model=model,
        tile=0, tile_pad=10, pre_pad=0, half=False,
    )
    if scale == 2:
        _upsampler_x2 = upsampler
    else:
        _upsampler_x4 = upsampler
    return upsampler

def upscale(img: Image.Image, scale: int = 4) -> Image.Image:
    upsampler = _get_upsampler(scale)
    if upsampler is None:
        w, h = img.size
        return img.resize((w * scale, h * scale), Image.LANCZOS)
    arr = np.array(img.convert('RGB'))
    output, _ = upsampler.enhance(arr, outscale=scale)
    return Image.fromarray(output)

def upscale_x2(img: Image.Image) -> Image.Image:
    return upscale(img, 2)

def upscale_x4(img: Image.Image) -> Image.Image:
    return upscale(img, 4)

def smart_resize(img: Image.Image, target_width: int, target_height: int) -> Image.Image:
    upscaled = upscale(img, 4)
    return upscaled.resize((target_width, target_height), Image.LANCZOS)
