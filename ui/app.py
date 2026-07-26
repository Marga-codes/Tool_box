import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
import sys
import os
import gc
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.image_handler import load_image, save_image, to_cv2, to_pil
from core.state_manager import StateManager
from transforms.transforms import (
    resize, rotate, flip_horizontal, flip_vertical,
    crop, crop_center, crop_to_square, shear, resize_by_factor,
)
from color.color_adjustments import (
    adjust_brightness, adjust_contrast, adjust_saturation,
    adjust_hue, adjust_temperature, adjust_gamma, adjust_exposure,
    adjust_highlights, adjust_shadows, adjust_clarity, adjust_tint,
    posterize, solarize, invert,
)
from filters.filters import (
    gaussian_blur, bilateral_blur, motion_blur,
    sharpen, unsharp_mask,
    edge_detect_canny, edge_detect_sobel, edge_detect_laplacian,
    emboss, denoise, pixelate, vignette, cartoon, sketch,
)
from ai.background import remove_background, replace_background, create_background_mask
from ai.upscaling import upscale

_css = """
body { background-color: #1a1a2e; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; }
.gradio-container { max-width: 1200px !important; margin: auto !important; }
h1 { text-align: center; color: #e94560 !important; font-size: 2.5em !important; margin-bottom: 0.1em !important; }
h2 { color: #e94560 !important; font-size: 1.3em !important; }
h3 { color: #0f3460 !important; background: #e94560 !important; padding: 8px 16px !important; border-radius: 8px !important; }
.gr-button-primary { background: #e94560 !important; border: none !important; color: white !important; font-weight: bold !important; }
.gr-button-primary:hover { background: #c73652 !important; }
.gr-button-secondary { background: #0f3460 !important; border: none !important; color: white !important; }
.gr-button-secondary:hover { background: #16213e !important; }
.gr-tab-nav { background: #16213e !important; }
.gr-tab-nav button { color: #e0e0e0 !important; }
.gr-tab-nav button.selected { background: #e94560 !important; color: white !important; border-radius: 8px 8px 0 0 !important; }
.gr-box { border: 1px solid #0f3460 !important; border-radius: 8px !important; }
input[type="range"] { accent-color: #e94560 !important; }
.footer { text-align: center; color: #666; padding: 10px; font-size: 0.85em; }
"""

_state = StateManager(max_history=50)


def _get_current():
    if _state.current is None:
        raise gr.Error("No hay imagen cargada. Sube una imagen primero.")
    return _state.current

def _safe_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"Error: {str(e)}")

def _apply_and_push(result: Image.Image):
    _state.push(result)
    return result

def _memory_cleanup():
    gc.collect()

def load_img(file):
    if file is None:
        return None, "No hay imagen"
    img = load_image(file.name if hasattr(file, 'name') else file)
    _state.reset()
    _state.push(img)
    info = f"{img.width}x{img.height} | {img.mode}"
    return img, info

def undo():
    img = _state.undo()
    if img is None:
        return _state.current, "Nada que deshacer"
    return img, f"Undo | {_state.history_size()['undo']} undo, {_state.history_size()['redo']} redo"

def redo():
    img = _state.redo()
    if img is None:
        return _state.current, "Nada que rehacer"
    return img, f"Redo | {_state.history_size()['undo']} undo, {_state.history_size()['redo']} redo"

def do_resize(img, w, h):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(resize(img, int(w), int(h)))

def do_rotate(img, angle):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(rotate(img, angle))

def do_flip_h(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(flip_horizontal(img))

def do_flip_v(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(flip_vertical(img))

def do_crop(img, x1, y1, x2, y2):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(crop(img, int(x1), int(y1), int(x2), int(y2)))

def do_shear(img, sx, sy):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(shear(img, sx, sy))

def do_brightness(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_brightness(img, val))

def do_contrast(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_contrast(img, val))

def do_saturation(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_saturation(img, val))

def do_hue(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_hue(img, val))

def do_temperature(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_temperature(img, val))

def do_tint(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_tint(img, val))

def do_gamma(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_gamma(img, val))

def do_exposure(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_exposure(img, val))

def do_highlights(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_highlights(img, val))

def do_shadows(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_shadows(img, val))

def do_clarity(img, val):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(adjust_clarity(img, val))

def do_solarize(img, threshold):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(solarize(img, int(threshold)))

def do_posterize(img, bits):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(posterize(img, int(bits)))

def do_invert(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(invert(img))

def do_gaussian_blur(img, radius):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(gaussian_blur(img, radius))

def do_bilateral_blur(img, d):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(bilateral_blur(img, int(d)))

def do_motion_blur(img, size, angle):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(motion_blur(img, int(size), angle))

def do_sharpen(img, amount):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(sharpen(img, amount))

def do_unsharp(img, radius, percent, threshold):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(unsharp_mask(img, radius, int(percent), int(threshold)))

def do_edge_canny(img, low, high):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(edge_detect_canny(img, int(low), int(high)))

def do_edge_sobel(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(edge_detect_sobel(img))

def do_edge_laplacian(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(edge_detect_laplacian(img))

def do_emboss(img, strength):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(emboss(img, strength))

def do_denoise(img, h):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(denoise(img, h))

def do_pixelate(img, block):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(pixelate(img, int(block)))

def do_vignette(img, strength):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(vignette(img, strength))

def do_cartoon(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(cartoon(img))

def do_sketch(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    return _apply_and_push(sketch(img))

def do_remove_bg(img):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    result = remove_background(img)
    return _apply_and_push(result)

def do_upscale(img, scale):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    result = upscale(img, int(scale))
    return _apply_and_push(result)

def _apply_color_all(img, bright, contr, sat, hue_v, temp, tint_v, gamma_v, exp):
    if img is None:
        raise gr.Error("Carga una imagen primero")
    result = img
    if bright != 0:
        result = adjust_brightness(result, bright)
    if contr != 0:
        result = adjust_contrast(result, contr)
    if sat != 0:
        result = adjust_saturation(result, sat)
    if hue_v != 0:
        result = adjust_hue(result, hue_v)
    if temp != 0:
        result = adjust_temperature(result, temp)
    if tint_v != 0:
        result = adjust_tint(result, tint_v)
    if gamma_v != 1.0:
        result = adjust_gamma(result, gamma_v)
    if exp != 0:
        result = adjust_exposure(result, exp)
    return _apply_and_push(result)


def create_app():
    with gr.Blocks(title="ImageForge") as app:
        gr.Markdown("# ImageForge — Editor de Imagen de Alto Nivel")

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Imagen", type="pil", height=400)
                file_input = gr.File(label="Cargar imagen", file_types=["image/*"])
                info_display = gr.Textbox(label="Info", interactive=False, value="Sin imagen")
            with gr.Column(scale=1):
                output_image = gr.Image(label="Resultado", type="pil", height=400)
                with gr.Row():
                    undo_btn = gr.Button("Deshacer", variant="secondary", size="sm")
                    redo_btn = gr.Button("Rehacer", variant="secondary", size="sm")

        file_input.change(fn=load_img, inputs=[file_input], outputs=[input_image, info_display])
        undo_btn.click(fn=undo, outputs=[input_image, info_display])
        redo_btn.click(fn=redo, outputs=[input_image, info_display])

        with gr.Tabs():
            # ===== TAB: Transformar =====
            with gr.Tab("Transformar"):
                gr.Markdown("### Geometria y Escalado")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Redimensionar**")
                        resize_w = gr.Slider(1, 4096, value=512, step=1, label="Ancho")
                        resize_h = gr.Slider(1, 4096, value=512, step=1, label="Alto")
                        resize_btn = gr.Button("Redimensionar", variant="primary")
                    with gr.Column():
                        gr.Markdown("**Rotar**")
                        rotate_angle = gr.Slider(-360, 360, value=0, step=1, label="Angulo")
                        rotate_btn = gr.Button("Rotar", variant="primary")
                with gr.Row():
                    flip_h_btn = gr.Button("Voltear Horizontal")
                    flip_v_btn = gr.Button("Voltear Vertical")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Recortar**")
                        crop_x1 = gr.Slider(0, 4096, value=0, step=1, label="X1")
                        crop_y1 = gr.Slider(0, 4096, value=0, step=1, label="Y1")
                        crop_x2 = gr.Slider(0, 4096, value=256, step=1, label="X2")
                        crop_y2 = gr.Slider(0, 4096, value=256, step=1, label="Y2")
                        crop_btn = gr.Button("Recortar", variant="primary")
                    with gr.Column():
                        gr.Markdown("**Shear (Cizallamiento)**")
                        shear_x = gr.Slider(-1.0, 1.0, value=0.0, step=0.05, label="Shear X")
                        shear_y = gr.Slider(-1.0, 1.0, value=0.0, step=0.05, label="Shear Y")
                        shear_btn = gr.Button("Aplicar Shear", variant="primary")

                resize_btn.click(fn=do_resize, inputs=[input_image, resize_w, resize_h], outputs=[output_image])
                rotate_btn.click(fn=do_rotate, inputs=[input_image, rotate_angle], outputs=[output_image])
                flip_h_btn.click(fn=do_flip_h, inputs=[input_image], outputs=[output_image])
                flip_v_btn.click(fn=do_flip_v, inputs=[input_image], outputs=[output_image])
                crop_btn.click(fn=do_crop, inputs=[input_image, crop_x1, crop_y1, crop_x2, crop_y2], outputs=[output_image])
                shear_btn.click(fn=do_shear, inputs=[input_image, shear_x, shear_y], outputs=[output_image])

            # ===== TAB: Color =====
            with gr.Tab("Color"):
                gr.Markdown("### Ajustes de Color y Tono")
                with gr.Row():
                    with gr.Column():
                        bright_slider = gr.Slider(-100, 100, value=0, label="Brillo")
                        contr_slider = gr.Slider(-100, 100, value=0, label="Contraste")
                        sat_slider = gr.Slider(-100, 100, value=0, label="Saturacion")
                        hue_slider = gr.Slider(-180, 180, value=0, label="Matiz (Hue)")
                    with gr.Column():
                        temp_slider = gr.Slider(-100, 100, value=0, label="Temperatura")
                        tint_slider = gr.Slider(-100, 100, value=0, label="Tinte")
                        gamma_slider = gr.Slider(0.1, 3.0, value=1.0, step=0.05, label="Gamma")
                        exp_slider = gr.Slider(-100, 100, value=0, label="Exposicion")
                with gr.Row():
                    with gr.Column():
                        high_slider = gr.Slider(-100, 100, value=0, label="Altas luces")
                        shadow_slider = gr.Slider(-100, 100, value=0, label="Sombras")
                    with gr.Column():
                        clarity_slider = gr.Slider(-100, 100, value=0, label="Claridad")
                apply_color_btn = gr.Button("Aplicar Color", variant="primary")
                with gr.Row():
                    solarize_btn = gr.Button("Solarizar")
                    posterize_btn = gr.Button("Posterizar")
                    invert_btn = gr.Button("Invertir")
                solar_thresh = gr.Slider(0, 255, value=128, label="Umbral Solarizar")
                post_bits = gr.Slider(2, 8, value=4, step=1, label="Bits Posterizar")

                apply_color_btn.click(
                    fn=_apply_color_all,
                    inputs=[input_image, bright_slider, contr_slider, sat_slider,
                            hue_slider, temp_slider, tint_slider, gamma_slider, exp_slider],
                    outputs=[output_image])
                solarize_btn.click(fn=do_solarize, inputs=[input_image, solar_thresh], outputs=[output_image])
                posterize_btn.click(fn=do_posterize, inputs=[input_image, post_bits], outputs=[output_image])
                invert_btn.click(fn=do_invert, inputs=[input_image], outputs=[output_image])

            # ===== TAB: Filtros =====
            with gr.Tab("Filtros"):
                gr.Markdown("### Filtros Creativos y de Procesamiento")
                with gr.Accordion("Desenfoque", open=True):
                    with gr.Row():
                        blur_type = gr.Radio(["Gaussiano", "Bilateral", "Motion"], value="Gaussiano", label="Tipo")
                        blur_radius = gr.Slider(0.5, 20.0, value=5.0, step=0.5, label="Radio/Intensidad")
                    with gr.Row():
                        motion_size = gr.Slider(3, 50, value=15, step=2, label="Motion Tamaño")
                        motion_angle = gr.Slider(0, 360, value=0, step=5, label="Motion Angulo")
                    blur_btn = gr.Button("Aplicar Desenfoque", variant="primary")
                with gr.Accordion("Nitidez", open=False):
                    with gr.Row():
                        sharp_amount = gr.Slider(0.0, 5.0, value=1.0, step=0.1, label="Cantidad")
                    with gr.Row():
                        sharp_btn = gr.Button("Enfocar", variant="primary")
                        unsharp_btn = gr.Button("Unsharp Mask", variant="primary")
                with gr.Accordion("Deteccion de Bordes", open=False):
                    with gr.Row():
                        edge_type = gr.Radio(["Canny", "Sobel", "Laplacian"], value="Canny", label="Tipo")
                        canny_low = gr.Slider(0, 255, value=100, label="Canny Low")
                        canny_high = gr.Slider(0, 255, value=200, label="Canny High")
                    edge_btn = gr.Button("Detectar Bordes", variant="primary")
                with gr.Accordion("Efectos Creativos", open=False):
                    with gr.Row():
                        emboss_strength = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Relieve Fuerza")
                    with gr.Row():
                        emboss_btn = gr.Button("Relieve")
                        cartoon_btn = gr.Button("Cartoon")
                        sketch_btn = gr.Button("Boceto")
                    with gr.Row():
                        denoise_btn = gr.Button("Denoise")
                        pixelate_btn = gr.Button("Pixelar")
                        vignette_btn = gr.Button("Viñeta")
                    denoise_h = gr.Slider(1, 30, value=10, label="Denoise H")
                    pixel_block = gr.Slider(2, 32, value=8, label="Pixelar Block")
                    vig_str = gr.Slider(0.0, 2.0, value=0.5, step=0.1, label="Viñeta Fuerza")

                def _apply_blur(img, btype, radius, msize, mangle):
                    if img is None:
                        raise gr.Error("Carga una imagen primero")
                    if btype == "Gaussiano":
                        return _apply_and_push(gaussian_blur(img, radius))
                    elif btype == "Bilateral":
                        return _apply_and_push(bilateral_blur(img, int(radius)))
                    else:
                        return _apply_and_push(motion_blur(img, int(msize), mangle))

                blur_btn.click(fn=_apply_blur, inputs=[input_image, blur_type, blur_radius, motion_size, motion_angle], outputs=[output_image])
                sharp_btn.click(fn=do_sharpen, inputs=[input_image, sharp_amount], outputs=[output_image])
                unsharp_btn.click(fn=do_unsharp, inputs=[input_image, blur_radius, gr.Number(value=150), gr.Number(value=0)], outputs=[output_image])

                def _apply_edge(img, etype, low, high):
                    if img is None:
                        raise gr.Error("Carga una imagen primero")
                    if etype == "Canny":
                        return _apply_and_push(edge_detect_canny(img, int(low), int(high)))
                    elif etype == "Sobel":
                        return _apply_and_push(edge_detect_sobel(img))
                    else:
                        return _apply_and_push(edge_detect_laplacian(img))

                edge_btn.click(fn=_apply_edge, inputs=[input_image, edge_type, canny_low, canny_high], outputs=[output_image])
                emboss_btn.click(fn=do_emboss, inputs=[input_image, emboss_strength], outputs=[output_image])
                cartoon_btn.click(fn=do_cartoon, inputs=[input_image], outputs=[output_image])
                sketch_btn.click(fn=do_sketch, inputs=[input_image], outputs=[output_image])
                denoise_btn.click(fn=do_denoise, inputs=[input_image, denoise_h], outputs=[output_image])
                pixelate_btn.click(fn=do_pixelate, inputs=[input_image, pixel_block], outputs=[output_image])
                vignette_btn.click(fn=do_vignette, inputs=[input_image, vig_str], outputs=[output_image])

            # ===== TAB: IA =====
            with gr.Tab("IA"):
                gr.Markdown("### Inteligencia Artificial")
                with gr.Accordion("Eliminar Fondo", open=True):
                    rm_bg_btn = gr.Button("Eliminar Fondo", variant="primary")
                with gr.Accordion("Super-Resolucion (Upscaling)", open=False):
                    with gr.Row():
                        upscale_type = gr.Radio(["x2", "x4"], value="x4", label="Escala")
                        upscale_btn = gr.Button("Escalar", variant="primary")
                with gr.Accordion("Inpainting", open=False):
                    gr.Markdown("Sube una imagen con mascara para inpainting. Requiere modelo Stable Diffusion (descarga automatica ~4GB).")
                    inpaint_prompt = gr.Textbox(label="Prompt", placeholder="Descripcion de lo que generar...")
                    inpaint_btn = gr.Button("Inpaint", variant="primary")

                rm_bg_btn.click(fn=do_remove_bg, inputs=[input_image], outputs=[output_image])

                def _do_upscale(img, scale):
                    if img is None:
                        raise gr.Error("Carga una imagen primero")
                    s = 2 if scale == "x2" else 4
                    return _apply_and_push(upscale(img, s))

                upscale_btn.click(fn=_do_upscale, inputs=[input_image, upscale_type], outputs=[output_image])
                inpaint_btn.click(fn=lambda img, p: gr.Info("Inpainting requiere modelo SD. Disponible cuando diffusers funcione."),
                                 inputs=[input_image, inpaint_prompt], outputs=[])

            # ===== TAB: Exportar =====
            with gr.Tab("Exportar"):
                gr.Markdown("### Guardar Imagen")
                with gr.Row():
                    with gr.Column():
                        save_format = gr.Radio(["PNG", "JPEG", "WEBP", "BMP", "TIFF"], value="PNG", label="Formato")
                        save_quality = gr.Slider(1, 100, value=95, label="Calidad (JPEG/WEBP)")
                        save_path = gr.Textbox(label="Nombre de archivo", value="output", placeholder="output")
                    with gr.Column():
                        save_status = gr.Textbox(label="Estado", interactive=False)
                        save_btn = gr.Button("Guardar Imagen", variant="primary", size="lg")
                        download_file = gr.File(label="Descargar", visible=False)

                def _do_export(img, fmt, quality, filename):
                    if img is None:
                        raise gr.Error("No hay imagen para guardar")
                    if not filename:
                        raise gr.Error("Escribe un nombre de archivo")
                    ext_map = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tiff"}
                    ext = ext_map.get(fmt, ".png")
                    if not filename.endswith(ext):
                        filename = filename + ext
                    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exports")
                    os.makedirs(save_dir, exist_ok=True)
                    filepath = os.path.join(save_dir, filename)
                    save_image(img, filepath, int(quality))
                    return f"Guardado: {filepath}", filepath

                save_btn.click(
                    fn=_do_export,
                    inputs=[output_image, save_format, save_quality, save_path],
                    outputs=[save_status, download_file]
                )

        gr.Markdown("---")
        gr.Markdown("*ImageForge — Editor de imagen de alto nivel con IA*")

    return app
