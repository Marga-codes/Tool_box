from PIL import Image
import numpy as np
import cv2

_model = None
_model_name = "yolov8n-seg.pt"

def _get_model():
    global _model
    if _model is not None:
        return _model
    try:
        from ultralytics import YOLO
        _model = YOLO(_model_name)
        return _model
    except Exception:
        return None

def detect_objects(img: Image.Image, confidence: float = 0.5) -> list[dict]:
    model = _get_model()
    if model is None:
        return []
    results = model(img, conf=confidence, verbose=False)
    detections = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = r.names.get(cls, f"class_{cls}")
                detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': conf,
                    'class': cls,
                    'name': name,
                })
    return detections

def segment_objects(img: Image.Image, confidence: float = 0.5) -> list[dict]:
    model = _get_model()
    if model is None:
        return []
    results = model(img, conf=confidence, verbose=False)
    segments = []
    for r in results:
        if r.masks is not None:
            for i, mask in enumerate(r.masks.data):
                mask_arr = (mask.cpu().numpy() * 255).astype(np.uint8)
                mask_img = Image.fromarray(mask_arr, mode='L')
                cls = int(r.boxes.cls[i])
                name = r.names.get(cls, f"class_{cls}")
                conf = float(r.boxes.conf[i])
                segments.append({
                    'mask': mask_img,
                    'name': name,
                    'confidence': conf,
                    'class': cls,
                })
    return segments

def detect_and_create_mask(img: Image.Image, target_class: str = None, confidence: float = 0.5) -> Image.Image:
    model = _get_model()
    if model is None:
        return Image.new('L', img.size, 0)
    results = model(img, conf=confidence, verbose=False)
    h, w = np.array(img).shape[:2]
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for r in results:
        if r.boxes is not None:
            for i, box in enumerate(r.boxes):
                cls = int(box.cls[0])
                name = r.names.get(cls, "")
                if target_class and name.lower() != target_class.lower():
                    continue
                if r.masks is not None and i < len(r.masks):
                    mask_data = r.masks.data[i].cpu().numpy()
                    mask_resized = cv2.resize(mask_data, (w, h), interpolation=cv2.INTER_LINEAR)
                    combined_mask = np.maximum(combined_mask, (mask_resized * 255).astype(np.uint8))
                else:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    combined_mask[y1:y2, x1:x2] = 255
    return Image.fromarray(combined_mask, mode='L')

def get_object_classes(img: Image.Image, confidence: float = 0.5) -> list[str]:
    detections = detect_objects(img, confidence)
    return list(set(d['name'] for d in detections))
