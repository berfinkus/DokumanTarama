"""Tarama sonrası görüntü iyileştirme."""
import numpy as np
from PIL import ImageFilter, ImageOps

SHARPNESS_THRESHOLD = 65.0


def sharpness(image):
    """Gri görüntüde Laplasyen varyansını hesapla."""
    gray = image.convert("L")
    gray.thumbnail((640, 640))
    a = np.asarray(gray, dtype=np.float32)
    if min(a.shape) < 5:
        return 0.0
    lap = 4*a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def enhance_document(image):
    """Renkleri koruyarak hafif kontrast ve netlik iyileştirmesi uygula."""
    score = sharpness(image)
    image = ImageOps.autocontrast(image.convert("RGB"), cutoff=0.5, preserve_tone=True)
    percent = 135 if score < SHARPNESS_THRESHOLD else 85
    return image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=percent, threshold=3))
