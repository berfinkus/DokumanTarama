"""Canlı görüntüde netlik ölçümü ve tarama sonrası görüntü iyileştirme."""
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

SHARPNESS_THRESHOLD = 65.0


def sharpness(image, points=None):
    """Gri görüntüde Laplasyen varyansını hesapla."""
    gray = image.convert("L")
    gray.thumbnail((640, 640))
    a = np.asarray(gray, dtype=np.float32)
    if min(a.shape) < 5:
        return 0.0
    lap = 4*a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    if points:
        mask = Image.new("L", gray.size, 0)
        sx, sy = gray.width / image.width, gray.height / image.height
        ImageDraw.Draw(mask).polygon([(x*sx, y*sy) for x, y in points], fill=255)
        inside = np.asarray(mask)[1:-1, 1:-1] > 0
        if inside.sum() > 100:
            return float(lap[inside].var())
    return float(lap.var())


def enhance_document(image):
    """Renkleri koruyarak hafif kontrast ve netlik iyileştirmesi uygula."""
    score = sharpness(image)
    image = ImageOps.autocontrast(image.convert("RGB"), cutoff=0.5, preserve_tone=True)
    percent = 135 if score < SHARPNESS_THRESHOLD else 85
    return image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=percent, threshold=3))
