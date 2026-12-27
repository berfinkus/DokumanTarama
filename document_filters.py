"""Taranmış belgeler için gri ve fotokopi görünümleri."""
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def apply_document_filter(image, mode):
    gray = ImageOps.grayscale(image)
    if mode == "gray":
        return gray
    if mode != "photocopy":
        raise ValueError("Geçersiz filtre.")
    gray = ImageOps.autocontrast(gray, cutoff=1)
    radius = max(8, min(gray.size) // 35)
    local_mean = gray.filter(ImageFilter.GaussianBlur(radius))
    pixels = np.asarray(gray, dtype=np.int16)
    means = np.asarray(local_mean, dtype=np.int16)
    # Yerel eşik gölgeli bölgelerdeki yazıyı da korumaya yardımcı olur.
    dark = (pixels < means - 12) | (pixels < 75)
    return Image.fromarray(np.where(dark, 0, 255).astype(np.uint8))
