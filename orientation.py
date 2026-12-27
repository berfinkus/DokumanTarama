"""Yerel OCR ile taranmış belgenin yazı yönünü tahmin et."""
import csv
import io
import shutil
import subprocess
from functools import lru_cache

from PIL import Image


@lru_cache(maxsize=1)
def ocr_settings():
    executable = shutil.which("tesseract")
    if not executable:
        return None
    try:
        result = subprocess.run([executable, "--list-langs"], capture_output=True,
                                text=True, timeout=5, check=True)
        languages = set(result.stdout.splitlines())
        selected = [lang for lang in ("tur", "eng") if lang in languages]
        return (executable, "+".join(selected)) if selected else None
    except (OSError, subprocess.SubprocessError):
        return None


def text_score(image, settings):
    executable, languages = settings
    small = image.convert("RGB")
    small.thumbnail((1400, 1400))
    data = io.BytesIO()
    small.save(data, format="JPEG", quality=92)
    try:
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", languages, "--psm", "11", "tsv"],
            input=data.getvalue(), capture_output=True, timeout=12, check=True)
        rows = csv.DictReader(io.StringIO(result.stdout.decode("utf-8", errors="replace")),
                              delimiter="\t")
        score = 0.0
        for row in rows:
            word = row.get("text", "").strip()
            letters = sum(char.isalpha() for char in word)
            try:
                confidence = float(row.get("conf", "-1"))
            except ValueError:
                continue
            if letters >= 2 and confidence >= 45:
                score += min(letters, 12) * (confidence - 40) / 60
        return score
    except (OSError, subprocess.SubprocessError):
        return None


def orient_document(image):
    """Belirsiz sonuçlarda mevcut yönü koru. Açılar saat yönünün tersinedir."""
    settings = ocr_settings()
    if not settings:
        return image, 0
    angles = (0, 180, 90, 270)
    scores = [text_score(image.rotate(angle, expand=True), settings) for angle in angles]
    if any(score is None for score in scores):
        return image, 0
    best = max(range(len(scores)), key=scores.__getitem__)
    if best and scores[best] >= max(10, scores[0] * 1.25 + 4):
        return image.rotate(angles[best], expand=True), angles[best]
    return image, 0
