"""Belge köşeleri, belge var/yok sınıflandırması ve perspektif düzeltme."""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
COLUMNS = ("corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
           "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y")


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_model(outputs):
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, outputs)
    return model


def image_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_model(path, outputs, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = make_model(outputs)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), int(checkpoint.get("image_size", 224))


def ordered_corners(points, width, height):
    """Reject degenerate or crossed quadrilaterals before warping."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) != 4 or any(not math.isfinite(v) for p in pts for v in p):
        raise ValueError("Dört geçerli köşe gerekli.")
    if any(not (0 <= x < width and 0 <= y < height) for x, y in pts):
        raise ValueError("Köşeler görüntü sınırları içinde olmalı.")
    cross = []
    for i in range(4):
        a, b, c = pts[i], pts[(i+1)%4], pts[(i+2)%4]
        cross.append((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
    if not all(v > 1e-5 for v in cross):
        raise ValueError("Köşeler sol üstten saat yönünde dışbükey olmalı.")
    area = abs(sum(pts[i][0]*pts[(i+1)%4][1] - pts[(i+1)%4][0]*pts[i][1] for i in range(4))) / 2
    if area < width * height * 0.01:
        raise ValueError("Belge alanı çok küçük.")
    return pts


def rectify(image, points):
    """Map output pixels back to the source using a homography."""
    w, h = image.size
    tl, tr, br, bl = ordered_corners(points, w, h)
    out_w = max(2, round(max(math.dist(tl, tr), math.dist(bl, br))))
    out_h = max(2, round(max(math.dist(tl, bl), math.dist(tr, br))))
    dest = [(0, 0), (out_w-1, 0), (out_w-1, out_h-1), (0, out_h-1)]
    matrix, values = [], []
    for (x, y), (u, v) in zip(dest, [tl, tr, br, bl]):
        matrix.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        values.extend([u,v])
    try:
        coeff = np.linalg.solve(np.asarray(matrix, dtype=float), np.asarray(values, dtype=float))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Perspektif dönüşümü hesaplanamadı.") from exc
    return image.transform((out_w, out_h), Image.Transform.PERSPECTIVE,
                           coeff.tolist(), resample=Image.Resampling.BICUBIC)


class DocumentScanner:
    def __init__(self, corner_path=ROOT / "best_model_full.pth",
                 presence_path=ROOT / "document_presence.pth", threshold=0.5):
        self.device = get_device()
        self.corner, self.corner_size = load_model(corner_path, 8, self.device)
        self.presence, self.presence_size = load_model(presence_path, 1, self.device)
        self.threshold = threshold

    @torch.inference_mode()
    def locate(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        inp = image_transform(self.presence_size)(image).unsqueeze(0).to(self.device)
        probability = self.presence(inp).sigmoid().item()
        if probability < self.threshold:
            return probability, []
        inp = image_transform(self.corner_size)(image).unsqueeze(0).to(self.device)
        coords = self.corner(inp).sigmoid().squeeze(0).cpu().tolist()
        w, h = image.size
        pts = [(min(coords[i]*w, w-1), min(coords[i+1]*h, h-1)) for i in range(0,8,2)]
        return probability, pts

    @torch.inference_mode()
    def scan(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        probability, pts = self.locate(image)
        if not pts:
            return None, probability, []
        return rectify(image, pts), probability, pts
