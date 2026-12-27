"""Create a visual comparison of predicted and labeled document corners."""
from pathlib import Path
import csv
import math
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "doccorner_subset"
IMAGE_SIZE = 224
MAX_SAMPLES = 20
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 8)
checkpoint = torch.load(ROOT / "best_model_10k.pth", map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE).eval()

with (DATA / "splits" / "validation.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))[:MAX_SAMPLES]

cols = 4
cell_w, cell_h = 320, 300
canvas = Image.new("RGB", (cols * cell_w, math.ceil(len(rows) / cols) * cell_h), "white")
mae_sum = 0.0
corner_error_sum = 0.0
coord_count = 0

for idx, row in enumerate(rows):
    img_path = DATA / row["image_path"]
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    target = [float(row[k]) for k in (
        "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
        "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y",
    )]
    with torch.no_grad():
        pred = model(transform(image).unsqueeze(0).to(DEVICE)).sigmoid().squeeze(0).cpu().tolist()
    target_pts = [(target[i] * w, target[i+1] * h) for i in range(0, 8, 2)]
    pred_pts = [(pred[i] * w, pred[i+1] * h) for i in range(0, 8, 2)]
    for p, t in zip(pred, target):
        mae_sum += abs(p - t)
        coord_count += 1
    for p, t in zip(pred_pts, target_pts):
        corner_error_sum += math.dist(p, t)

    image.thumbnail((cell_w - 16, cell_h - 42))
    sx, sy = image.width / w, image.height / h
    draw = ImageDraw.Draw(image)
    def scaled(points):
        return [(x * sx, y * sy) for x, y in points]
    gt, pr = scaled(target_pts), scaled(pred_pts)
    draw.line(gt + [gt[0]], fill=(0, 210, 40), width=3)
    draw.line(pr + [pr[0]], fill=(255, 40, 35), width=3)
    for x, y in gt:
        r = 4
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(0, 210, 40))
    for x, y in pr:
        r = 3
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(255, 40, 35))
    x0 = (idx % cols) * cell_w + (cell_w - image.width) // 2
    y0 = (idx // cols) * cell_h + 4
    canvas.paste(image, (x0, y0))
    ImageDraw.Draw(canvas).text(((idx % cols) * cell_w + 8, (idx // cols) * cell_h + cell_h - 28), img_path.name, fill="black")

output = ROOT / "predictions_preview_10k.png"
canvas.save(output)
print(f"Görsel karşılaştırma: {output}")
print("Yeşil: gerçek etiket | Kırmızı: model tahmini")
print(f"Koordinat ortalama mutlak hatası: {mae_sum / coord_count:.4f} (normalize)")
print(f"Köşe başına ortalama Öklid hatası: {corner_error_sum / (len(rows) * 4):.1f} piksel")
print(f"Kullanılan cihaz: {DEVICE}")
