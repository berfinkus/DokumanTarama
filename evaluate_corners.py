"""Köşe modelini ayrılmış doğrulama listesinde değerlendir."""
import argparse
import csv
import json
import math
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from scanner import ROOT, COLUMNS, get_device, load_model, image_transform

DATA = ROOT / "data" / "doccorner_subset"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "best_model_full.pth")
    parser.add_argument("--split", type=Path, default=DATA / "splits/validation.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "corner_evaluation.json")
    parser.add_argument("--preview", type=Path, default=ROOT / "full_preview.png")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = get_device()
    model, size = load_model(args.model, 8, device)
    transform = image_transform(size)
    with args.split.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Doğrulama listesi boş.")
    errors, normalized, tiles = [], [], []
    with torch.inference_mode():
        for row in rows:
            with Image.open(DATA / row["image_path"]) as src:
                image = src.convert("RGB")
            w, h = image.size
            pred = model(transform(image).unsqueeze(0).to(device)).sigmoid()[0].cpu().tolist()
            target = [float(row[k]) for k in COLUMNS]
            normalized.extend(abs(a-b) for a,b in zip(pred,target))
            pp = [(pred[i]*w,pred[i+1]*h) for i in range(0,8,2)]
            tt = [(target[i]*w,target[i+1]*h) for i in range(0,8,2)]
            errors.extend(math.dist(a,b) for a,b in zip(pp,tt))
            if len(tiles) < 20:
                image.thumbnail((300,260))
                sx, sy = image.width/w, image.height/h
                draw = ImageDraw.Draw(image)
                for points, color in [(tt, "lime"), (pp, "red")]:
                    p = [(x*sx,y*sy) for x,y in points]
                    draw.line(p+[p[0]], fill=color, width=3)
                tiles.append(image.copy())
    ordered = sorted(errors)
    report = {"model": str(args.model.name), "images": len(rows), "device": str(device),
              "coordinate_mae_normalized": sum(normalized)/len(normalized),
              "mean_corner_error_pixels": sum(errors)/len(errors),
              "p95_corner_error_pixels": ordered[math.ceil(.95*len(ordered))-1]}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    canvas = Image.new("RGB", (1200, 280*math.ceil(len(tiles)/4)), "white")
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i%4)*300, (i//4)*280))
    canvas.save(args.preview)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
