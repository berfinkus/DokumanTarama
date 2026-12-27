"""Doğrulama metriklerini hesapla ve PNG grafik oluştur."""
import json
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader
from scanner import ROOT, COLUMNS, load_model, image_transform, ordered_corners, get_device
from train_presence import split_rows, PresenceDataset, DATA


def cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def sub(a, b):
    return a[0]-b[0], a[1]-b[1]


def area(p):
    return abs(sum(cross(p[i], p[(i+1) % len(p)]) for i in range(len(p))))/2 if p else 0


def overlap(p, q):
    ordered_corners(p, 1, 1)
    poly = p[:]
    for i, a in enumerate(q):
        edge = sub(q[(i+1) % len(q)], a)
        old, poly = poly, []
        if not old:
            break
        s = old[-1]
        for e in old:
            ds, de = cross(edge, sub(s, a)), cross(edge, sub(e, a))
            if (ds >= 0) != (de >= 0):
                t = ds/(ds-de)
                poly.append((s[0]+t*(e[0]-s[0]), s[1]+t*(e[1]-s[1])))
            if de >= 0:
                poly.append(e)
            s = e
    inter = area(poly)
    return inter / (area(p)+area(q)-inter)


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = get_device()
    corner, size = load_model(ROOT / "best_model_refined.pth", 8, device)
    presence, psize = load_model(ROOT / "document_presence.pth", 1, device)
    _, rows = split_rows()
    tp = tn = fp = fn = good = 0
    ious = []
    with torch.inference_mode():
        probs = []
        for x, _ in DataLoader(PresenceDataset(rows, psize), batch_size=16):
            probs.extend(presence(x.to(device)).sigmoid().flatten().cpu().tolist())
        for row, prob in zip(rows, probs):
            positive = row["is_negative"] == "false"
            if not positive:
                if prob < .5: tn += 1
                else: fp += 1
                continue
            if prob < .5:
                fn += 1
                continue
            tp += 1
            with Image.open(DATA / row["image_path"]) as im:
                x = image_transform(size)(im.convert("RGB")).unsqueeze(0).to(device)
            pred = corner(x).sigmoid()[0].cpu().tolist()
            target = [float(row[k]) for k in COLUMNS]
            try:
                iou = overlap(list(zip(pred[::2], pred[1::2])),
                              list(zip(target[::2], target[1::2])))
            except ValueError:
                iou = 0
            ious.append(iou)
            good += int(iou >= .90)
    npos = tp + fn
    metrics = {"images": len(rows), "device": str(device), "tp": tp, "tn": tn,
               "fp": fp, "fn": fn, "iou_threshold": .90,
               "presence_accuracy": (tp+tn)/len(rows),
               "corner_success": good/npos,
               "mean_detected_iou": sum(ious)/len(ious) if ious else 0,
               "combined_accuracy": (good+tn)/len(rows)}
    (ROOT / "metrics_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 30)
    except OSError:
        font = title = ImageFont.load_default(size=22)
    chart = Image.new("RGB", (900, 440), "#f3f6fa")
    draw = ImageDraw.Draw(chart)
    draw.text((35, 22), "Belge tarama metrikleri", fill="#172f50", font=title)
    for i, (label, key) in enumerate([
        ("Belge var/yok doğruluğu", "presence_accuracy"),
        ("Köşe başarısı (IoU ≥ %90)", "corner_success"),
        ("Ortalama alan örtüşmesi", "mean_detected_iou"),
        ("Birleşik başarı", "combined_accuracy")]):
        y = 85 + i*82
        value = metrics[key]
        draw.text((35, y), label, fill="#172f50", font=font)
        draw.text((755, y), f"%{value*100:.2f}", fill="#172f50", font=font)
        draw.rounded_rectangle((35, y+32, 860, y+49), radius=8, fill="#dce5ef")
        if value > 0:
            draw.rounded_rectangle((35, y+32, 35+825*value, y+49), radius=8,
                                   fill=["#294b73", "#ff973d", "#16815f", "#16815f"][i])
    chart.save(ROOT / "metrics_chart.png")
    print("Grafik: metrics_chart.png")


if __name__ == "__main__":
    main()
