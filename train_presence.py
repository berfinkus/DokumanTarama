"""Belge var/yok sınıflandırıcısını sabit MobileNetV2 özellikleriyle eğit."""
import argparse
import csv
import json
import random
import torch
from torch import nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from scanner import ROOT, get_device, image_transform, load_model

DATA = ROOT / "data/doccorner_subset"


class PresenceDataset(Dataset):
    def __init__(self, rows, size):
        self.rows = rows
        self.transform = image_transform(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(DATA / row["image_path"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, float(row["is_negative"] == "false")


def split_rows():
    with (DATA / "all_train_records.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (DATA / "splits/validation.csv").open(encoding="utf-8") as f:
        val_paths = {r["image_path"] for r in csv.DictReader(f)}
    rng = random.Random(42)
    positives = [r for r in rows if r["is_negative"] == "false" and r["image_path"] not in val_paths]
    negatives = [r for r in rows if r["is_negative"] == "true"]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    val = [r for r in rows if r["image_path"] in val_paths] + negatives[:200]
    return positives[:2000] + negatives[200:2200], val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = get_device()
    model, _ = load_model(ROOT / "best_model_full.pth", 8, device)
    model.classifier[1] = nn.Linear(model.last_channel, 1).to(device)
    model.eval()
    train, val = split_rows()
    def extract(rows):
        features, labels = [], []
        with torch.inference_mode():
            for x, y in DataLoader(PresenceDataset(rows, 128), batch_size=32, num_workers=0):
                x = model.features(x.to(device))
                features.append(nn.functional.adaptive_avg_pool2d(x, 1).flatten(1).cpu())
                labels.append(y.float())
        return torch.cat(features).clone(), torch.cat(labels)
    print("Özellikler çıkarılıyor...", flush=True)
    x, y = extract(train)
    vx, vy = extract(val)
    # inference_mode tensors must be cloned outside inference mode for backpropagation.
    x, vx = x.clone(), vx.clone()
    head = model.classifier[1].cpu().train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs+1):
        for ids in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = loss_fn(head(x[ids]).flatten(), y[ids])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = head(vx).flatten()
            vl = loss_fn(logits, vy).item()
            pred = logits.sigmoid() >= 0.5
            truth = vy.bool()
            tp = int((pred & truth).sum())
            tn = int((~pred & ~truth).sum())
            fp = int((pred & ~truth).sum())
            fn = int((~pred & truth).sum())
        history.append({"epoch": epoch, "validation_loss": vl, "tp": tp, "tn": tn, "fp": fp, "fn": fn})
        print(history[-1], flush=True)
        if vl < best:
            best = vl
            torch.save({"model_state_dict": model.cpu().state_dict(), "image_size": 128,
                        "model": "mobilenet_v2", "seed": 42}, ROOT / "document_presence.pth")
    (ROOT / "presence_evaluation.json").write_text(json.dumps({
        "train_images": len(train), "validation_images": len(val),
        "best_epoch": min(history, key=lambda r: r["validation_loss"])["epoch"],
        "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
