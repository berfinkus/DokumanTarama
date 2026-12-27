"""Tam eğitim listesinde ölçümlü köşe ince ayarı yap."""
import argparse
import csv
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from scanner import ROOT, COLUMNS, get_device, load_model, image_transform

DATA = ROOT / "data/doccorner_subset"


class Corners(Dataset):
    def __init__(self, split, size):
        with split.open(encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.transform = image_transform(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(DATA / row["image_path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, torch.tensor([float(row[k]) for k in COLUMNS], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--resume", type=Path, default=ROOT / "best_model_full.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "best_model_refined.pth")
    parser.add_argument("--history", type=Path, default=ROOT / "training_history_refined.json")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epoch ve batch boyutu pozitif olmalı.")
    if args.output.resolve() == args.resume.resolve():
        parser.error("Başlangıç modelinin üzerine yazılamaz.")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = get_device()
    model, size = load_model(args.resume, 8, device)
    train = DataLoader(Corners(DATA / "splits/train_full.csv", size),
                       batch_size=args.batch_size, shuffle=True, num_workers=0)
    val = DataLoader(Corners(DATA / "splits/validation.csv", size),
                     batch_size=args.batch_size, num_workers=0)
    loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)

    @torch.no_grad()
    def validate():
        model.eval()
        total = 0
        for x, y in val:
            total += loss_fn(model(x.to(device)).sigmoid(), y.to(device)).item() * len(x)
        return total / len(val.dataset)

    best = validate()
    history = [{"epoch": 0, "validation_loss": best, "source": str(args.resume.name)}]
    args.history.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Başlangıç doğrulama kaybı: {best:.6f}", flush=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0
        for i, (x, y) in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)).sigmoid(), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            if i % 250 == 0:
                print(f"Epoch {epoch}: {i}/{len(train)}", flush=True)
        vl = validate()
        history.append({"epoch": epoch, "train_loss": total/len(train.dataset), "validation_loss": vl})
        if vl < best:
            best = vl
            torch.save({"model_state_dict": model.state_dict(), "image_size": size,
                        "model": "mobilenet_v2", "seed": 42, "epoch": epoch,
                        "validation_loss": vl}, args.output)
        args.history.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Epoch {epoch}: {history[-1]}", flush=True)


if __name__ == "__main__":
    main()
