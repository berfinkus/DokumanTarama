"""Train a lightweight MobileNetV2 to predict four document corners."""
from pathlib import Path
import csv
import json
import random

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "doccorner_subset"
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

class CornerDataset(Dataset):
    def __init__(self, csv_path):
        self.rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(DATA / row["image_path"]).convert("RGB")
        image = self.transform(image)
        # Order: top-left, top-right, bottom-right, bottom-left; normalized [0, 1].
        target = torch.tensor([
            float(row[k]) for k in (
                "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
                "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y",
            )
        ], dtype=torch.float32)
        return image, target


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS bu çalıştırmada kullanılamıyor. Mac'te check_mps.py ile tekrar kontrol edin; "
            "önceki başarılı MPS kontrolüyle bu sonuç farklı. Eğitim başlatılmadı."
        )
    device = torch.device("mps")
    train_set = CornerDataset(DATA / "splits" / "train.csv")
    val_set = CornerDataset(DATA / "splits" / "validation.csv")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, 8)
    model = model.to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_val = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_total = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images).sigmoid()
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(images)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                val_total += criterion(model(images).sigmoid(), targets).item() * len(images)
        train_loss = train_total / len(train_set)
        val_loss = val_total / len(val_set)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        print(f"Epoch {epoch:02d}/{EPOCHS} | train={train_loss:.5f} | val={val_loss:.5f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "image_size": IMAGE_SIZE,
                        "model": "mobilenet_v2", "seed": SEED}, ROOT / "best_model.pth")

    (ROOT / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Tamamlandı. En iyi doğrulama kaybı: {best_val:.5f}; model: {ROOT / 'best_model.pth'}")

if __name__ == "__main__":
    main()
