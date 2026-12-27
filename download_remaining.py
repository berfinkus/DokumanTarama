"""Download remaining positive train images, keeping the 40 local validation images out."""
from pathlib import Path
import csv
from datasets import load_dataset

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "doccorner_subset"
IMAGE_DIR = DATA / "train"
SPLIT_DIR = DATA / "splits"
REST_CSV = DATA / "rest_train.csv"
FULL_CSV = SPLIT_DIR / "train_full.csv"
COLUMNS = [
    "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
    "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y",
]
EXISTING_POSITIVES = 200


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    known = set()
    if REST_CSV.exists():
        with REST_CSV.open(encoding="utf-8") as f:
            known = {row["image_path"] for row in csv.DictReader(f)}

    print("Resmî train bölümü akışla taranıyor; yalnızca kalan etiketli görseller kaydedilecek.", flush=True)
    stream = load_dataset("mapo80/DocCornerDataset", split="train", streaming=True)
    positive_index = 0
    saved_now = 0
    file_mode = "a" if REST_CSV.exists() else "w"
    with REST_CSV.open(file_mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", *COLUMNS])
        if file_mode == "w":
            writer.writeheader()
        for row_index, sample in enumerate(stream, start=1):
            if sample.get("is_negative", False):
                continue
            coords = [sample.get(key) for key in COLUMNS]
            if any(value is None for value in coords):
                continue
            # The 200 first positive samples are the previously downloaded local set.
            if positive_index >= EXISTING_POSITIVES:
                filename = f"rest_{positive_index:05d}.jpg"
                relpath = f"train/{filename}"
                if relpath not in known:
                    image_path = IMAGE_DIR / filename
                    sample["image"].convert("RGB").save(image_path, format="JPEG", quality=92)
                    writer.writerow({"image_path": relpath, **dict(zip(COLUMNS, coords))})
                    f.flush()
                    known.add(relpath)
                    saved_now += 1
            positive_index += 1
            if positive_index % 1000 == 0:
                print(f"Tarandı: {row_index} satır | etiketli görsel: {positive_index} | yeni kaydedilen: {saved_now}", flush=True)

    train_path = SPLIT_DIR / "train.csv"
    validation_path = SPLIT_DIR / "validation.csv"
    with FULL_CSV.open("w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=["image_path", *COLUMNS])
        writer.writeheader()
        for source in (train_path, REST_CSV):
            with source.open(encoding="utf-8") as in_f:
                writer.writerows(csv.DictReader(in_f))
    with FULL_CSV.open(encoding="utf-8") as f:
        full_count = sum(1 for _ in csv.DictReader(f))
    with validation_path.open(encoding="utf-8") as f:
        val_count = sum(1 for _ in csv.DictReader(f))
    print(f"İşlem tamamlandı. Tam eğitim listesi: {full_count} görsel; doğrulama: {val_count} görsel.", flush=True)
    print(f"Yeni kaydedilen görsel: {saved_now}; eğitim listesi: {FULL_CSV}", flush=True)

if __name__ == "__main__":
    main()
