"""Download every row in the official train split, reusing already saved positives."""
from pathlib import Path
import csv
from datasets import load_dataset

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "doccorner_subset"
IMAGE_DIR = DATA / "train"
MANIFEST = DATA / "all_train_records.csv"
REGRESSION_MANIFEST = DATA / "splits" / "train_full.csv"
COLUMNS = [
    "corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
    "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y",
]
FIELDS = ["row_index", "image_path", "is_negative", *COLUMNS]
EXISTING_POSITIVES = 200


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    known_rows = set()
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as f:
            known_rows = {int(r["row_index"]) for r in csv.DictReader(f)}
    val_csv = DATA / "splits" / "validation.csv"
    val_paths = set()
    if val_csv.exists():
        with val_csv.open(encoding="utf-8") as f:
            val_paths = {r["image_path"] for r in csv.DictReader(f)}

    print(f"Mevcut tam manifestte {len(known_rows)} kayıt var; train akışı başlıyor.", flush=True)
    stream = load_dataset("mapo80/DocCornerDataset", split="train", streaming=True)
    mode = "a" if MANIFEST.exists() else "w"
    row_count = 0
    positive_count = 0
    negative_count = 0
    with MANIFEST.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if mode == "w":
            writer.writeheader()
        for row_index, sample in enumerate(stream):
            row_count = row_index + 1
            is_negative = bool(sample.get("is_negative", False))
            if is_negative:
                negative_count += 1
            else:
                positive_count += 1
            if row_index in known_rows:
                if row_count % 1000 == 0:
                    print(f"Taranan kayıt: {row_count} (kayıtlı veriler atlanıyor)", flush=True)
                continue

            if is_negative:
                filename = f"negative_{row_index:05d}.jpg"
                coords = [""] * len(COLUMNS)
            else:
                positive_index = positive_count - 1
                if positive_index < EXISTING_POSITIVES:
                    filename = f"train_{positive_index:04d}.jpg"
                else:
                    filename = f"rest_{positive_index:05d}.jpg"
                coords = [sample.get(key) for key in COLUMNS]
                if any(value is None for value in coords):
                    # Keep the manifest complete; mark malformed positive rows as unusable.
                    filename = f"invalid_{row_index:05d}.jpg"
                    coords = [""] * len(COLUMNS)

            relpath = f"train/{filename}"
            image_path = IMAGE_DIR / filename
            if not image_path.exists():
                sample["image"].convert("RGB").save(image_path, format="JPEG", quality=92)
            writer.writerow({
                "row_index": row_index,
                "image_path": relpath,
                "is_negative": str(is_negative).lower(),
                **dict(zip(COLUMNS, coords)),
            })
            if (row_index + 1) % 250 == 0:
                f.flush()
            if row_count % 1000 == 0:
                f.flush()
                print(f"Taranan {row_count} kayıt | belgeli: {positive_count} | belgesiz: {negative_count}", flush=True)

    with MANIFEST.open(encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    # Keep the current 40 local validation images out of the regression training list.
    positive_rows = [r for r in all_rows if r["is_negative"] == "false" and r["image_path"] not in val_paths]
    with REGRESSION_MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", *COLUMNS])
        writer.writeheader()
        writer.writerows({"image_path": r["image_path"], **{c: r[c] for c in COLUMNS}} for r in positive_rows)
    print(f"Tamamlandı: {len(all_rows)} toplam kayıt, {positive_count} belgeli, {negative_count} belgesiz.", flush=True)
    print(f"Tüm train manifesti: {MANIFEST}", flush=True)
    print(f"Köşe regresyonu train listesi: {REGRESSION_MANIFEST}", flush=True)

if __name__ == "__main__":
    main()
