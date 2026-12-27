"""Download a small DocCornerDataset sample, split it locally, and draw labels."""
from pathlib import Path
import csv
import random
from datasets import load_dataset
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent / 'data' / 'doccorner_subset'
IMAGES = ROOT / 'train'
ALL_CSV = ROOT / 'all_samples.csv'
COLUMNS = [
    'corner_tl_x', 'corner_tl_y', 'corner_tr_x', 'corner_tr_y',
    'corner_br_x', 'corner_br_y', 'corner_bl_x', 'corner_bl_y',
]
SAMPLE_COUNT = 200


def ensure_sample():
    ROOT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    # Reuse the already downloaded sample if present.
    previous = ROOT / 'train.csv'
    if not ALL_CSV.exists() and previous.exists():
        previous.replace(ALL_CSV)
    if ALL_CSV.exists():
        with ALL_CSV.open(encoding='utf-8') as f:
            if len(list(csv.DictReader(f))) == SAMPLE_COUNT:
                print(f'{SAMPLE_COUNT} örnek zaten indirilmiş; yeniden indirilmiyor.')
                return

    print(f'Train bölümünden {SAMPLE_COUNT} etiketli görsel akışla alınıyor...', flush=True)
    stream = load_dataset('mapo80/DocCornerDataset', split='train', streaming=True)
    with ALL_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', *COLUMNS])
        saved = 0
        for sample in stream:
            if sample.get('is_negative', False):
                continue
            coords = [sample.get(column) for column in COLUMNS]
            if any(value is None for value in coords):
                continue
            filename = f'train_{saved:04d}.jpg'
            sample['image'].convert('RGB').save(IMAGES / filename, quality=92)
            writer.writerow([filename, *coords])
            saved += 1
            if saved % 25 == 0:
                print(f'{saved}/{SAMPLE_COUNT}', flush=True)
            if saved >= SAMPLE_COUNT:
                break
    if saved != SAMPLE_COUNT:
        raise RuntimeError(f'{saved} uygun görsel bulundu; {SAMPLE_COUNT} bekleniyordu.')


def split_sample():
    with ALL_CSV.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    random.Random(42).shuffle(rows)
    validation_rows = rows[:40]
    train_rows = rows[40:]
    split_dir = ROOT / 'splits'
    split_dir.mkdir(exist_ok=True)
    fields = ['image_path', *COLUMNS]
    for name, selected in [('train', train_rows), ('validation', validation_rows)]:
        with (split_dir / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in selected:
                writer.writerow({'image_path': f"train/{row['filename']}", **{c: row[c] for c in COLUMNS}})
    print(f'Yerel bölme: {len(train_rows)} eğitim, {len(validation_rows)} doğrulama görseli.')
    return train_rows, validation_rows


def make_preview(name, rows, max_items):
    rows = rows[:max_items]
    tile_w, tile_h, columns = 260, 210, 5
    sheet = Image.new('RGB', (tile_w * columns, tile_h * ((len(rows) + columns - 1) // columns)), 'white')
    label_draw = ImageDraw.Draw(sheet)
    for idx, row in enumerate(rows):
        image = Image.open(IMAGES / row['filename']).convert('RGB')
        points = [(float(row[COLUMNS[i]]) * image.width,
                   float(row[COLUMNS[i+1]]) * image.height) for i in range(0, 8, 2)]
        d = ImageDraw.Draw(image)
        d.line(points + [points[0]], fill=(0, 220, 50), width=max(3, image.width // 250))
        radius = max(5, image.width // 100)
        for x, y in points:
            d.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(255, 40, 40))
        image.thumbnail((tile_w - 12, tile_h - 36))
        col, row_idx = idx % columns, idx // columns
        sheet.paste(image, (col * tile_w + (tile_w-image.width)//2, row_idx * tile_h + 4))
        label_draw.text((col * tile_w + 5, row_idx * tile_h + tile_h - 26), row['filename'], fill='black')
    output = ROOT / f'preview_{name}.png'
    sheet.save(output)
    print(f'Önizleme: {output}')


if __name__ == '__main__':
    ensure_sample()
    train_rows, validation_rows = split_sample()
    make_preview('train', train_rows, 25)
    make_preview('validation', validation_rows, 40)
    print(f'Hazır: {ROOT}')
