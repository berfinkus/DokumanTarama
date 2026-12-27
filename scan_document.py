"""Fotoğrafı tara ve düzeltilmiş belgeyi kaydet."""
import argparse
from PIL import Image
from scanner import DocumentScanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Eşik 0 ile 1 arasında olmalı.")
    scanner = DocumentScanner(threshold=args.threshold)
    with Image.open(args.input) as image:
        result, probability, _ = scanner.scan(image)
    print(f"Belge olasılığı: {probability:.3f}")
    if result is None:
        raise SystemExit("Belge tespit edilmedi; çıktı oluşturulmadı.")
    result.save(args.output)
    print(f"Kaydedildi: {args.output}")


if __name__ == "__main__":
    main()
