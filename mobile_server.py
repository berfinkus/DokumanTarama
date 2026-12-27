"""USB üzerinden telefondan erişilen yerel belge tarama sunucusu."""
import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError
from scanner import DocumentScanner, ROOT, ordered_corners
from orientation import orient_document
from image_quality import sharpness, enhance_document, SHARPNESS_THRESHOLD

WEB = ROOT / "mobile_web"
MAX_UPLOAD = 24 * 1024 * 1024
MAX_PDF_IMAGE = 40 * 1024 * 1024
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def make_handler(scanner):
    scan_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content_type, body, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, message):
            self.send_bytes(status, "application/json; charset=utf-8",
                            json.dumps({"error": message}, ensure_ascii=False).encode())

        def do_GET(self):
            path = urlsplit(self.path).path
            files = {"/": ("index.html", "text/html; charset=utf-8"),
                     "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                     "/live.js": ("live.js", "text/javascript; charset=utf-8"),
                     "/style.css": ("style.css", "text/css; charset=utf-8")}
            if path not in files:
                self.error(404, "Sayfa bulunamadı.")
                return
            name, mime = files[path]
            self.send_bytes(200, mime, (WEB / name).read_bytes())

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/scan", "/pdf", "/detect"):
                self.error(404, "Adres bulunamadı.")
                return
            # Cross-origin forms cannot send this header without a CORS preflight.
            if self.headers.get("X-Scanner-Request") != "1":
                self.error(403, "Tarama isteği geçersiz.")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            limit = MAX_PDF_IMAGE if path == "/pdf" else (3 * 1024 * 1024 if path == "/detect" else MAX_UPLOAD)
            if not 0 < size <= limit:
                self.error(413, "Görüntü boyutu sınırı aşıldı.")
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(size))) as source:
                    if source.width * source.height > MAX_PIXELS:
                        raise ValueError("Fotoğrafın çözünürlüğü çok yüksek.")
                    image = ImageOps.exif_transpose(source).convert("RGB")
                if path == "/pdf":
                    output = io.BytesIO()
                    image.save(output, format="PDF", resolution=150.0)
                    self.send_bytes(200, "application/pdf", output.getvalue(),
                                    {"Content-Disposition": 'attachment; filename="taranan-belge.pdf"'})
                    return
                if path == "/detect":
                    image.thumbnail((800, 800))
                    with scan_lock:
                        probability, points = scanner.locate(image)
                    w, h = image.size
                    try:
                        ordered_corners(points, w, h)
                        area = abs(sum(points[i][0]*points[(i+1)%4][1] -
                                       points[(i+1)%4][0]*points[i][1] for i in range(4))) / (2*w*h)
                        valid = probability >= 0.75 and 0.10 <= area <= 0.94
                        valid = valid and all(0.01 < x/w < 0.99 and 0.01 < y/h < 0.99 for x,y in points)
                    except ValueError:
                        valid = False
                    focus = sharpness(image, points) if valid else 0
                    payload = {"found": valid, "probability": probability,
                               "points": [[x/w, y/h] for x,y in points] if valid else [],
                               "sharpness": focus, "sharp": focus >= SHARPNESS_THRESHOLD}
                    self.send_bytes(200, "application/json; charset=utf-8", json.dumps(payload).encode())
                    return
                image.thumbnail((3000, 3000))
                with scan_lock:
                    result, probability, _ = scanner.scan(image)
                    if result is not None:
                        result = enhance_document(result)
                        result, rotation = orient_document(result)
                if result is None:
                    self.error(422, "Belge bulunamadı. Belgenin tamamını daha aydınlık bir yerde çekip tekrar dene.")
                    return
                output = io.BytesIO()
                result.save(output, format="PNG")
                self.send_bytes(200, "image/png", output.getvalue(),
                                {"X-Document-Probability": f"{probability:.4f}",
                                 "X-Document-Rotation": str(rotation)})
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                self.error(422, f"Fotoğraf işlenemedi. JPG veya PNG deneyin. {exc}")
            except Exception:
                self.error(500, "Tarama sırasında hata oluştu. Tekrar dene.")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, default=ROOT / "best_model_refined.pth")
    args = parser.parse_args()
    scanner = DocumentScanner(corner_path=args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(scanner))
    print(f"Mobil tarayıcı hazır: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
