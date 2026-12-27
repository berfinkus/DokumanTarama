# Doküman Tarama

Fotoğraftaki belgenin dört köşesini MobileNetV2 ile tahmin eder. Ayrı bir sınıflandırıcı belge varlığını kontrol eder. Perspektif dönüşümüyle belgeyi dikdörtgen bir görüntüye dönüştürür.

## Kurulum

Python 3.12 ile sanal ortam oluşturun ve bağımlılıkları yükleyin.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_mps.py
```

MPS varsa tarama ve yeni eğitim kodu onu kullanır. MPS yoksa CPU kullanılır. Eski `train_model.py` ve `train_full.py` yalnızca MPS ile çalışır. `check_mps.py` MPS yoksa hata koduyla çıkar.

## Tarama

```bash
python scan_document.py fotograf.jpg tarama.png
```

İnce ayarlı köşe modelini kullanmak için

```bash
python scan_document.py fotograf.jpg tarama.png --model best_model_refined.pth
```

Belge olasılığı 0,5 altında ise çıktı oluşturulmaz. Eşik `--threshold 0.7` ile değiştirilebilir. Modelin ürettiği köşeler geçersizse dönüşüm durdurulur. Görüntünün EXIF yön bilgisi uygulanır.

## Değerlendirme ve test

```bash
python evaluate_corners.py
python -m unittest -v test_scanner.py
```

Değerlendirme `corner_evaluation.json` ve `full_preview.png` üretir. Yeşil çizgiler etiketleri, kırmızı çizgiler tahminleri gösterir. `--model` ve `--split` ile farklı model ve liste seçilebilir. Piksel hataları görüntülerin özgün boyutlarında ölçülür.

## Veri ve eğitim

Veri kaynağı Hugging Face üzerindeki `mapo80/DocCornerDataset` veri setidir. Görseller ve CSV listeleri Git'e eklenmez. Yeni bir çalışma dizininde önce küçük örneği, ardından tam train akışını indirin.

```bash
python download_subset.py
python download_all_train.py
python train_presence.py
python refine_corners.py --epochs 5
```

İndirme için internet erişimi gerekir. Tam veri birkaç GB yer kaplar. `download_subset.py` yerel doğrulama listesini yeniden oluşturur. Mevcut deney sonuçlarını korumak için dolu veri dizininde tekrar çalıştırmayın.

Köşe modeli `best_model_full.pth` ile başlatılır. İnce ayar yalnızca doğrulama kaybı iyileşirse `best_model_refined.pth` yazar ve her tamamlanan epoch'u `training_history_refined.json` içine kaydeder. İnce ayarlı modeli kullanmak için `DocumentScanner` oluştururken `corner_path` parametresini verin. Eğitim geçmişi bulunmayan eski tam modelin kaç epoch eğitildiği bilinmiyor.

Belge var/yok modeli, köşe modelinin sabit özellik çıkarıcısı üzerinde doğrusal bir sınıflandırıcı eğitir. Sabit tohumla seçilen 2.000 pozitif ve 2.000 negatif görüntü kullanılır. Doğrulama 40 pozitif ve 200 negatif içerir. Eğitim geçmişi `presence_evaluation.json` içindedir. Bu doğrulama kümesi model seçimi için kullanıldığından bağımsız test sonucu sayılmaz.

Eski deneyler için `train_model.py`, `train_full.py` ve ilgili geçmiş dosyaları korunmuştur.

## PyCharm ile eğitim

Bu klasörü PyCharm'da açın. Python Interpreter olarak proje içindeki
`.venv/bin/python` yolunu seçin. Üstteki çalıştırma menüsünden
**Köşe Eğitimi** yapılandırmasını çalıştırın. Varsayılan 5 epoch kullanır.
Parametreleri Run → Edit Configurations üzerinden değiştirebilirsiniz.
Apple MPS kullanılabiliyorsa eğitim GPU üzerinde çalışır. CPU eğitimi uzun sürebilir.
Eğitim bitince **Köşe Değerlendirme** yapılandırmasıyla başlangıç modelini ölçebilirsiniz.
İnce ayarlı model oluştuysa değerlendirme parametrelerine
`--model best_model_refined.pth` ekleyin.

## Android telefonda kullanım

Mac üzerinde mobil tarama sunucusunu başlatın.

```bash
./.venv/bin/python mobile_server.py --model best_model_refined.pth
```

USB hata ayıklama açık ve Mac'e izin verilmiş Android cihaz için ikinci terminalde
USB yönlendirmesini kurun.

```bash
adb reverse tcp:8765 tcp:8765
```

Telefonda Chrome ile `http://127.0.0.1:8765` adresini açın. Kameradan veya
galeriden bir fotoğraf seçip taramayı başlatın. Sonucu PNG veya **PDF indir**
düğmesiyle tek sayfalık PDF olarak indirebilirsiniz.
Tarama sonucunda **Renkli**, **Gri** veya **Fotokopi** görünümünü seçebilirsiniz.
Fotokopi görünümü siyah beyaz eşikleme uygular. PNG ve PDF indirmeleri seçili
görünümü kullanır.
Mac'teki sunucu ve USB bağlantısı açık kalmalıdır. İnce ayarlı model yoksa
`--model best_model_full.pth` kullanabilirsiniz.

**Kamera ile çek** telefonun kamera uygulamasını açar. Fotoğrafı çektikten
sonra **Taramayı başlat** düğmesine basın. Tarama sonrası hafif kontrast ve
keskinlik iyileştirmesi uygulanır.
Çok bulanık bir fotoğraftaki kayıp ayrıntılar geri getirilemez.

Sunucu, Tesseract kuruluysa taranan belgenin yazı yönünü yerel olarak
karşılaştırıp uygun açıda otomatik döndürür. Mac'te Türkçe ve İngilizce
desteği için Tesseract'ın `tur` ve `eng` dil dosyaları kullanılabilir.
Yazı azsa veya yön belirsizse görüntü olduğu gibi bırakılır. Tesseract yoksa
otomatik yön düzeltme çalışmaz.
