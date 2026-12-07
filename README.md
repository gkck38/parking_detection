# Parking Detection — Akıllı Otopark Araç ve Plaka Tanıma

Video akışındaki araçları **YOLOv8** ile tespit eden, **ByteTrack** ile takip eden, **EasyOCR** ile plakalarını okuyan ve araç rengini tahmin eden bir Python uygulaması.

Okunan plakalar araç bazında oylanır. Aynı metin yeterli güven skoruna ulaştığında plaka **kilitlenir** ve o araç için OCR durur. Böylece tek karelik hatalı okumalar sonucu etkilemez.

## Özellikler

- **Araç tespiti:** YOLOv8 ile otomobil, motosiklet, otobüs ve kamyon (COCO sınıfları)
- **Takip:** ByteTrack ile her araca kalıcı bir ID verilir; tek karelik tespit kayıplarında okunmuş plaka korunur
- **Plaka bölgesi bulma:** Haar cascade ve Sobel tabanlı kontur analizi birlikte kullanılır
- **OCR:** EasyOCR, CLAHE ve bilateral filtre ile ön işleme, iki satırlı plaka birleştirme
- **TR plaka düzeltme:** OCR'ın sık karıştırdığı karakterler (`O↔0`, `B↔8`, `Z↔2` …) Türkiye plaka formatına göre en az değişiklikle düzeltilir. Yabancı plakalara dokunulmaz.
- **Skor oylaması:** Aynı plaka metninin birikmiş skoru eşiği geçince sonuç kesinleşir
- **Renk tespiti:** Araç gövdesinin HSV histogramından renk tahmini yapılır (Red, Yellow, Green, Blue, Purple, Black, White, Gray)
- **Asenkron OCR:** OCR arka plan iş parçacığında çalışır, görüntü akışını bloklamaz
- **Çıktı videosu:** İşlenmiş video `output/` klasörüne kaydedilir
- **GPU/CPU otomatik seçimi:** CUDA varsa GPU, yoksa CPU kullanılır

## Proje Yapısı

```
parking_detection/
├── main.py              # Komut satırı giriş noktası
├── video_app.py         # Video döngüsü: tespit, takip, çizim, kayıt
├── plate_ocr.py         # Plaka bölgesi bulma, ön işleme, OCR ve normalizasyon
├── plate_store.py       # Araç bazında plaka oylaması ve asenkron OCR kuyruğu
├── vehicle_color.py     # HSV tabanlı araç rengi tahmini
├── config.py            # Tüm parametreler
├── models/yolov8n.pt    # YOLOv8 nano ağırlıkları
├── tests/               # Birim testleri (pytest)
├── input/               # Girdi videoları (git'e eklenmez)
└── output/              # Çıktı videoları (git'e eklenmez)
```

## Kurulum

Python **3.10 – 3.12** önerilir.

```bash
git clone https://github.com/gkck38/parking_detection.git
cd parking_detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> **GPU kullanımı:** NVIDIA GPU varsa, `requirements.txt` kurulumundan önce PyTorch'u [pytorch.org](https://pytorch.org/get-started/locally/) üzerindeki CUDA'lı komutla kurun. Aksi halde CPU sürümü kurulur ve uygulama CPU'da (daha yavaş) çalışır.

> **Not:** Aynı ortamda `opencv-python` ile `opencv-python-headless` birlikte kuruluysa pencere (`cv2.imshow`) açılmayabilir. Bu durumda headless paketi kaldırın: `pip uninstall opencv-python-headless`

EasyOCR ilk çalıştırmada OCR modellerini (~100 MB) otomatik indirir.

## Kullanım

Videoyu `input/` klasörüne koyun ve çalıştırın:

```bash
# Varsayılan video (input/araba.mp4)
python main.py

# Farklı bir video
python main.py --video input/demo.mp4

# Pencere açmadan, sadece çıktı videosu üret
python main.py --video input/demo.mp4 --no-display --output output/demo_sonuc.mp4

# OCR aday/eleme loglarını görerek çalıştır
python main.py --debug-ocr
```

Pencere açıkken **`q`** tuşu ile çıkılır.

### Komut Satırı Seçenekleri

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--video` | `input/araba.mp4` | Girdi video dosyası |
| `--output` | `output/output.mp4` | Çıktı video dosyası |
| `--camera-id` | `KAMERA_1` | Loglarda görünecek kamera kimliği |
| `--device` | `auto` | `auto`, `cuda` veya `cpu` |
| `--no-display` | — | Pencere göstermeden çalıştır |
| `--no-save` | — | Çıktı videosunu kaydetme |
| `--debug-ocr` | — | OCR aday ve eleme loglarını yazdır |

### Örnek Konsol Çıktısı

```
--- Akıllı Otopark Sistemi | cihaz: cpu | video: input/zzz.mp4 ---
[BİLGİ] Kaynak 24.0 FPS, işlenen 24.0 FPS (her 1 karede bir). Çıkmak için pencerede 'q'.
[ONAY] KAMERA_1 | ID #1 | Plaka: 34ABC123 | Renk: Blue
[BİLGİ] Video sona erdi.
[BİLGİ] Çıktı videosu kaydedildi: output/output.mp4
```

Videoda plakası okunmuş araçlar **yeşil** kutu ve `ID | PLAKA | RENK` etiketiyle, aranmakta olanlar **turuncu** kutuyla gösterilir.

## Nasıl Çalışır?

```
Kare ──► YOLOv8 (araç tespiti) ──► ByteTrack (ID ataması)
                                         │
                                         ▼
                              Araç kesiti ──► OCR kuyruğu (arka plan)
                                                   │
             ┌─────────────────────────────────────┘
             ▼
  Plaka bölgesi adayları (Haar + kontur)
             ▼
  Ön işleme (CLAHE + bilateral, büyütme)
             ▼
  EasyOCR ──► satır birleştirme ──► TR normalizasyonu ──► skor
             ▼
  Skor oylaması: aynı metin ≥ PLATE_LOCK_SCORE ──► plaka kilitlenir + renk tespiti
```

## Yapılandırma

Tüm parametreler [config.py](config.py) içindedir. Öne çıkanlar:

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `TARGET_FPS` | `15` | İşlenecek kare hızı; kaynak daha hızlıysa kare atlanır |
| `YOLO_CONFIDENCE` | `0.35` | Araç tespiti güven eşiği |
| `PLATE_LOCK_SCORE` | `1.20` | Plakanın kilitlenmesi için gereken birikmiş skor |
| `MIN_ACCEPT_CONFIDENCE` | `0.20` | Bu skorun altındaki OCR okumaları elenir |
| `MAX_CANDIDATE_REGIONS` | `1` | Araç başına denenecek plaka bölgesi sayısı |
| `MAX_VARIANTS_PER_CANDIDATE` | `1` | Bölge başına ön işleme varyantı (1–4) |
| `TRACK_TIMEOUT` | `50` | Görünmeyen bir aracın bellekten silinmesi için beklenen kare sayısı |
| `DEVICE` | `auto` | Çıkarım cihazı |

**Doğruluk ve hız dengesi:** Plakalar okunamıyorsa `MAX_CANDIDATE_REGIONS` ve `MAX_VARIANTS_PER_CANDIDATE` değerlerini 2–3'e çıkarın. Bu, okuma oranını artırır ancak OCR süresini uzatır. CPU'da çalışırken `TARGET_FPS` değerini düşürmek OCR'a daha fazla zaman bırakır.

## Testler

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Testler plaka normalizasyonunu, OCR sonucu birleştirmeyi, IoU hesabını ve renk tahminini kapsar. Model veya video gerektirmez.

## Bilinen Sınırlamalar

- Plaka bölgesi bulma klasik görüntü işleme yöntemlerine dayanır. Çok açılı veya düşük çözünürlüklü görüntülerde okuma oranı düşer. Daha yüksek doğruluk için plakaya özel eğitilmiş bir YOLO modeli eklenebilir.
- Veriler yalnızca bellekte tutulur; kalıcı kayıt (veritabanı/CSV) yoktur.
- `supervision` paketindeki `ByteTrack` 0.30 sürümünde kaldırılacağı için bağımlılık `<0.30` ile sabitlenmiştir.
