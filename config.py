"""
Akıllı Otopark - Merkezi Yapılandırma

Tüm modüllerin (YOLO, ByteTrack, OCR, renk tespiti, görselleştirme)
parametreleri buradan yönetilir. Komut satırı argümanları (main.py)
bu değerlerin bir kısmını çalışma anında geçersiz kılabilir.
"""
import re
from pathlib import Path

# ==========================================
# 1. DİZİNLER VE DOSYALAR
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

VIDEO_PATH = str(INPUT_DIR / "araba.mp4")
OUTPUT_VIDEO_PATH = str(OUTPUT_DIR / "output.mp4")
MODEL_PATH = str(MODEL_DIR / "yolov8n.pt")

# ==========================================
# 2. DONANIM
# ==========================================
# "auto": CUDA varsa GPU, yoksa CPU kullanılır. "cuda" veya "cpu" ile zorlanabilir.
DEVICE = "auto"

# ==========================================
# 3. ARAÇ TESPİTİ (YOLO)
# ==========================================
YOLO_IMAGE_SIZE = 640
YOLO_CONFIDENCE = 0.35
YOLO_IOU = 0.50

# COCO sınıf kimlikleri
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ==========================================
# 4. TAKİP (ByteTrack)
# ==========================================
TRACK_ACTIVATION_THRESHOLD = 0.25
TRACK_BUFFER = 60            # Kayıp izin ByteTrack tarafından tutulacağı kare sayısı
MATCH_THRESHOLD = 0.8
# Bir iz bu kadar işlenen kare boyunca görünmezse plaka bilgisi bellekten silinir.
TRACK_TIMEOUT = 50

# ==========================================
# 5. PLAKA OKUMA (OCR)
# ==========================================
OCR_LANGUAGES = ["en"]
MAX_OCR_JOBS_IN_FLIGHT = 2          # Aynı anda kuyrukta bekleyebilecek OCR işi
MIN_ACCEPT_CONFIDENCE = 0.20        # Bu skorun altındaki okumalar elenir
EARLY_EXIT_CONFIDENCE = 0.70        # Bu skora ulaşan okuma sonrası diğer adaylar denenmez
PLATE_LOCK_SCORE = 1.20             # Aynı metnin birikmiş skoru bunu geçince plaka kilitlenir
MAX_CANDIDATE_REGIONS = 1           # Araç başına denenecek plaka bölgesi sayısı
MAX_VARIANTS_PER_CANDIDATE = 1      # Bölge başına ön işleme varyantı sayısı (1-4)
OCR_UPSCALE_WIDTH = 320             # Küçük plaka kesitleri bu genişliğe büyütülür

# ==========================================
# 6. PLAKA BÖLGESİ GEOMETRİSİ
# ==========================================
MIN_PLATE_WIDTH = 40
MIN_PLATE_HEIGHT = 12
MIN_ASPECT_RATIO = 1.5
MAX_ASPECT_RATIO = 7.0

# ==========================================
# 7. GÖRÜNTÜ ÖN İŞLEME
# ==========================================
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
BILATERAL_DIAMETER = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75
GAMMA = 1.5

# ==========================================
# 8. PLAKA DOĞRULAMA
# ==========================================
PLATE_RE = re.compile(r"^[A-Z0-9]{3,14}$")
# Türkiye plaka formatı: il kodu (01-81) + 1-3 harf + 2-4 rakam
TR_PLATE_RE = re.compile(r"^(0[1-9]|[1-7][0-9]|8[01])[A-Z]{1,3}\d{2,4}$")

# ==========================================
# 9. GÖRSELLEŞTİRME VE ÇIKTI
# ==========================================
TARGET_FPS = 15                     # İşlenecek kare hızı (kaynak video daha hızlıysa kare atlanır)
DISPLAY = True                      # Pencere göster
DISPLAY_SIZE = (1280, 720)
WINDOW_NAME = "Smart Parking"
SAVE_VIDEO = True                   # İşlenmiş videoyu OUTPUT_VIDEO_PATH'e kaydet
SHOW_FPS = True
DEBUG_OCR = False                   # OCR aday/eleme loglarını konsola yaz

COLOR_LOCKED = (0, 255, 0)          # BGR - plakası okunmuş araç
COLOR_SEARCHING = (0, 165, 255)     # BGR - plaka aranıyor
