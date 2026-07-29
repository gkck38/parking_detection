"""
Akıllı Otopark Kusur Tespit Sistemi - Merkezi Yapılandırma Dosyası
Öncelik: Hız değil, %100 Doğruluk (Accuracy), Plaka Okuma Kesinliği ve Qdrant Altyapısı.
Tüm modüllerin (YOLO, OCR, OpenCV, ByteTrack, Geometri) parametreleri buradan yönetilir.
"""
import os
import re
from pathlib import Path
from enum import Enum

# ==========================================
# 1. PATHS (Dosya ve Dizin Yolları)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"
DEBUG_DIR = BASE_DIR / "debug_crops"
LOG_DIR = BASE_DIR / "logs"

# Dizinleri otomatik oluştur
for d in [INPUT_DIR, OUTPUT_DIR, MODEL_DIR, DEBUG_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = str(INPUT_DIR / "araba.mp4")
OUTPUT_VIDEO_PATH = str(OUTPUT_DIR / "output.mp4")
MODEL_PATH = str(MODEL_DIR / "yolov8n.pt")
CASCADE_PATH = "haarcascade_russian_plate_number.xml"
CSV_LOG_PATH = str(LOG_DIR / "parking_log.csv")

# ==========================================
# 2. MODEL & DETECTION (YOLO Ayarları)
# ==========================================
YOLO_IMAGE_SIZE = 640
YOLO_CONFIDENCE = 0.35
YOLO_IOU = 0.50
YOLO_MAX_DET = 300

VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}
VEHICLE_CLASSES = set(VEHICLE_CLASS_IDS.values())

# ==========================================
# 3. TRACKING (ByteTrack Ayarları)
# ==========================================
TRACK_BUFFER = 60
MATCH_THRESHOLD = 0.8
TRACK_TIMEOUT = 50
MIN_TRACK_FRAMES = 5

# ==========================================
# 4. OCR (Optik Karakter Tanıma ve Karar Motoru)
# ==========================================
OCR_INTERVAL = 1
MAX_OCR_JOBS_IN_FLIGHT = 2
MIN_PLATE_SAMPLES = 1
SAMPLE_WINDOW = 10
MIN_CONSENSUS_RATIO = 0.40

OCR_MIN_CONFIDENCE = 0.20
OCR_LOCK_CONFIDENCE = 0.70
OCR_MAX_ATTEMPT = 3
OCR_RETRY_DELAY = [5, 10, 15]
OCR_HISTORY_SIZE = 20
OCR_MIN_PLATE_SCORE = 12.0

EARLY_EXIT_CONFIDENCE = 0.70   
MIN_ACCEPT_CONFIDENCE = 0.20   
INSTANT_CONFIRM_CONFIDENCE = 0.70

# ==========================================
# 5. PLATE DETECTION (Geometrik Sınırlar)
# ==========================================
MIN_PLATE_WIDTH = 30
MIN_PLATE_HEIGHT = 10
MAX_PLATE_ANGLE = 30
MIN_ASPECT_RATIO = 1.5
MAX_ASPECT_RATIO = 7.0
MAX_CANDIDATES = 3
MAX_CANDIDATE_REGIONS = 1
MAX_VARIANTS_PER_CANDIDATE = 1

# ==========================================
# 6. IMAGE PROCESSING (Görüntü Ön İşleme)
# ==========================================
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
GAUSSIAN_KERNEL = (5, 5)
BILATERAL_DIAMETER = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75
SHARPEN_WEIGHT = 1.5
GAMMA = 1.5

# ==========================================
# 7. VEHICLE COLOR (Araç Rengi Tespit)
# ==========================================
COLOR_SAMPLE_FRAMES = 15
COLOR_LOCK_THRESHOLD = 15
MIN_COLOR_PIXELS = 300
HSV_SATURATION_LIMIT = 50
HSV_VALUE_LIMIT_LOW = 50
HSV_VALUE_LIMIT_HIGH = 200

COLOR_MAP = {
    "White": (255, 255, 255),
    "Black": (30, 30, 30),
    "Gray": (128, 128, 128),
    "Blue": (255, 0, 0),
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Yellow": (0, 255, 255),
    "Brown": (139, 69, 19),
    "Silver": (192, 192, 192),
    "Unknown": (200, 200, 200)
}

# ==========================================
# 8. MOTION (Hareket ve Kinematik)
# ==========================================
MIN_MOVEMENT = 2.0
MAX_MOVEMENT = 50.0
IOU_SKIP_THRESHOLD = 0.92
CROP_HASH_HISTORY = 10

# ==========================================
# 9. CACHE & MEMORY (Bellek Yönetimi)
# ==========================================
OCR_CACHE_SIZE = 100
FRAME_CACHE_SIZE = 30
MAX_TRACK_MEMORY = 500

# ==========================================
# 10. LOGGING (Kayıt Mekanizmaları)
# ==========================================
SAVE_CSV = True
SAVE_VIDEO = True
SAVE_DEBUG = False # Ağırlık yapmaması için debug kayıtları tamamen kapatıldı
SAVE_FAILED_PLATES = False
SAVE_SUCCESSFUL_PLATES = True

CSV_HEADERS = ["TRACK_ID", "PLATE", "COLOR", "ENTRY_TIME", "EXIT_TIME", "DURATION"]

# ==========================================
# 11. DEBUG (Görselleştirme Katmanları)
# ==========================================
DEBUG_OCR = True
DEBUG_SAVE_CROPS = False # Ağırlık yapmaması için eklendi
DEBUG_CROPS_DIR = str(DEBUG_DIR)

SHOW_BOXES = True
SHOW_LABELS = True
SHOW_TRACK_ID = True
SHOW_FPS = True
SHOW_CONFIDENCE = True
SHOW_COLOR = True
SHOW_STATE = True
SHOW_PLATE_BOX = False
SHOW_PLATE_SCORE = False

# ==========================================
# 12. PERFORMANCE (Donanım ve İplik Yönetimi)
# ==========================================
# Hızdan önce doğruluk: İşlemci yorgunluğunu %80 azaltmak ve OCR'a %100 okuma payı bırakmak için 3 FPS'e sabitlendi[cite: 1].
TARGET_FPS = 15             
USE_CUDA = True
USE_FP16 = True
ENABLE_TORCH_COMPILE = False
ASYNC_OCR = True
MULTI_THREAD_OCR = True

# ==========================================
# 13. REGEX (Düzenli İfadeler)
# ==========================================
# Bütün Latin alfabesini ve rakamları (3-14 karakter) ID olarak kabul eder.
PLATE_RE = re.compile(r"^[A-Z0-9]{3,14}$", re.IGNORECASE)
CITY_CODE_REGEX = re.compile(r"^(0[1-9]|[1-7][0-9]|8[0-1])")
LETTER_REGEX = re.compile(r"[A-Z]+")

# ==========================================
# 14. PLATE VALIDATION (Doğrulama Kuralları)
# ==========================================
ALLOW_SINGLE_LETTER = False
ALLOW_DOUBLE_LETTER = True
ALLOW_TRIPLE_LETTER = True
VERIFY_CITY_CODE = True

# ==========================================
# 15. QDRANT & RE-ID (Çoklu Kamera ve Vektör Kaydı)
# ==========================================
# Kör nokta (kolon/rampa) çözümü ve çoklu kamera Cosine Similarity altyapısı[cite: 2].
QDRANT_STORAGE_PATH = "local_qdrant"
COLLECTION_NAME = "vehicle_embeddings"

# HSV renk histogramından elde edilen matematiksel parmak izi
HUE_BINS = 30
SATURATION_BINS = 32
VECTOR_SIZE = HUE_BINS * SATURATION_BINS 

HANDOFF_TIME_WINDOW_SECONDS = 120
SIMILARITY_THRESHOLD = 0.80
REFRESH_INTERVAL_SECONDS = 5.0

# ==========================================
# 16. STATE MACHINE (Durum Makinesi)
# ==========================================
class TrackState(Enum):
    SEARCHING = "SEARCHING"
    READING = "READING"
    VERIFYING = "VERIFYING"
    LOCKED = "LOCKED"
    LOST = "LOST"
    EXITED = "EXITED"