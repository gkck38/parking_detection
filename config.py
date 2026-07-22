"""
Tüm sabitler ve ayarlar burada. Performans/algılama ayarını buradan yapın.
"""
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
VIDEO_PATH = BASE_DIR / "input/araba.mp4"
OUTPUT_PATH = BASE_DIR / "output/car_tracker_final.mp4"

# YOLOv8 / COCO sınıf adı "motorbike" değil "motorcycle"dır.
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}

# --- OCR TETİKLEME ---
OCR_INTERVAL = 3           # Her N karede bir OCR dener
MAX_OCR_JOBS_IN_FLIGHT = 2  # Aynı anda arka planda bekleyebilecek maksimum OCR işi
                             # (ana döngünün donmasını engelleyen kuyruk sınırı)

# --- PLAKA KESİNLEŞTİRME ---
MIN_PLATE_SAMPLES = 3        # Kesinleşme için minimum örnek
SAMPLE_WINDOW = 10           # Track başına tutulan kayan pencere
MIN_CONSENSUS_RATIO = 0.55   # Ağırlıklı oylamada en iyi adayın alması gereken min. oran

# --- OCR ARAMA DERİNLİĞİ (performans <-> doğruluk dengesi) ---
# Yavaşlık/donma yaşıyorsanız bu ikisini düşürün (örn. 1, 1).
# Plaka hiç bulunmuyorsa artırın (örn. 3, 3).
MAX_CANDIDATE_REGIONS = 2
MAX_VARIANTS_PER_CANDIDATE = 3

EARLY_EXIT_CONFIDENCE = 0.80   # Bu güvene ulaşınca aramayı erken kes
MIN_ACCEPT_CONFIDENCE = 0.35   # DÜZELTME: eskiden çok sıkıydı (0.45 + regex/0.82 şartı),
                                # gerçek plakalar bu yüzden hiç kabul edilmiyordu.

# DÜZELTME (asla kesinleşmeme sorunu): Bir okuma hem plaka formatına tam
# uyuyorsa hem de bu kadar yüksek güvenliyse, birkaç kare daha bekleyip
# örnek biriktirmeye gerek yok — anında kesinleştir. Bu olmadan, her karede
# biraz farklı gürültülü varyantlar geldiğinde (aynı string hiç tekrar
# etmediğinde) oylama asla konsensüse ulaşamıyordu.
INSTANT_CONFIRM_CONFIDENCE = 0.70

# Hata ayıklama: True yapınca her OCR denemesi (bulunamasa/elense bile) konsola yazılır.
# "Plaka hiç algılanmıyor" sorununu teşhis etmek için açın.
DEBUG_OCR = True

# Hata ayıklama: True yapınca OCR'a verilen her aday görüntü diske PNG olarak
# kaydedilir. Loglara güvenmek yerine plakanın gerçekten o kutucuklarda
# olup olmadığını GÖZLE görmek için bunu açıp DEBUG_CROPS_DIR klasörüne bakın.
DEBUG_SAVE_CROPS = True
DEBUG_CROPS_DIR = str(BASE_DIR / "debug_crops")
DEBUG_MAX_SAVED_CROPS = 300  # disk taşmasın diye üst sınır

# DÜZELTME: Arapça'ya dair her şey kaldırıldı — artık sadece Latin alfabesi.
# Esnek Latin plaka filtresi (Türk formatı + genel Avrupa/Latin formatları).
PLATE_RE = re.compile(
    r"^(?:"
    r"\d{2}[A-Z]{1,3}\d{2,4}|"
    r"[A-Z]{1,3}[ -]?[A-Z]{1,2}[ -]?\d{1,4}|"
    r"\d{1,5}[ -]?[A-Z]{1,3}|[A-Z]{1,3}[ -]?\d{1,5}"
    r")$",
    re.IGNORECASE
)