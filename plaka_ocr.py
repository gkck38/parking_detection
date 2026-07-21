import os
import re
import cv2
import torch
import warnings
import numpy as np
import easyocr
import supervision as sv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# --- 1. SİSTEM VE OPTİMİZASYON AYARLARI ---
os.environ["FLAGS_use_mkldnn"] = "0"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore",
    message=".*quantized tensor creation functions.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*no accelerator is found.*",
    category=UserWarning,
)

# PyTorch güvenlik yamasını uyguluyoruz
_old_load = torch.load
torch.load = lambda *a, **k: _old_load(*a, **{**k, 'weights_only': False})
try:
    from ultralytics.nn.tasks import DetectionModel
    torch.serialization.add_safe_globals([DetectionModel])
except Exception:
    pass

from ultralytics import YOLO

# --- 2. SABİT DEĞİŞKENLER VE GİRDİLER ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
VIDEO_PATH = BASE_DIR / "input/araba.mp4" 
OUTPUT_PATH = BASE_DIR / "output/car_tracker_final.mp4"

VEHICLE_CLASSES = {"car", "motorbike", "bus", "truck"}
OCR_INTERVAL = 3 # Sistemi yormamak için her 3 karede bir okuma yapar[cite: 2]
MIN_PLATE_SAMPLES = 3 # Plakanın kesinleşmesi için minimum okuma sayısı

# Çok Dilli Esnek Plaka Filtresi (Türk, Alman, Arap vb.)
PLATE_RE = re.compile(
    r"^(?:"
    r"\d{2}[A-Z]{1,3}\d{2,4}|"                 
    r"[A-Z]{1,3}[ -]?[A-Z]{1,2}[ -]?\d{1,4}|"  
    r"[\u0600-\u06FF\d\s-]{4,10}|"             
    r"\d{1,5}[ -]?[A-Z]{1,3}|[A-Z]{1,3}[ -]?\d{1,5}" 
    r")$", 
    re.UNICODE | re.IGNORECASE
)

# --- 3. OCR VE GÖRÜNTÜ İŞLEME MİMARİSİ ---
def focus_plate_region(image):
    if image is None or image.size == 0:
        return image
    height, width = image.shape[:2]
    top, bottom = int(height * 0.10), height
    left, right = int(width * 0.05), int(width * 0.95)
    focused = image[top:bottom, left:right]
    return focused if focused.size > 0 else image

class PlateOCR:
    def __init__(self, device):
        self.reader = easyocr.Reader(["en","ar"], gpu=(device == "cuda"), verbose=False)

    def _prepare_image(self, image):
        prepared = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = prepared.shape[:2]
        if width < 240:
            scale = 240 / max(width, 1)
            prepared = cv2.resize(prepared, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(prepared, cv2.COLOR_RGB2GRAY) if len(prepared.shape) == 3 else prepared
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enchanced = clahe.apply(gray)
        filtered = cv2.bilateralFilter(enchanced, 7, 50, 50)
        return cv2.cvtColor(filtered, cv2.COLOR_GRAY2RGB)

    def ocr(self, image):
        if image is None or image.size == 0:
            return []
        prepared = self._prepare_image(focus_plate_region(image))
        results = self.reader.readtext(
            prepared, detail=1, paragraph=False, decoder="greedy"
        )
        return [[(bbox, (text, confidence)) for bbox, text, confidence in results]]

def normalize_plate_text(text: str) -> str:
    # OCR'ın uydurduğu Arapça/Farsça rakamları standart Latin rakamlarına (0-9) çevirir.
    arabic_to_latin = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    text = text.translate(arabic_to_latin)
    return re.sub(r"[^\w]", "", text.upper(), flags=re.UNICODE)

def extract_plate_text(ocr_result):
    if not ocr_result or not ocr_result[0]:
        return None
    best_text, best_confidence = None, -1.0
    for line in ocr_result[0]:
        if not line or len(line) < 2: continue
        
        text = normalize_plate_text(line[1][0])
        confidence = float(line[1][1]) if len(line[1]) > 1 else 0.0
        
        if not (4 <= len(text) <= 12): continue

        if confidence < 0.45:
            continue
        
        # HARF KONTROLÜ: OCR harfleri yutup sadece rakam okuduysa güven skorunu katı tut.
        has_letter = any(char.isalpha() for char in text)
        has_digit = any(char.isdigit() for char in text)
        if not has_letter or not has_digit:
            continue
            
        if not PLATE_RE.match(text) and confidence < 0.82: continue
        
        if confidence > best_confidence:
            best_confidence = confidence
            best_text = text
    return best_text   

# --- 4. ARAÇ TAKİBİ VE HAFIZA (BYTE-TRACK ENTEGRASYONU) ---
@dataclass
class PlateHistory:
    samples: list[str] = field(default_factory=list)
    confirmed_plate: str | None = None
    last_seen_frame: int = 0
    last_bbox: tuple[int, int, int, int] | None = None

    def stable_candidate(self, minimum_samples: int) -> str | None:
        if len(self.samples) < minimum_samples:
            return None
        return Counter(self.samples).most_common(1)[0][0]

class VehiclePlateStore:
    def __init__(self, ocr_engine):
        self.ocr = ocr_engine
        self._history_by_track_id = {}
        self._plate_owner_by_text = {}
        self.max_lost_frames = 30

    def _prune_stale_tracks(self, frame_index: int):
        stale_track_ids = []
        for stale_track_id, history in self._history_by_track_id.items():
            if (frame_index - history.last_seen_frame) > self.max_lost_frames:
                stale_track_ids.append(stale_track_id)

        for stale_track_id in stale_track_ids:
            history = self._history_by_track_id.get(stale_track_id)
            if history and history.confirmed_plate:
                owner = self._plate_owner_by_text.get(history.confirmed_plate)
                if owner == stale_track_id:
                    del self._plate_owner_by_text[history.confirmed_plate]
            del self._history_by_track_id[stale_track_id]

    def _looks_like_same_vehicle(self, history: PlateHistory, bbox: tuple[int, int, int, int]) -> bool:
        if history.last_bbox is None:
            return True

        px1, py1, px2, py2 = history.last_bbox
        cx1, cy1, cx2, cy2 = bbox

        prev_w, prev_h = max(1, px2 - px1), max(1, py2 - py1)
        curr_w, curr_h = max(1, cx2 - cx1), max(1, cy2 - cy1)

        prev_cx, prev_cy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        curr_cx, curr_cy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
        center_distance = float(np.hypot(curr_cx - prev_cx, curr_cy - prev_cy))

        size_ref = max(40.0, (prev_w + prev_h + curr_w + curr_h) / 4.0)
        area_ratio = (curr_w * curr_h) / float(prev_w * prev_h)
        if area_ratio < 0.20 or area_ratio > 5.00:
            return False
        if center_distance > (3.0 * size_ref):
            return False
        return True

    def _smart_correction(self, text: str) -> str:
        num_to_char = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}
        char_to_num = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}

        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(cleaned) >= 5:
            best_candidate = cleaned
            best_score = -1
            for letter_len in (1, 2, 3):
                for tail_len in (2, 3, 4):
                    if 2 + letter_len + tail_len != len(cleaned):
                        continue
                    head = "".join(char_to_num.get(ch, ch) for ch in cleaned[:2])
                    body = "".join(num_to_char.get(ch, ch) for ch in cleaned[2 : 2 + letter_len])
                    tail = "".join(char_to_num.get(ch, ch) for ch in cleaned[2 + letter_len :])
                    candidate = f"{head}{body}{tail}"
                    if re.fullmatch(rf"\d{{2}}[A-Z]{{{letter_len}}}\d{{{tail_len}}}", candidate):
                        score = sum(1 for src, dst in zip(cleaned, candidate) if src == dst)
                        if score > best_score:
                            best_score = score
                            best_candidate = candidate
            cleaned = best_candidate

        corrected = list(cleaned)

        def get_neighbor(index, step):
            i = index + step
            while 0 <= i < len(corrected):
                if corrected[i].isalnum():
                    return corrected[i]
                i += step
            return None

        for i in range(len(corrected)):
            c = corrected[i]
            prev_c = get_neighbor(i, -1)
            next_c = get_neighbor(i, 1)

            prev_is_alpha = prev_c.isalpha() if prev_c else False
            next_is_alpha = next_c.isalpha() if next_c else False
            prev_is_digit = prev_c.isdigit() if prev_c else False
            next_is_digit = next_c.isdigit() if next_c else False

            if prev_is_alpha and next_is_alpha and c in num_to_char:
                corrected[i] = num_to_char[c]
            elif prev_is_digit and next_is_digit and c in char_to_num:
                corrected[i] = char_to_num[c]

        return "".join(corrected)

    def label_for(self, track_id: int) -> str:
        history = self._history_by_track_id.get(track_id)
        if history and history.confirmed_plate:
            return history.confirmed_plate
        return f"#{track_id}"

    def update_from_detection(self, track_id: int, bbox, frame: np.ndarray, frame_index: int):
        self._prune_stale_tracks(frame_index)

        x1, y1, x2, y2 = map(int, bbox)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
        current_bbox = (x1, y1, x2, y2)

        if track_id not in self._history_by_track_id:
            self._history_by_track_id[track_id] = PlateHistory(last_seen_frame=frame_index, last_bbox=current_bbox)

        history = self._history_by_track_id[track_id]

        if not self._looks_like_same_vehicle(history, current_bbox):
            if history.confirmed_plate and self._plate_owner_by_text.get(history.confirmed_plate) == track_id:
                del self._plate_owner_by_text[history.confirmed_plate]
            history = PlateHistory(last_seen_frame=frame_index, last_bbox=current_bbox)
            self._history_by_track_id[track_id] = history

        history.last_seen_frame = frame_index
        history.last_bbox = current_bbox
        
        # Donanımı yormama kontrolü[cite: 2]
        if history.confirmed_plate is not None or (frame_index + track_id) % OCR_INTERVAL != 0:
            return

        cropped_vehicle = frame[y1:y2, x1:x2]
        if cropped_vehicle.size == 0 or (x2-x1) < 90 or (y2-y1) < 28:
            return

        ocr_result = self.ocr.ocr(cropped_vehicle)
        raw_plate_text = extract_plate_text(ocr_result)
        
        if raw_plate_text:
            corrected_plate = self._smart_correction(raw_plate_text)
            history.samples.append(corrected_plate)

            candidate = history.stable_candidate(MIN_PLATE_SAMPLES)
            if candidate is None:
                return

            owner_track_id = self._plate_owner_by_text.get(candidate)
            if owner_track_id is not None and owner_track_id != track_id:
                # Aynı plaka aynı anda iki farklı aktif track'e atanmasın.
                history.samples = history.samples[-(MIN_PLATE_SAMPLES - 1):]
                return

            history.confirmed_plate = candidate
            self._plate_owner_by_text[candidate] = track_id
            if history.confirmed_plate:
                print(f"[SİSTEM ONAYI] Geçici ID: #{track_id} -> Kalıcı Plaka: {history.confirmed_plate}")
                
# --- 5. ANA UYGULAMA (APP) ---
class SmartParkingApp:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"--- Akıllı Otopark Sistemi Başlatıldı. Donanım: {self.device.upper()} ---")

        self.model = YOLO(str(MODEL_PATH)).to(self.device)
        self.ocr_engine = PlateOCR(self.device)
        self.video_info = sv.VideoInfo.from_video_path(str(VIDEO_PATH))
        
        thickness = sv.calculate_optimal_line_thickness(resolution_wh=self.video_info.resolution_wh)
        text_scale = sv.calculate_optimal_text_scale(resolution_wh=self.video_info.resolution_wh)

        self.box_annotator = sv.RoundBoxAnnotator(thickness=thickness, color_lookup=sv.ColorLookup.TRACK)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=text_scale, text_thickness=thickness,
            text_position=sv.Position.TOP_CENTER, color_lookup=sv.ColorLookup.TRACK
        )
        self.tracker = sv.ByteTrack(frame_rate=self.video_info.fps)
        self.selected_classes = [cls_id for cls_id, name in self.model.names.items() if name in VEHICLE_CLASSES]
        self.plate_store = VehiclePlateStore(self.ocr_engine)

    def run(self):
        capture = cv2.VideoCapture(str(VIDEO_PATH))
        writer = cv2.VideoWriter(str(OUTPUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), self.video_info.fps, (self.video_info.width, self.video_info.height))
        
        frame_index = 0
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret: break
            frame_index += 1

            # 1. ADIM: YOLO TESPİTİ
            results = self.model.predict(frame, imgsz=512, conf=0.35, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = detections[np.isin(detections.class_id, self.selected_classes)]
            
            # 2. ADIM: BYTETRACK DİJİTAL KİMLİK ATAMA[cite: 3]
            detections = self.tracker.update_with_detections(detections)
            labels = []
            
            # 3. ADIM: OCR PLAKA OKUMA (Çökme engelleme kontrollü)
            if detections.tracker_id is not None and len(detections.tracker_id) > 0:
                for track_id, bbox in zip(detections.tracker_id, detections.xyxy):
                    track_id = int(track_id)
                    self.plate_store.update_from_detection(track_id, bbox, frame, frame_index)
                    labels.append(self.plate_store.label_for(track_id))

                self.label_annotator.annotate(frame, detections=detections, labels=labels)
                self.box_annotator.annotate(frame, detections=detections)

            writer.write(frame)
            cv2.imshow("Akilli Otopark - Entegre OCR ve Takip", frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"): break

        capture.release()
        writer.release()
        cv2.destroyAllWindows()
        
if __name__ == "__main__":
    if not VIDEO_PATH.exists() or not MODEL_PATH.exists():
        print("HATA: 'demo.mp4' veya 'yolov8n.pt' dosyaları bulunamadı. Lütfen kontrol edin.")
    else:
        SmartParkingApp().run()