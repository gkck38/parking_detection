import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import numpy as np
import config

from reid_core import AracAnalizMotoru, QdrantReIDYoneticisi 

@dataclass
class VehiclePlateInfo:
    plate: str | None = None
    confidence: float = 0.0
    color: str | None = None
    entry_time: datetime = field(default_factory=datetime.now)
    ocr_attempts: int = 0
    locked: bool = False
    candidate_scores: dict = field(default_factory=dict)
    ocr_pending: bool = False
    last_ocr_frame: int = -999

class VehiclePlateStore:
    def __init__(self, ocr_engine, kamera_id: str):
        self.ocr = ocr_engine
        self.kamera_id = kamera_id
        
        # ID sızmasını (farklı araçlara aynı plaka atanması) önleyen izole bellek alanı
        self.info = {}  
        self.reid_db = QdrantReIDYoneticisi()
        self.analiz = AracAnalizMotoru()
        
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_OCR_JOBS_IN_FLIGHT)
        self.jobs_in_flight = 0

    def clear_lost_track(self, track_id: int):
        with self.lock:
            if track_id in self.info:
                del self.info[track_id]

    def get_best_plate(self, track_id: int):
        info = self.info.get(track_id)
        if info and info.locked:
            return info.plate
        return None

    def run_ocr_task(self, track_id: int, crop: np.ndarray, frame_index: int):
        with self.lock:
            if track_id not in self.info:
                self.info[track_id] = VehiclePlateInfo()
            
            info = self.info[track_id]
            
            if info.locked or info.ocr_pending or self.jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT:
                return

            if (frame_index - info.last_ocr_frame) < config.OCR_INTERVAL:
                return

            info.ocr_pending = True
            info.last_ocr_frame = frame_index
            self.jobs_in_flight += 1
            crop_copy = crop.copy()

        self.executor.submit(self._ocr_worker, track_id, crop_copy)

    def _ocr_worker(self, track_id: int, crop_copy: np.ndarray):
        try:
            raw_text, raw_conf = self.ocr.read_best(crop_copy)
        except Exception:
            raw_text, raw_conf = None, -1.0

        with self.lock:
            self.jobs_in_flight = max(0, self.jobs_in_flight - 1)
            info = self.info.get(track_id)
            if not info: return
            
            info.ocr_pending = False
            info.ocr_attempts += 1

            # Latin alfabesi ve rakam kontrolü
            if not raw_text or not config.PLATE_RE.match(raw_text): 
                return
            
            if raw_text not in info.candidate_scores:
                info.candidate_scores[raw_text] = 0.0
            info.candidate_scores[raw_text] += (raw_conf * 20.0)

            best_candidate = max(info.candidate_scores, key=info.candidate_scores.get)
            info.plate = best_candidate
            info.confidence = info.candidate_scores[best_candidate]

            # Doğruluk Önceliği: Plaka tespit edildiği an geçici ID kalıcı ID'ye dönüşür
            if raw_conf >= config.OCR_MIN_CONFIDENCE and info.candidate_scores[best_candidate] > config.OCR_MIN_PLATE_SCORE and not info.locked:
                info.locked = True
                print(f"[BAŞARILI] Geçici #{track_id} -> Kalıcı ID: {best_candidate}")
                
                # Gelecekteki kör nokta eşleştirmeleri için matematiksel parmak izi (embedding) çıkartılır[cite: 2].
                vektor, renk = self.analiz.analiz_et(crop_copy)
                info.color = renk
                
                self.reid_db.arac_kaydet(
                    plaka=best_candidate,
                    kamera_id=self.kamera_id,
                    renk=renk,
                    vektor=vektor,
                    giris_saati=info.entry_time.timestamp()
                )

    def shutdown(self):
        self.executor.shutdown(wait=True)
        self.reid_db.kapat()