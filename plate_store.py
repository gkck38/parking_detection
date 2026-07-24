import time
import threading
from datetime import datetime
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import numpy as np

import config
from plate_ocr import PlateReader
from reid_core import AracAnalizMotoru, QdrantReIDYoneticisi

def edit_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2): return edit_distance(s2, s1)
    if len(s2) == 0: return len(s1)
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            dl = curr[j] + 1
            sub = prev[j] + (c1 != c2)
            curr.append(min(ins, dl, sub))
        prev = curr
    return prev[-1]

@dataclass
class VehiclePlateInfo:
    plate: str | None = None
    confidence: float = 0.0
    color: str | None = None
    entry_time: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)
    ocr_attempts: int = 0
    successful_reads: int = 0
    locked: bool = False
    inactive: bool = False
    candidate_scores: dict = field(default_factory=dict)
    
    last_ocr_frame: int = -999
    ocr_pending: bool = False

class VehiclePlateStore:
    def __init__(self, ocr_engine: PlateReader, kamera_id: str):
        self.ocr = ocr_engine
        self.kamera_id = kamera_id
        
        self.info = {}  
        self.plate_owner = {} 
        
        self.reid_db = QdrantReIDYoneticisi()
        self.analiz = AracAnalizMotoru()
        
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_OCR_JOBS_IN_FLIGHT)
        self.jobs_in_flight = 0

    def get_best_plate(self, track_id: int):
        info = self.info.get(track_id)
        if info and info.plate:
            return info.plate
        return None

    def run_ocr_task(self, track_id: int, crop: np.ndarray, frame_index: int):
        with self.lock:
            if track_id not in self.info:
                self.info[track_id] = VehiclePlateInfo()
            
            info = self.info[track_id]
            
            # Doğruluk odaklıyız, gecikmeleri minimize edip sürekli tarıyoruz
            delay = 3 if info.ocr_attempts > 0 else 0
            
            if (frame_index - info.last_ocr_frame) < delay:
                return

            if info.ocr_pending or self.jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT:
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

            if not raw_text: return
            
            info.successful_reads += 1
            print(f"[LOG] OCR OKUMA BAŞARILI: #{track_id} -> {raw_text} (Güven: {raw_conf:.2f})")

            merged = False
            for candidate in list(info.candidate_scores.keys()):
                if edit_distance(raw_text, candidate) <= 1:
                    info.candidate_scores[candidate] += (raw_conf * 20.0)
                    merged = True
                    break
                    
            if not merged:
                info.candidate_scores[raw_text] = raw_conf * 20.0

            best_candidate = max(info.candidate_scores, key=info.candidate_scores.get)
            info.plate = best_candidate
            info.confidence = info.candidate_scores[best_candidate]

            # İlk sağlam okumada bile plakayı kilitle (Doğruluk Önceliği)
            if raw_conf > 0.70 and info.candidate_scores[best_candidate] > 10.0 and not info.locked:
                info.locked = True
                print(f"[LOG] ID KİLİTLENDİ: Geçici #{track_id} -> Kalıcı ID: {best_candidate}")
                
                self.plate_owner[best_candidate] = track_id
                
                # Qdrant Vektörleştirme ve Kayıt[cite: 18]
                vektor, _ = self.analiz.analiz_et(crop_copy)
                self.reid_db.arac_kaydet(
                    plaka=best_candidate,
                    kamera_id=self.kamera_id,
                    renk=info.color or "Unknown",
                    vektor=vektor,
                    giris_saati=info.entry_time.timestamp()
                )

    def shutdown(self):
        self.executor.shutdown(wait=True)
        self.reid_db.kapat()