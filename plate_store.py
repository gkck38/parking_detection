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
    locked: bool = False
    candidate_scores: dict = field(default_factory=dict)
    ocr_pending: bool = False

class VehiclePlateStore:
    def __init__(self, ocr_engine, kamera_id: str):
        self.ocr = ocr_engine
        self.kamera_id = kamera_id
        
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

    def run_ocr_task(self, track_id: int, crop: np.ndarray):
        with self.lock:
            if track_id not in self.info:
                self.info[track_id] = VehiclePlateInfo()
            
            info = self.info[track_id]
            
            if info.locked or info.ocr_pending or self.jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT:
                return

            info.ocr_pending = True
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

            # Latin alfabesindeki harf ve rakamları agresifçe zorla
            if not raw_text or not config.PLATE_RE.match(raw_text): 
                return
            
            if raw_text not in info.candidate_scores:
                info.candidate_scores[raw_text] = 0.0
            info.candidate_scores[raw_text] += (raw_conf * 20.0)

            best_candidate = max(info.candidate_scores, key=info.candidate_scores.get)
            info.plate = best_candidate
            info.confidence = info.candidate_scores[best_candidate]

            # PLAKA KİLİTLEME (Doğruluk Odaklı): Eşik geçilirse geçici ID plaka metni olur
            if raw_conf >= config.OCR_MIN_CONFIDENCE and info.candidate_scores[best_candidate] > config.OCR_MIN_PLATE_SCORE and not info.locked:
                info.locked = True
                print(f"\n[BAŞARILI OKUMA] Geçici #{track_id} -> Kalıcı ID: {best_candidate}")
                
                # Multi-Camera (Kör Nokta) eşleştirmesine hazırlık: Vektör (parmak izi) ve renk çıkartılır[cite: 2].
                vektor, renk = self.analiz.analiz_et(crop_copy)
                info.color = renk
                
                # İleride Cosine Similarity ile kullanılmak üzere giriş saati ve renk ile Qdrant'a atılır[cite: 2].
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