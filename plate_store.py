import threading
import csv
import os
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
        
        # CSV / Tablo log dosyasının var olduğundan ve başlıkların yazıldığından emin ol
        if not os.path.exists(config.CSV_LOG_PATH):
            with open(config.CSV_LOG_PATH, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(config.CSV_HEADERS)

    def clear_lost_track(self, track_id: int):
        with self.lock:
            if track_id in self.info:
                del self.info[track_id]

    def get_best_plate(self, track_id: int):
        info = self.info.get(track_id)
        if info and info.locked:
            return info.plate
        return None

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

        # Thread kullanmadan doğrudan fonksiyonu çağır
        self._ocr_worker(track_id, crop_copy)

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

            if not raw_text: 
                return
            
            # Sadece boşlukları ve özel karakterleri at, uluslararası formata izin ver
            clean_text = "".join(ch for ch in raw_text if ch.isalnum()).upper()
            
            if len(clean_text) < 4 or len(clean_text) > 12:
                return

            if clean_text not in info.candidate_scores:
                # Hem güven skorunu hem de o plakanın kaç kere okunduğunu (frekans) tutuyoruz
                info.candidate_scores[clean_text] = {"score": 0.0, "count": 0}
            
            # Skorlama ve Frekans artırımı
            add_score = raw_conf if raw_conf > 0 else 0.5
            info.candidate_scores[clean_text]["score"] += add_score
            info.candidate_scores[clean_text]["count"] += 1

            # En yüksek toplam skora sahip plakayı bul
            best_candidate = max(info.candidate_scores, key=lambda k: info.candidate_scores[k]["score"])
            best_data = info.candidate_scores[best_candidate]
            
            info.plate = best_candidate
            info.confidence = best_data["score"]

            # PLAKA KİLİTLEME ŞARTI (Temporal Consensus - Zaman Tabanlı Doğrulama)
            # Bir plakanın kilitlenmesi için en az 3 farklı karede tutarlı okunmuş olması gerekir.
            if best_data["count"] >= 3 and best_data["score"] >= 1.5 and not info.locked:
                info.locked = True
                
                # Aracın rengini ve vektör parmak izini çıkar
                vektor, renk = self.analiz.analiz_et(crop_copy)
                info.color = renk
                giris_saati_str = info.entry_time.strftime("%Y-%m-%d %H:%M:%S")
                
                print(f"\n[SİSTEM ONAYI] ID: #{track_id} | Kesinleşen Plaka: {best_candidate} ({best_data['count']} karede doğrulandı) | Renk: {renk}")

                # 1. Tabloya (CSV / Veritabanı) Kayıt Ekleme
                with open(config.CSV_LOG_PATH, mode='a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([track_id, best_candidate, renk, giris_saati_str, "GIRDI"])

                # 2. Qdrant Vektör Veritabanına Kayıt
                self.reid_db.arac_kaydet(
                    plaka=best_candidate,
                    kamera_id=self.kamera_id,
                    renk=renk,
                    giris_saati=giris_saati_str,
                    vektor=vektor
                )

    def shutdown(self):
        self.executor.shutdown(wait=True)
        self.reid_db.kapat()