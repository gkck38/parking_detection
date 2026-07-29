import threading
from datetime import datetime
import config
from vehicle_color import VehicleColorEstimator

class VehiclePlateStore:
    def __init__(self, ocr_engine, kamera_id):
        self.ocr = ocr_engine
        self.kamera_id = kamera_id
        self.color_estimator = VehicleColorEstimator()
        
        self.info = {}
        self.lock = threading.Lock()
        self.jobs_in_flight = 0
        
        # DİKKAT: CSV veya loglama işlemleri patronun isteği üzerine tamamen silindi.
        # os.path.exists(config.CSV_LOG_PATH) bloğu kazındı. Sistem sadece bellekte (RAM) çalışır.

    def run_ocr_task(self, track_id, crop):
        with self.lock:
            if track_id not in self.info:
                # Artık reads listesi değil, skor puanlarını toplayacağımız 'scores' sözlüğü var
                self.info[track_id] = {"plate": None, "locked": False, "pending": False, "scores": {}}
            
            info = self.info[track_id]
            if info["locked"] or info["pending"] or self.jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT:
                return

            info["pending"] = True
            self.jobs_in_flight += 1

        self._worker(track_id, crop)

    def _worker(self, track_id, crop):
        text, conf = self.ocr.read_best(crop)
        
        with self.lock:
            self.jobs_in_flight = max(0, self.jobs_in_flight - 1)
            info = self.info.get(track_id)
            if not info: return
            
            info["pending"] = False

            # Sıfırdan büyük güven skoru aldıysa değerlendirmeye al
            if text and conf > 0:
                if text not in info["scores"]:
                    info["scores"][text] = 0.0
                
                # Gelen metnin güven skorunu havuza ekle
                info["scores"][text] += conf
                
                # KALİTE OYLAMASI: Toplam skor 1.20'yi geçerse kilitlenir. 
                # (Çöp okumalar engel teşkil etmez)
                if info["scores"][text] >= 1.20 and not info["locked"]:
                    info["locked"] = True
                    info["plate"] = text
                    
                    # Renk hesabı işlemciyi yormamak için sadece kilitlenme anında 1 kere yapılır
                    renk = self.color_estimator.estimate(crop)
                    info["color"] = renk
                    
                    print(f"\n[SİSTEM ONAYI] ID: #{track_id} | Plaka: {text} | Renk: {renk}")

    def get_plate_info(self, track_id):
        return self.info.get(track_id)

    def clear_lost_track(self, track_id):
        # Araç ekrandan çıkınca RAM'den temizle, bellek şişmesin
        with self.lock:
            if track_id in self.info:
                del self.info[track_id]

    def shutdown(self):
        # Diske yazma veya DB olmadığı için kapatılacak bir şey yok
        pass