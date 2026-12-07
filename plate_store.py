"""
Araç bazında plaka okuma durumunu tutar ve OCR işlerini arka planda yürütür.

Her iz (track) için okunan metinlerin skorları biriktirilir; aynı metin
config.PLATE_LOCK_SCORE eşiğini geçtiğinde plaka "kilitlenir" ve o araç için
OCR durdurulur. Veriler yalnızca bellekte tutulur.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import config
from vehicle_color import VehicleColorEstimator


class VehiclePlateStore:
    def __init__(self, ocr_engine, camera_id: str, async_ocr: bool = True):
        self.ocr = ocr_engine
        self.camera_id = camera_id
        self.color_estimator = VehicleColorEstimator()

        self.info = {}
        self.lock = threading.Lock()
        self.jobs_in_flight = 0

        # EasyOCR okuyucusu iş parçacığı güvenli olmadığından tek işçi kullanılır.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr") if async_ocr else None

    def submit(self, track_id: int, crop):
        """İz için plaka henüz kilitlenmediyse OCR işi kuyruğa ekler."""
        with self.lock:
            info = self.info.setdefault(
                track_id, {"plate": None, "color": None, "locked": False, "pending": False, "scores": {}}
            )
            if info["locked"] or info["pending"] or self.jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT:
                return
            info["pending"] = True
            self.jobs_in_flight += 1

        # Ana döngü kareyi değiştirmeye devam edeceği için kesitin kopyası gönderilir.
        crop = crop.copy()
        if self._executor is None:
            self._worker(track_id, crop)
        else:
            self._executor.submit(self._worker, track_id, crop)

    def _worker(self, track_id: int, crop):
        try:
            text, conf = self.ocr.read_best(crop)
        except Exception as exc:
            print(f"[HATA] OCR başarısız (ID #{track_id}): {exc}")
            text, conf = None, -1.0

        newly_locked = False
        with self.lock:
            self.jobs_in_flight = max(0, self.jobs_in_flight - 1)
            info = self.info.get(track_id)
            if info is None:  # İz bu arada silinmiş
                return
            info["pending"] = False

            if text and conf > 0 and not info["locked"]:
                info["scores"][text] = info["scores"].get(text, 0.0) + conf
                if info["scores"][text] >= config.PLATE_LOCK_SCORE:
                    info["locked"] = True
                    info["plate"] = text
                    newly_locked = True

        if newly_locked:
            # Renk yalnızca kilitlenme anında bir kez hesaplanır.
            color = self.color_estimator.estimate(crop)
            with self.lock:
                if track_id in self.info:
                    self.info[track_id]["color"] = color
            print(f"[ONAY] {self.camera_id} | ID #{track_id} | Plaka: {text} | Renk: {color}")

    def get_plate_info(self, track_id: int):
        """İzin durumunun bir kopyasını döndürür (yoksa None)."""
        with self.lock:
            info = self.info.get(track_id)
            return dict(info) if info else None

    def clear_track(self, track_id: int):
        with self.lock:
            self.info.pop(track_id, None)

    def shutdown(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
