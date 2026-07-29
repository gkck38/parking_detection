import os
import sys
import cv2
import numpy as np
import time
import supervision as sv
from ultralytics import YOLO
import config

from plate_store import VehiclePlateStore
from plate_ocr import PlateReader

class SmartParkingApp:
    def __init__(self, kamera_id: str, video_yolu: str):
        self.kamera_id = kamera_id
        self.video_yolu = video_yolu
        
        # --- CRASH (ANINDA KAPANMA) ÖNLEYİCİ KALKAN ---
        if not os.path.exists(self.video_yolu):
            print(f"\n[ŞİDDETLİ HATA] Video dosyası bulunamadı!")
            print(f"Aranan Yol: {self.video_yolu}")
            input("Kapatmak için ENTER'a bas...") # Terminalin anında kapanmasını engeller
            sys.exit(1)
            
        test_cap = cv2.VideoCapture(self.video_yolu)
        if not test_cap.isOpened():
            print(f"\n[ŞİDDETLİ HATA] Dosya var ama OpenCV videoyu açamıyor (Codec/Format bozuk olabilir).")
            input("Kapatmak için ENTER'a bas...")
            sys.exit(1)
        test_cap.release()
        # ----------------------------------------------
        
        # YOLO ile tespit, ByteTrack ile takip
        self.model = YOLO(config.MODEL_PATH) 
        self.tracker = sv.ByteTrack(frame_rate=config.TARGET_FPS)
        
        self.ocr_engine = PlateReader(device="cuda")
        self.plate_store = VehiclePlateStore(self.ocr_engine, self.kamera_id)
        
        self.active_tracks = set()

    def process_frame(self, frame):
        results = self.model.predict(frame, conf=0.35, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Sadece araçları (car, motorcycle, bus, truck) filtrele
        detections = detections[np.isin(detections.class_id, [2, 3, 5, 7])] 
        detections = self.tracker.update_with_detections(detections)
        
        current_frame_tracks = set()
        
        if detections.tracker_id is not None:
            for track_id, bbox in zip(detections.tracker_id, detections.xyxy):
                track_id = int(track_id)
                current_frame_tracks.add(track_id)
                self.active_tracks.add(track_id)
                
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]
                
                if crop.size > 0:
                    # Plaka okumayı zorla (Doğruluk öncelikli)
                    self.plate_store.run_ocr_task(track_id, crop)
                    
                # Arayüz Çizimi
                # Arayüz Çizimi
                plate_info = self.plate_store.get_plate_info(track_id)
                if plate_info and plate_info.get("locked"):
                    # Artık RAM'den anında rengi de çekiyoruz
                    atanan_renk = plate_info.get("color", "Unknown")
                    label = f"ID: {track_id} | {plate_info['plate']} | {atanan_renk}"
                    color = (0, 255, 0) # Yeşil
                else:
                    label = f"Taraniyor... #{track_id}"
                    color = (0, 165, 255) # Turuncu
                    
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ID Sızmasını Önle: Çıkan aracı bellekten sil
        lost_tracks = self.active_tracks - current_frame_tracks
        for lost_id in lost_tracks:
            self.plate_store.clear_lost_track(lost_id)
            self.active_tracks.remove(lost_id)
            
        return frame

    def run(self):
        cap = cv2.VideoCapture(self.video_yolu)
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps == 0 or np.isnan(video_fps): 
            video_fps = 30.0
            
        frame_skip = max(1, int(video_fps / config.TARGET_FPS))
        frame_count = 0
        
        print("\n--- Sistem Real-Time Akışa Geçiyor ---")
        
        while True:
            ret, frame = cap.read()
            if not ret: 
                print("\n[BİLGİ] Video sona erdi.")
                input("Kapatmak için ENTER'a bas...") # Anında kapanmayı önler
                break
            
            frame_count += 1
            
            # FPS yavaşlatma taktiği: Bilgisayarı %80 rahatlatarak OCR'a zaman kazandırır[cite: 1]
            if frame_count % frame_skip != 0:
                continue
            
            processed_frame = self.process_frame(frame)
            cv2.imshow("Smart Parking - Dogruluk Odakli", cv2.resize(processed_frame, (1280, 720)))
            
            # Realtime akışı garanti etmek için gecikme (Örn: 3 FPS için ~333ms)
            delay = int(1000 / config.TARGET_FPS)
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
                
        cap.release()
        self.plate_store.shutdown()
        cv2.destroyAllWindows()