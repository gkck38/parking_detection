"""
Smart Parking - Ana Kontrol Merkezi (Tek Kamera & Doğruluk Odaklı)
YOLO -> ByteTrack -> Color -> Aggressive OCR -> Qdrant Embedding
"""
import os
import csv
import cv2
import numpy as np
import time
import hashlib
from datetime import datetime
import torch
import supervision as sv
from ultralytics import YOLO

import config
from plate_ocr import PlateReader
from plate_store import VehiclePlateStore
from vehicle_color import VehicleColorEstimator

class SmartParkingApp:
    def __init__(self, kamera_id: str, video_yolu: str):
        self.kamera_id = kamera_id
        self.video_yolu = video_yolu
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(config.MODEL_PATH)).to(device)
        self.ocr_engine = PlateReader(device)
        self.tracker = sv.ByteTrack(frame_rate=config.TARGET_FPS)
        self.plate_store = VehiclePlateStore(self.ocr_engine, kamera_id)
        self.color_estimator = VehicleColorEstimator()
        
        self.selected_classes = [c for c, n in self.model.names.items() if n in config.VEHICLE_CLASSES]
        
        self.vehicle_colors = {}
        self.entry_times = {}
        self.last_seen = {}
        self.track_states = {}
        self.frame_index = 0
        
        self.track_centers = {}
        self.color_votes = {}
        self.crop_hashes = {}
        
        self.csv_file = config.CSV_LOG_PATH
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, mode='w', newline='') as f:
                csv.writer(f).writerow(config.CSV_HEADERS)

    def update_track_information(self, track_id, bbox, crop):
        if track_id not in self.entry_times:
            self.entry_times[track_id] = datetime.now()
            self.track_states[track_id] = config.TrackState.SEARCHING.value
            self.color_votes[track_id] = []
            self.vehicle_colors[track_id] = "Unknown"
            
        self.last_seen[track_id] = datetime.now()
        
        cx, cy = (bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2
        is_stationary = False
        if track_id in self.track_centers:
            px, py = self.track_centers[track_id]
            dist = np.sqrt((cx - px)**2 + (cy - py)**2)
            if dist < config.MIN_MOVEMENT: 
                is_stationary = True
        self.track_centers[track_id] = (cx, cy)
        
        # Araç Rengi Belirleme
        if len(self.color_votes[track_id]) < config.COLOR_SAMPLE_FRAMES:
            c = self.color_estimator.estimate(crop)
            self.color_votes[track_id].append(c)
            if len(self.color_votes[track_id]) == config.COLOR_SAMPLE_FRAMES:
                self.vehicle_colors[track_id] = max(set(self.color_votes[track_id]), key=self.color_votes[track_id].count)
                
        # State Güncelleme
        store_info = self.plate_store.info.get(track_id)
        if store_info:
            if store_info.locked:
                self.track_states[track_id] = config.TrackState.LOCKED.value
            elif store_info.ocr_pending:
                self.track_states[track_id] = config.TrackState.READING.value
                    
        return is_stationary

    def trigger_ocr(self, track_id, is_stationary, crop):
        # Eğer plaka çoktan kesinleştiyse işlemciyi yorma (Early Exit)
        if self.track_states.get(track_id) == config.TrackState.LOCKED.value:
            return
            
        h = hashlib.md5(crop.tobytes()).hexdigest()
        if self.crop_hashes.get(track_id) == h and not is_stationary:
            return 
            
        self.crop_hashes[track_id] = h
        self.plate_store.run_ocr_task(track_id, crop, self.frame_index)

    def draw_ui(self, frame, detections, fps):
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if detections.tracker_id is None:
            return frame
            
        for track_id, bbox, conf in zip(detections.tracker_id, detections.xyxy, detections.confidence):
            track_id = int(track_id)
            x1, y1, x2, y2 = map(int, bbox)
            
            plate = self.plate_store.get_best_plate(track_id) or f"Taraniyor(#{track_id})"
            color = self.vehicle_colors.get(track_id, "...")
            state = self.track_states.get(track_id, "")
            
            box_color = (0, 255, 0) if state == config.TrackState.LOCKED.value else (0, 165, 255)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            
            label = f"ID: {plate} | {color}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + w, y1), box_color, -1)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
        return frame

    def process_frame(self, frame):
        results = self.model.predict(frame, imgsz=config.YOLO_IMAGE_SIZE, conf=config.YOLO_CONFIDENCE, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[np.isin(detections.class_id, self.selected_classes)]
        detections = self.tracker.update_with_detections(detections)
        
        if detections.tracker_id is not None:
            for track_id, bbox in zip(detections.tracker_id, detections.xyxy):
                track_id = int(track_id)
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]
                
                if crop.size > 0:
                    is_stat = self.update_track_information(track_id, bbox, crop)
                    self.trigger_ocr(track_id, is_stat, crop)
                    
        return detections

    def run(self):
        cap = cv2.VideoCapture(self.video_yolu)
        last_frame_time = time.perf_counter()
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            current_time = time.perf_counter()
            # FPS Kısıtlaması: İşlemciyi korur, OCR'a zaman tanır[cite: 17].
            if (current_time - last_frame_time) < (1.0 / config.TARGET_FPS):
                continue
                
            fps = 1.0 / (current_time - last_frame_time)
            last_frame_time = current_time
            self.frame_index += 1
            
            detections = self.process_frame(frame)
            ui_frame = self.draw_ui(frame, detections, fps)
            
            cv2.imshow("Smart Parking - Karar Motoru", cv2.resize(ui_frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        self.plate_store.shutdown()
        cv2.destroyAllWindows()