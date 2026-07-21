"""
Ana uygulama: YOLO tespiti + ByteTrack takibi + görselleştirme + video I/O.
OCR artık asenkron olduğu için bu döngü hiçbir zaman OCR'ı beklemez.
"""
import os
import warnings

os.environ["FLAGS_use_mkldnn"] = "0"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*quantized tensor creation functions.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*pin_memory.*no accelerator is found.*", category=UserWarning)

import cv2
import numpy as np
import torch
import supervision as sv

# PyTorch güvenlik yamasını uyguluyoruz
_old_load = torch.load
torch.load = lambda *a, **k: _old_load(*a, **{**k, 'weights_only': False})
try:
    from ultralytics.nn.tasks import DetectionModel
    torch.serialization.add_safe_globals([DetectionModel])
except Exception:
    pass

from ultralytics import YOLO

import config
from plate_ocr import PlateReader
from plate_store import VehiclePlateStore


class SmartParkingApp:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"--- Akıllı Otopark Sistemi Başlatıldı. Donanım: {self.device.upper()} ---")

        self.model = YOLO(str(config.MODEL_PATH)).to(self.device)
        self.ocr_engine = PlateReader(self.device)
        self.video_info = sv.VideoInfo.from_video_path(str(config.VIDEO_PATH))

        thickness = sv.calculate_optimal_line_thickness(resolution_wh=self.video_info.resolution_wh)
        text_scale = sv.calculate_optimal_text_scale(resolution_wh=self.video_info.resolution_wh)

        self.box_annotator = sv.RoundBoxAnnotator(thickness=thickness, color_lookup=sv.ColorLookup.TRACK)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=text_scale, text_thickness=thickness,
            text_position=sv.Position.TOP_CENTER, color_lookup=sv.ColorLookup.TRACK
        )
        self.tracker = sv.ByteTrack(frame_rate=self.video_info.fps)
        self.selected_classes = [cls_id for cls_id, name in self.model.names.items() if name in config.VEHICLE_CLASSES]
        self.plate_store = VehiclePlateStore(self.ocr_engine)

    def run(self):
        capture = cv2.VideoCapture(str(config.VIDEO_PATH))
        config.OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(config.OUTPUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"),
            self.video_info.fps, (self.video_info.width, self.video_info.height)
        )

        frame_index = 0
        try:
            while capture.isOpened():
                ret, frame = capture.read()
                if not ret:
                    break
                frame_index += 1

                results = self.model.predict(frame, imgsz=512, conf=0.35, verbose=False)[0]
                detections = sv.Detections.from_ultralytics(results)
                detections = detections[np.isin(detections.class_id, self.selected_classes)]

                detections = self.tracker.update_with_detections(detections)
                labels = []

                if detections.tracker_id is not None and len(detections.tracker_id) > 0:
                    for track_id, bbox in zip(detections.tracker_id, detections.xyxy):
                        track_id = int(track_id)
                        # Asenkron: bu çağrı asla bloklamaz, en fazla bir OCR
                        # işini arka plan kuyruğuna bırakır ve hemen döner.
                        self.plate_store.update_from_detection(track_id, bbox, frame, frame_index)
                        labels.append(self.plate_store.label_for(track_id))

                    self.label_annotator.annotate(frame, detections=detections, labels=labels)
                    self.box_annotator.annotate(frame, detections=detections)

                writer.write(frame)
                cv2.imshow("Akilli Otopark - Entegre OCR ve Takip", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            capture.release()
            writer.release()
            cv2.destroyAllWindows()
            # Arka planda bekleyen OCR işlerinin bitmesini bekle, sonra kapat.
            self.plate_store.shutdown()
