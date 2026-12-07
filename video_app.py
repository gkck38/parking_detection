"""Video akışını işleyen ana uygulama: tespit, takip, plaka okuma ve görselleştirme."""
import time

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

import config
from plate_ocr import PlateReader
from plate_store import VehiclePlateStore


class SmartParkingApp:
    def __init__(self, camera_id: str, video_path: str, device: str,
                 display: bool = config.DISPLAY, save_video: bool = config.SAVE_VIDEO,
                 output_path: str = config.OUTPUT_VIDEO_PATH):
        self.camera_id = camera_id
        self.video_path = video_path
        self.device = device
        self.display = display
        self.save_video = save_video
        self.output_path = output_path

        self.model = YOLO(config.MODEL_PATH)
        self.tracker = None  # Kaynak FPS bilindiğinde run() içinde oluşturulur

        ocr_engine = PlateReader(device=device)
        self.plate_store = VehiclePlateStore(ocr_engine, camera_id)

        # track_id -> en son görüldüğü işlenmiş kare numarası
        self.last_seen = {}
        self.processed_frames = 0

    def _draw(self, frame, track_id, box):
        x1, y1, x2, y2 = box
        info = self.plate_store.get_plate_info(track_id)
        if info and info["locked"]:
            label = f"ID {track_id} | {info['plate']} | {info.get('color') or '...'}"
            color = config.COLOR_LOCKED
        else:
            label = f"Taraniyor... #{track_id}"
            color = config.COLOR_SEARCHING

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 4, y1 - 6)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 4), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def process_frame(self, frame):
        self.processed_frames += 1
        results = self.model.predict(
            frame, imgsz=config.YOLO_IMAGE_SIZE, conf=config.YOLO_CONFIDENCE,
            iou=config.YOLO_IOU, classes=list(config.VEHICLE_CLASS_IDS.keys()),
            device=self.device, verbose=False,
        )[0]
        # Sınıf filtresi (yalnızca araçlar) predict(classes=...) ile uygulanır
        detections = sv.Detections.from_ultralytics(results)
        detections = self.tracker.update_with_detections(detections)

        h, w = frame.shape[:2]
        if detections.tracker_id is not None:
            for track_id, bbox in zip(detections.tracker_id, detections.xyxy):
                track_id = int(track_id)
                self.last_seen[track_id] = self.processed_frames

                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                self.plate_store.submit(track_id, frame[y1:y2, x1:x2])
                self._draw(frame, track_id, (x1, y1, x2, y2))

        # Uzun süre görünmeyen izleri bellekten temizle. Tek karelik tespit
        # kayıplarında okunmuş plakanın silinmemesi için zaman aşımı kullanılır.
        expired = [tid for tid, seen in self.last_seen.items()
                   if self.processed_frames - seen > config.TRACK_TIMEOUT]
        for tid in expired:
            self.plate_store.clear_track(tid)
            del self.last_seen[tid]

        return frame

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı (codec/format desteklenmiyor olabilir): {self.video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or np.isnan(video_fps):
            video_fps = 30.0
        frame_skip = max(1, int(video_fps / config.TARGET_FPS))
        effective_fps = video_fps / frame_skip
        frame_interval = 1.0 / effective_fps

        self.tracker = sv.ByteTrack(
            track_activation_threshold=config.TRACK_ACTIVATION_THRESHOLD,
            lost_track_buffer=config.TRACK_BUFFER,
            minimum_matching_threshold=config.MATCH_THRESHOLD,
            frame_rate=effective_fps,
        )

        writer = None
        if self.save_video:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(self.output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     effective_fps, (width, height))
            if not writer.isOpened():
                print(f"[UYARI] Çıktı videosu oluşturulamadı: {self.output_path}")
                writer = None

        print(f"[BİLGİ] Kaynak {video_fps:.1f} FPS, işlenen {effective_fps:.1f} FPS "
              f"(her {frame_skip} karede bir). Çıkmak için pencerede 'q'.")

        frame_count = 0
        fps_avg = 0.0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[BİLGİ] Video sona erdi.")
                    break

                frame_count += 1
                if frame_count % frame_skip != 0:
                    continue

                start = time.perf_counter()
                frame = self.process_frame(frame)
                elapsed = time.perf_counter() - start
                fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / max(elapsed, 1e-6)) if fps_avg else 1.0 / max(elapsed, 1e-6)

                if config.SHOW_FPS:
                    cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10, frame.shape[0] - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                if writer is not None:
                    writer.write(frame)

                if self.display:
                    cv2.imshow(config.WINDOW_NAME, cv2.resize(frame, config.DISPLAY_SIZE))
                    # Gerçek zamanlı oynatım hızını korumak için kalan süre kadar bekle
                    wait_ms = max(1, int((frame_interval - elapsed) * 1000))
                    if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                        print("[BİLGİ] Kullanıcı tarafından durduruldu.")
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                print(f"[BİLGİ] Çıktı videosu kaydedildi: {self.output_path}")
            self.plate_store.shutdown()
            if self.display:
                cv2.destroyAllWindows()
