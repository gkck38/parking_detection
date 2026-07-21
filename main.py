import config
from video_app import SmartParkingApp

if __name__ == "__main__":
    if not config.VIDEO_PATH.exists() or not config.MODEL_PATH.exists():
        print("HATA: video ya da 'yolov8n.pt' dosyaları bulunamadı. Lütfen kontrol edin.")
    else:
        SmartParkingApp().run()
