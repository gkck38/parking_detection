import os
import warnings
import config
from video_app import SmartParkingApp

# PyTorch ve Supervision uyarılarını konsolda gizle
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    print("--- Akıllı Otopark Sistemi Başlatılıyor (Doğruluk Odaklı) ---")
    
    if not os.path.exists(config.MODEL_PATH):
        print(f"HATA: '{config.MODEL_PATH}' modeli bulunamadı.")
    else:
        test_videosu = config.VIDEO_PATH
        
        if not os.path.exists(test_videosu):
             print(f"HATA: '{test_videosu}' videosu bulunamadı.")
        else:
            sistem = SmartParkingApp(kamera_id="KAMERA_1", video_yolu=test_videosu)
            try:
                sistem.run()
            except KeyboardInterrupt:
                print("\nSistem kullanıcı tarafından durduruldu.")
            finally:
                print("Veritabanı bağlantıları kapatılıyor...")