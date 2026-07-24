import os
import config
from video_app import SmartParkingApp

if __name__ == "__main__":
    print("--- Akıllı Otopark Sistemi Başlatılıyor ---")
    
    # Modelin varlığını kontrol et
    if not os.path.exists(config.MODEL_PATH):
        print(f"HATA: '{config.MODEL_PATH}' modeli bulunamadı. Lütfen dosya yolunu kontrol edin.")
    else:
        # Doğruluk testlerini yapacağımız ana video yolu config üzerinden alınır
        test_videosu = config.VIDEO_PATH
        
        if not os.path.exists(test_videosu):
             print(f"HATA: '{test_videosu}' videosu bulunamadı. Lütfen input klasörünü kontrol edin.")
        else:
            # Karar Motoru ve Ana Uygulamayı Başlat
            # İleride 2. veya 3. kamerayı ekleyeceğimiz zaman altyapı hazır.
            sistem = SmartParkingApp(kamera_id="KAMERA_1", video_yolu=test_videosu)
            
            try:
                sistem.run()
            except KeyboardInterrupt:
                print("\nSistem kullanıcı tarafından durduruldu.")
            finally:
                print("Veritabanı bağlantıları kapatılıyor...")