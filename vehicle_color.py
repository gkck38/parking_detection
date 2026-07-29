import cv2
import numpy as np

class VehicleColorEstimator:
    def __init__(self):
        pass

    def estimate(self, crop):
        if crop is None or crop.size == 0:
            return "Unknown"
        
        # 1. ROI (Region of Interest) Çıkarımı
        # Görüntünün kenarlarındaki asfaltı, gölgeleri ve camları dışlamak için 
        # sadece merkezdeki %60'lık alana (kaportaya) odaklanıyoruz.
        h, w = crop.shape[:2]
        center_crop = crop[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]
        
        if center_crop.size == 0:
            center_crop = crop # Fallback (Çok küçük kırpıntılar için)

        pixels = center_crop.reshape((-1, 3))
        pixels = np.float32(pixels)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 3
        _, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        centers = np.uint8(centers)
        counts = np.bincount(labels.flatten())
        
        # 2. Kümeleri piksel sayısına göre büyükten küçüğe sırala
        sorted_indices = np.argsort(counts)[::-1]
        
        best_color = "Unknown"
        
        # 3. Asfalt/Gölge Elemesi (Heuristic Priority)
        for idx in sorted_indices:
            color_bgr = centers[idx]
            color_bgr_img = np.uint8([[color_bgr]])
            hsv = cv2.cvtColor(color_bgr_img, cv2.COLOR_BGR2HSV)[0][0]
            
            color_name = self._map_to_color_name(hsv)
            
            # En büyük kümeyi varsayılan olarak ata
            if best_color == "Unknown":
                best_color = color_name
                
            # Eğer en baskın renk Gri/Siyah ise bunu direkt kabul etme.
            # Sıradaki kümelere bak; eğer Kırmızı, Mavi gibi "canlı" bir kaporta rengi varsa 
            # asfaltı/gölgeyi ezip o canlı rengi tercih et.
            if color_name not in ["Gray", "Black", "Unknown"]:
                best_color = color_name
                break
                
        return best_color

    def _map_to_color_name(self, hsv):
        h, s, v = hsv
        
        # S (Doygunluk) ve V (Parlaklık) eşik değerleri gerçek dünya ışığına göre esnetildi
        if v < 45: return "Black"
        if v > 190 and s < 45: return "White"
        if 45 <= v <= 190 and s < 45: return "Gray"
        
        # H (Hue) renk tonları OpenCV (0-179) formatına göre düzenlendi
        if h <= 10 or h >= 165: return "Red"
        if 11 <= h <= 35: return "Yellow"
        if 36 <= h <= 85: return "Green"
        if 86 <= h <= 135: return "Blue"
        if 136 <= h <= 164: return "Purple"
        
        return "Unknown"