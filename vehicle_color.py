import cv2
import numpy as np

class VehicleColorEstimator:
    def __init__(self):
        pass

    def estimate(self, crop):
        if crop is None or crop.size == 0:
            return "Unknown"
        
        # 1. Görüntüyü piksel listesine çevir
        pixels = crop.reshape((-1, 3))
        pixels = np.float32(pixels)

        # 2. KMeans algoritması ile baskın 3 rengi bul
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 3
        _, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # 3. En çok tekrarlanan kümeyi (baskın rengi) seç
        centers = np.uint8(centers)
        counts = np.bincount(labels.flatten())
        dominant_color_bgr = centers[np.argmax(counts)]
        
        # BGR'den HSV'ye çevir ve metin olarak döndür
        dominant_color_bgr_img = np.uint8([[dominant_color_bgr]])
        hsv = cv2.cvtColor(dominant_color_bgr_img, cv2.COLOR_BGR2HSV)[0][0]
        
        return self._map_to_color_name(hsv)

    def _map_to_color_name(self, hsv):
        h, s, v = hsv
        if v < 50: return "Black"
        if v > 200 and s < 40: return "White"
        if 50 <= v <= 200 and s < 50: return "Gray"
        if h <= 10 or h >= 170: return "Red"
        if 11 <= h <= 35: return "Yellow"
        if 36 <= h <= 85: return "Green"
        if 86 <= h <= 130: return "Blue"
        if 131 <= h <= 159: return "Purple"
        return "Unknown"