import cv2
import numpy as np

class VehicleColorEstimator:
    def __init__(self):
        pass

    def estimate(self, crop):
        if crop is None or crop.size == 0:
            return "Unknown"

        # AGRESİF KIRPMA (Sadece kaporta ve tampona odaklan)
        # Camları (Üst %55) ve Asfaltı (Alt %10) tamamen çöpe at!
        h, w = crop.shape[:2]
        center = crop[int(h*0.55):int(h*0.90), int(w*0.3):int(w*0.7)]
        
        if center.size == 0: 
            center = crop
        
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:,:,0]
        s_channel = hsv[:,:,1]
        v_channel = hsv[:,:,2]
        
        # Sadece zifiri karanlık gölgeleri ve güneş patlamalarını yoksay
        mask = (v_channel > 30) & (v_channel < 230) & (s_channel > 15)
        valid_h = h_channel[mask]
        
        # Eğer tamponda hiç "renkli" piksel yoksa araç gerçekten renksizdir
        if len(valid_h) < (center.shape[0] * center.shape[1] * 0.05):
            avg_v = np.mean(v_channel)
            if avg_v < 60: return "Black"
            elif avg_v > 180: return "White"
            else: return "Gray"
            
        # Tampon renkliyse, en çok tekrar eden rengi bul
        counts = np.bincount(valid_h)
        dominant_h = np.argmax(counts)
        
        return self._map_to_color_name(dominant_h)

    def _map_to_color_name(self, h):
        if h <= 10 or h >= 165: return "Red"
        if 11 <= h <= 30: return "Yellow"
        if 31 <= h <= 85: return "Green"
        if 86 <= h <= 135: return "Blue"
        if 136 <= h <= 164: return "Purple"
        return "Unknown"