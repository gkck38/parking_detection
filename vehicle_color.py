import cv2
import numpy as np

class VehicleColorEstimator:
    def __init__(self):
        pass

    def estimate(self, crop):
        if crop is None or crop.size == 0:
            return "Unknown"

        # Kameranın sadece arabanın gövdesine odaklanması için merkez kırpma
        h, w = crop.shape[:2]
        center = crop[int(h*0.3):int(h*0.8), int(w*0.3):int(w*0.7)]
        
        if center.size == 0: 
            center = crop
        
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:,:,0]
        s_channel = hsv[:,:,1]
        v_channel = hsv[:,:,2]
        
        # İŞİN SIRRI BURADA: Saturation (Doygunluk) limitini 15'ten 50'ye çıkardık!
        # Gökyüzü yansımaları ve asfaltın o soğuk "mavimsi" griliğini tamamen çöpe atıyoruz.
        mask = (v_channel > 30) & (v_channel < 230) & (s_channel > 50)
        valid_h = h_channel[mask]
        
        # YÜZDE ORANI: Eğer kameradaki görüntünün %10'undan fazlası GERÇEK, CANLI bir renk içermiyorsa 
        # bu araç kesinlikle renksizdir (Gölgeleri renk sanmayı bırakır)
        if len(valid_h) < (center.shape[0] * center.shape[1] * 0.10):
            avg_v = np.mean(v_channel)
            if avg_v < 60: return "Black"
            elif avg_v > 175: return "White"
            else: return "Gray"
            
        # Araç gerçekten renkliyse en çok geçen tonu bul
        counts = np.bincount(valid_h)
        dominant_h = np.argmax(counts)
        
        return self._map_to_color_name(dominant_h)

    def _map_to_color_name(self, h):
        if h <= 10 or h >= 165: return "Red"
        if 11 <= h <= 30: return "Yellow"
        if 31 <= h <= 80: return "Green"
        if 81 <= h <= 135: return "Blue"
        if 136 <= h <= 164: return "Purple"
        return "Unknown"