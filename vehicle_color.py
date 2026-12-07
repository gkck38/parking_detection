"""HSV histogramına dayalı basit araç rengi tahmini."""
import cv2
import numpy as np


class VehicleColorEstimator:
    # Bu doygunluğun altındaki pikseller renksiz (gri tonlu) kabul edilir;
    # gökyüzü yansımaları ve asfalt griliği böylece elenir.
    MIN_SATURATION = 50
    MIN_VALUE = 30
    MAX_VALUE = 230
    # Renkli piksel oranı bunun altındaysa araç akromatik (siyah/gri/beyaz) sayılır.
    MIN_CHROMATIC_RATIO = 0.10

    def estimate(self, crop) -> str:
        if crop is None or crop.size == 0:
            return "Unknown"

        # Arka planı ve camları dışarıda bırakmak için gövde merkezine odaklan
        h, w = crop.shape[:2]
        center = crop[int(h * 0.3):int(h * 0.8), int(w * 0.3):int(w * 0.7)]
        if center.size == 0:
            center = crop

        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        mask = (v_ch > self.MIN_VALUE) & (v_ch < self.MAX_VALUE) & (s_ch > self.MIN_SATURATION)
        valid_h = h_ch[mask]

        if valid_h.size < center.shape[0] * center.shape[1] * self.MIN_CHROMATIC_RATIO:
            avg_v = float(np.mean(v_ch))
            if avg_v < 60:
                return "Black"
            if avg_v > 175:
                return "White"
            return "Gray"

        dominant_h = int(np.argmax(np.bincount(valid_h)))
        return self.hue_to_name(dominant_h)

    @staticmethod
    def hue_to_name(h: int) -> str:
        """OpenCV hue değerini (0-179) renk adına çevirir."""
        if h <= 10 or h >= 165:
            return "Red"
        if h <= 30:
            return "Yellow"
        if h <= 80:
            return "Green"
        if h <= 135:
            return "Blue"
        return "Purple"
