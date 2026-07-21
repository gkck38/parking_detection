"""
Plaka bölgesi bulma ve OCR okuma mantığı.
"""
import re
import cv2
import numpy as np
import easyocr

import config


def normalize_plate_text(text: str) -> str:
    # OCR'ın uydurduğu Arapça/Farsça rakamları standart Latin rakamlarına (0-9) çevirir.
    arabic_to_latin = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    text = text.translate(arabic_to_latin)
    return re.sub(r"[^\w]", "", text.upper(), flags=re.UNICODE)


def extract_plate_text_from_results(results):
    """
    easyocr.readtext() çıktısından en güvenilir plaka adayını (text, confidence) döner.

    DÜZELTME: Eski filtre "has_letter AND has_digit AND (regex_eşleşme OR conf>=0.82)"
    şeklindeydi -> gerçek dünya OCR güvenleri genelde 0.5-0.7 civarında kaldığından
    neredeyse hiçbir okuma kabul edilmiyordu. Artık:
      - Harf+rakam şartı hâlâ var (saf gürültüyü elemek için gerekli).
      - Regex eşleşmiyorsa istenen minimum güven config.MIN_ACCEPT_CONFIDENCE'e düşürüldü.
      - DEBUG_OCR açıkken elenen/kabul edilen her aday konsola yazılır.
    """
    best_text, best_confidence = None, -1.0
    for bbox, text, confidence in results:
        normalized = normalize_plate_text(text)
        confidence = float(confidence)

        reason = None
        if not (4 <= len(normalized) <= 12):
            reason = f"uzunluk uygun değil ({len(normalized)})"
        else:
            has_letter = any(ch.isalpha() for ch in normalized)
            has_digit = any(ch.isdigit() for ch in normalized)
            if not has_letter or not has_digit:
                reason = "harf+rakam kombinasyonu yok"
            elif confidence < config.MIN_ACCEPT_CONFIDENCE:
                reason = f"güven çok düşük ({confidence:.2f})"
            elif not config.PLATE_RE.match(normalized) and confidence < 0.75:
                reason = f"format eşleşmedi ve güven yetersiz ({confidence:.2f})"

        if reason:
            if config.DEBUG_OCR:
                print(f"    [OCR-ELE] '{text}' -> '{normalized}' (conf={confidence:.2f}) : {reason}")
            continue

        if config.DEBUG_OCR:
            print(f"    [OCR-ADAY] '{text}' -> '{normalized}' (conf={confidence:.2f})")

        if confidence > best_confidence:
            best_confidence = confidence
            best_text = normalized

    return best_text, best_confidence


class PlateReader:
    """
    Farklı konumlardaki ve farklı renklerdeki plakaları bulabilmek için:
      1) Kontur/kenar tabanlı aday bölge arama
      2) Birden fazla ön işleme varyantı (renk/kontrast bağımsız)
    kullanır. Derinlik (region/varyant sayısı) config.py'den ayarlanır;
    donma yaşarsanız oradan düşürün.
    """

    def __init__(self, device: str):
        self.reader = easyocr.Reader(["en", "ar"], gpu=(device == "cuda"), verbose=False)

    def _candidate_regions(self, vehicle_img):
        if vehicle_img is None or vehicle_img.size == 0:
            return []

        h, w = vehicle_img.shape[:2]
        candidates = []

        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 9, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        scored = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if cw < 35 or ch < 10:
                continue
            aspect_ratio = cw / float(ch)
            if not (1.8 <= aspect_ratio <= 6.0):
                continue
            area_ratio = (cw * ch) / float(w * h)
            if not (0.005 <= area_ratio <= 0.35):
                continue
            score = area_ratio * (1.0 / (1.0 + abs(aspect_ratio - 3.2)))
            scored.append((score, (x, y, cw, ch)))

        scored.sort(key=lambda item: item[0], reverse=True)
        for _, (x, y, cw, ch) in scored[:config.MAX_CANDIDATE_REGIONS]:
            pad_x, pad_y = int(cw * 0.08), int(ch * 0.25)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = vehicle_img[y1:y2, x1:x2]
            if crop.size > 0:
                candidates.append(crop)

        # Fallback: kontur bulunamazsa/plaka beklenmedik yerdeyse alt yarı + tüm araç.
        candidates.append(vehicle_img[int(h * 0.45):h, :])
        candidates.append(vehicle_img)

        return candidates

    def _preprocess_variants(self, image):
        if image is None or image.size == 0:
            return []

        rgb = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if w < 280:
            scale = 280 / max(w, 1)
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if len(rgb.shape) == 3 else rgb
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.bilateralFilter(enhanced, 7, 50, 50)

        variants = [cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)]  # normal (koyu yazı / açık zemin)

        if config.MAX_VARIANTS_PER_CANDIDATE >= 2:
            # Ters çevrilmiş: açık yazı / koyu zemin (renkli/koyu plakalar için)
            variants.append(cv2.cvtColor(cv2.bitwise_not(enhanced), cv2.COLOR_GRAY2RGB))

        if config.MAX_VARIANTS_PER_CANDIDATE >= 3:
            _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2RGB))

        return variants[:config.MAX_VARIANTS_PER_CANDIDATE]

    def read_best(self, vehicle_img):
        best_text, best_conf = None, -1.0

        regions = self._candidate_regions(vehicle_img)
        for region_idx, candidate in enumerate(regions):
            candidate_best_conf = -1.0
            for variant_idx, variant in enumerate(self._preprocess_variants(candidate)):
                try:
                    results = self.reader.readtext(
                        variant, detail=1, paragraph=False, decoder="greedy"
                    )
                except Exception as exc:
                    if config.DEBUG_OCR:
                        print(f"    [OCR-HATA] bölge {region_idx} varyant {variant_idx}: {exc}")
                    continue

                if config.DEBUG_OCR and not results:
                    print(f"    [OCR-BOŞ] bölge {region_idx} varyant {variant_idx}: metin bulunamadı")

                text, conf = extract_plate_text_from_results(results)
                if text and conf > best_conf:
                    best_text, best_conf = text, conf
                if conf > candidate_best_conf:
                    candidate_best_conf = conf

                if candidate_best_conf >= 0.70:
                    break  # bu bölge için yeterince iyi, diğer varyantı deneme

            if best_conf >= config.EARLY_EXIT_CONFIDENCE:
                break  # genel olarak yeterince iyi, diğer bölgeleri deneme

        return best_text, best_conf
