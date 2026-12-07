"""
Plaka bölgesi bulma ve OCR okuma.

Akış: araç kesiti -> aday plaka bölgeleri (Haar + kontur) -> ön işleme
varyantları -> EasyOCR -> metin birleştirme/normalizasyon -> skor.
"""
import math
import re

import cv2
import numpy as np

import config

# OCR'ın sık karıştırdığı karakterler
CHAR_TO_DIGIT = {"B": "8", "O": "0", "Q": "0", "D": "0", "Z": "2", "S": "5",
                 "G": "6", "I": "1", "L": "1", "T": "7", "A": "4"}
DIGIT_TO_CHAR = {"8": "B", "0": "O", "2": "Z", "5": "S", "6": "G", "1": "I",
                 "7": "T", "4": "A", "3": "B"}

# Türkiye plakalarında geçerli (harf sayısı, rakam sayısı) kombinasyonları
TR_LAYOUTS = [(2, 3), (2, 4), (3, 2), (3, 3), (1, 4)]


def _to_digits(chars: str):
    """Karakterleri rakama çevirir; (sonuç, değişiklik sayısı) döner. Çevrilemezse None."""
    out, changes = [], 0
    for ch in chars:
        if ch.isdigit():
            out.append(ch)
        elif ch in CHAR_TO_DIGIT:
            out.append(CHAR_TO_DIGIT[ch])
            changes += 1
        else:
            return None
    return "".join(out), changes


def _to_letters(chars: str):
    """Karakterleri harfe çevirir; (sonuç, değişiklik sayısı) döner. Çevrilemezse None."""
    out, changes = [], 0
    for ch in chars:
        if ch.isalpha():
            out.append(ch)
        elif ch in DIGIT_TO_CHAR:
            out.append(DIGIT_TO_CHAR[ch])
            changes += 1
        else:
            return None
    return "".join(out), changes


def _coerce_turkish_plate(text: str):
    """
    Metni geçerli bir TR plakasına en az karakter değişikliğiyle uydurmaya çalışır.
    Uymuyorsa None döner.
    """
    if len(text) not in (7, 8):
        return None

    city = _to_digits(text[:2])
    if city is None:
        return None
    city_str, city_changes = city
    if not 1 <= int(city_str) <= 81:
        return None

    rest = text[2:]
    best, best_changes = None, None
    for n_letters, n_digits in TR_LAYOUTS:
        if n_letters + n_digits != len(rest):
            continue
        letters = _to_letters(rest[:n_letters])
        digits = _to_digits(rest[n_letters:])
        if letters is None or digits is None:
            continue
        changes = city_changes + letters[1] + digits[1]
        if best_changes is None or changes < best_changes:
            best, best_changes = city_str + letters[0] + digits[0], changes

    if best and config.TR_PLATE_RE.match(best):
        return best
    return None


def normalize_plate_text(text: str) -> str:
    """
    Metni büyük harfe çevirip alfanümerik olmayan karakterleri atar.
    TR plaka formatına uyuyorsa karıştırılan karakterleri düzeltir; uymuyorsa
    (ör. yabancı plaka) metni olduğu gibi bırakır.
    """
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    return _coerce_turkish_plate(text) or text


def _fragments_from_results(results):
    fragments = []
    for bbox, text, confidence in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        dx = bbox[1][0] - bbox[0][0]
        dy = bbox[1][1] - bbox[0][1]
        fragments.append({
            "text": text,
            "conf": float(confidence),
            "cy": sum(ys) / 4.0,
            "x_min": min(xs),
            "height": max(max(ys) - min(ys), 1.0),
            "rotation": math.degrees(math.atan2(dy, dx)),
        })
    return fragments


def _group_fragments_into_lines(fragments):
    """Dikeyde yakın parçaları aynı satırda toplar (iki satırlı plakalar için)."""
    ordered = sorted(fragments, key=lambda f: f["cy"])
    used = [False] * len(ordered)
    lines = []
    for i, frag in enumerate(ordered):
        if used[i]:
            continue
        group = [frag]
        used[i] = True
        for j in range(i + 1, len(ordered)):
            if used[j]:
                continue
            other = ordered[j]
            tolerance = (max(frag["height"], other["height"]) * 0.65
                         + abs(frag["rotation"] - other["rotation"]) * 0.1)
            if abs(other["cy"] - frag["cy"]) <= tolerance:
                group.append(other)
                used[j] = True
        group.sort(key=lambda f: f["x_min"])
        lines.append(group)
    return lines


def extract_plate_text_from_results(results):
    """EasyOCR çıktısından (plaka metni, skor) üretir. Geçersizse (None, -1.0)."""
    if not results:
        return None, -1.0
    fragments = _fragments_from_results(results)
    if not fragments:
        return None, -1.0
    lines = _group_fragments_into_lines(fragments)

    whole_text = "".join("".join(f["text"] for f in line) for line in lines)
    normalized = normalize_plate_text(whole_text)
    if not normalized:
        return None, -1.0

    # Karakter sayısıyla ağırlıklandırılmış ortalama güven
    total_chars = sum(max(len(f["text"]), 1) for f in fragments)
    score = sum(f["conf"] * max(len(f["text"]), 1) for f in fragments) / max(total_chars, 1)

    if len(normalized) < 7:
        score *= 0.1
    elif len(normalized) > 10:
        score *= 0.3

    has_letter = any(ch.isalpha() for ch in normalized)
    has_digit = any(ch.isdigit() for ch in normalized)
    if not (has_letter and has_digit):
        score *= 0.3

    if 7 <= len(normalized) <= 9 and config.PLATE_RE.match(normalized):
        score = min(1.0, score * 1.2)

    if score < config.MIN_ACCEPT_CONFIDENCE:
        if config.DEBUG_OCR:
            print(f"    [OCR-ELENDİ] '{normalized}' (skor={score:.2f})")
        return None, -1.0

    if config.DEBUG_OCR:
        print(f"    [OCR-ADAY] '{normalized}' (skor={score:.2f})")
    return normalized, score


def compute_iou(box1, box2):
    """(x, y, w, h) formatındaki iki kutunun IoU değeri."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / float(union) if union > 0 else 0.0


def _aspect_ok(w, h):
    return config.MIN_ASPECT_RATIO <= w / float(h) <= config.MAX_ASPECT_RATIO


class PlateReader:
    def __init__(self, device: str):
        import easyocr  # Ağır bağımlılık; yalnızca okuyucu oluşturulurken yüklenir

        self.reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=(device == "cuda"), verbose=False)
        self._clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_GRID)

        inv_gamma = 1.0 / config.GAMMA
        self._gamma_table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
        ).astype("uint8")

        cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
        self.plate_cascade = cv2.CascadeClassifier()
        if not self.plate_cascade.load(cascade_path):
            print(f"[UYARI] Haar cascade yüklenemedi, yalnızca kontur yöntemi kullanılacak: {cascade_path}")
            self.plate_cascade = None

    def _candidate_regions_haar(self, gray):
        if self.plate_cascade is None:
            return []
        eq = cv2.equalizeHist(gray)
        detections = self.plate_cascade.detectMultiScale(
            eq, scaleFactor=1.05, minNeighbors=5,
            minSize=(config.MIN_PLATE_WIDTH, config.MIN_PLATE_HEIGHT),
        )
        return [
            {"box": (x, y, w, h), "score": w * h}
            for (x, y, w, h) in detections if _aspect_ok(w, h)
        ]

    def _candidate_regions_contour(self, gray):
        enhanced = self._clahe.apply(gray)
        blur = cv2.bilateralFilter(enhanced, 11, 17, 17)

        # Plakalar güçlü dikey kenarlar içerir: yatay gradyan + eşikleme + kapama
        grad_x = cv2.convertScaleAbs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < config.MIN_PLATE_WIDTH or h < config.MIN_PLATE_HEIGHT or not _aspect_ok(w, h):
                continue
            rect_area = w * h
            rectangularity = cv2.contourArea(contour) / float(rect_area)
            density = cv2.countNonZero(thresh[y:y + h, x:x + w]) / float(rect_area)
            if rectangularity > 0.4 and density > 0.3:
                boxes.append({"box": (x, y, w, h), "score": rect_area * rectangularity * density})
        return boxes

    def _candidate_regions(self, vehicle_img):
        """En olası plaka bölgelerini (kenar boşluklu kesitler olarak) döndürür."""
        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        all_boxes = self._candidate_regions_haar(gray) + self._candidate_regions_contour(gray)
        all_boxes.sort(key=lambda item: item["score"], reverse=True)

        selected = []
        for item in all_boxes:
            if all(compute_iou(item["box"], s["box"]) <= 0.3 for s in selected):
                selected.append(item)
                if len(selected) >= config.MAX_CANDIDATE_REGIONS:
                    break

        h, w = vehicle_img.shape[:2]
        crops = []
        for item in selected:
            x, y, cw, ch = item["box"]
            pad_x, pad_y = int(cw * 0.10), int(ch * 0.30)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = vehicle_img[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append(crop)
        return crops

    def _preprocess_variants(self, image):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        w = gray.shape[1]
        if w < config.OCR_UPSCALE_WIDTH:
            scale = config.OCR_UPSCALE_WIDTH / max(w, 1)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        n = config.MAX_VARIANTS_PER_CANDIDATE
        cl1 = self._clahe.apply(gray)
        variants = [cv2.bilateralFilter(cl1, config.BILATERAL_DIAMETER,
                                        config.BILATERAL_SIGMA_COLOR, config.BILATERAL_SIGMA_SPACE)]
        if n >= 2:
            variants.append(cv2.LUT(cl1, self._gamma_table))
        if n >= 3:
            gaussian = cv2.GaussianBlur(cl1, (9, 9), 10.0)
            variants.append(cv2.addWeighted(cl1, 1.5, gaussian, -0.5, 0))
        if n >= 4:
            variants.append(cv2.adaptiveThreshold(
                cl1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2))
        return variants[:n]

    def read_best(self, vehicle_img):
        """Araç kesitindeki en iyi plaka okumasını (metin, skor) olarak döndürür."""
        if vehicle_img is None or vehicle_img.size == 0:
            return None, -1.0

        best_text, best_score = None, -1.0
        for region_idx, candidate in enumerate(self._candidate_regions(vehicle_img)):
            for variant_idx, variant in enumerate(self._preprocess_variants(candidate)):
                try:
                    results = self.reader.readtext(variant, detail=1, paragraph=False, decoder="greedy")
                except Exception as exc:
                    if config.DEBUG_OCR:
                        print(f"    [OCR-HATA] bölge {region_idx} varyant {variant_idx}: {exc}")
                    continue

                text, score = extract_plate_text_from_results(results)
                if text and score > best_score:
                    best_text, best_score = text, score
                if best_score >= config.EARLY_EXIT_CONFIDENCE:
                    return best_text, best_score
        return best_text, best_score
