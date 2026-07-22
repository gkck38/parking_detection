"""
Plaka bölgesi bulma ve OCR okuma mantığı.

DÜZELTME (yanlış bölge okuma): Loglarda görülen '&:183:J', '[:656-XH' gibi
tamamen anlamsız okumalar, aslında plaka değil aracın kaporta/ızgara/gölge
dokusunun OCR'a verilmesinden kaynaklanıyordu. Kontur tabanlı sezgisel arama
+ "tüm aracı dene" fallback'i, plaka olmayan alanları OCR'a sokuyordu.

Artık birincil yöntem: OpenCV'nin hazır plaka Haar cascade'i
(haarcascade_russian_plate_number.xml, opencv-python ile birlikte gelir,
ekstra indirme gerekmez). Bu, gerçek plaka-şekilli dikdörtgenleri kontur
sezgisellerinden çok daha güvenilir bulur. Kontur yöntemi ikincil yedek
olarak kalıyor, "tüm araç" fallback'i tamamen kaldırıldı (gürültü kaynağıydı).
"""
import os
import re
import cv2
import numpy as np
import easyocr

import config


def normalize_plate_text(text: str) -> str:
    # DÜZELTME: Arapça'ya dair her şey kaldırıldı — artık sadece Latin harf/rakam
    # bırakılıyor, boşluk/tire/noktalama gibi her şey siliniyor.
    return re.sub(r"[^A-Za-z0-9]", "", text.upper())


def _fragments_from_results(results):
    """easyocr sonuçlarını (metin, güven, konum) sözlüklerine çevirir."""
    fragments = []
    for bbox, text, confidence in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        fragments.append({
            "text": text,
            "conf": float(confidence),
            "cy": sum(ys) / 4.0,
            "x_min": min(xs),
            "height": max(ys) - min(ys) if ys else 1.0,
        })
    return fragments


def _group_fragments_into_lines(fragments):
    """
    Aynı satırdaki (dikey konumu birbirine yakın) parçaları bir araya toplar.
    EasyOCR paragraph=False modunda '34 ABC 123' gibi bir plakayı '34', 'ABC',
    '123' şeklinde AYRI parçalar olarak döndürebiliyor; bu fonksiyon olmadan
    her parça tek başına değerlendirilip (çok kısa diye) eleniyordu.
    """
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
            tolerance = max(frag["height"], other["height"], 1.0) * 0.75
            if abs(other["cy"] - frag["cy"]) <= tolerance:
                group.append(other)
                used[j] = True
        group.sort(key=lambda f: f["x_min"])
        lines.append(group)
    return lines


def extract_plate_text_from_results(results):
    """
    DÜZELTME (blok blok değerlendirme): Eskiden hem birleştirilmiş satırlar
    hem de her bir parça AYRI AYRI adaylar olarak kurallardan geçiriliyordu.
    Bu, iki soruna yol açıyordu:
      1) Her parça tek başına çok kısa kalıp "uzunluk uygun değil" diye eleniyordu.
      2) Türk formatına (\\d{2}[A-Z]{1,3}\\d{2,4}) uymayan (Arap/Alman/başka
         ülke) plakalar, format eşleşmediği için 0.75 gibi çok yüksek bir
         güven barajına takılıp reddediliyordu.
    Artık bölgedeki TÜM okumalar (satır satır, yukarıdan aşağıya, her satır
    içinde soldan sağa) TEK BİR BÜTÜN metin hâlinde birleştiriliyor ve sadece
    bu bütün, TEK bir aday olarak değerlendiriliyor. Format regex'i artık
    zorunlu bir kapı değil — eşleşirse gereken güven eşiği biraz düşürülüyor,
    eşleşmezse (Türk olmayan format) normal eşik yeterli oluyor.
    """
    if not results:
        return None, -1.0

    fragments = _fragments_from_results(results)
    if not fragments:
        return None, -1.0

    lines = _group_fragments_into_lines(fragments)  # yukarıdan aşağıya, her satır soldan sağa

    whole_text = "".join("".join(f["text"] for f in line) for line in lines)
    total_chars = sum(max(len(f["text"]), 1) for line in lines for f in line)
    whole_conf = sum(f["conf"] * max(len(f["text"]), 1) for line in lines for f in line) / max(total_chars, 1)

    normalized = normalize_plate_text(whole_text)

    reason = None
    if not (4 <= len(normalized) <= 12):
        reason = f"uzunluk uygun değil ({len(normalized)})"
    else:
        has_letter = any(ch.isalpha() for ch in normalized)
        has_digit = any(ch.isdigit() for ch in normalized)
        if not has_letter or not has_digit:
            reason = "harf+rakam kombinasyonu yok"
        else:
            # Format eşleşiyorsa (TR/genel Latin/Arap desenleri) biraz daha
            # düşük güvenle de kabul ediyoruz; eşleşmiyorsa (farklı/tanınmayan
            # bir ülke formatı) normal eşik zaten yeterli — artık ekstra
            # ceza yok.
            required_conf = config.MIN_ACCEPT_CONFIDENCE
            if config.PLATE_RE.match(normalized):
                required_conf = config.MIN_ACCEPT_CONFIDENCE * 0.7
            if whole_conf < required_conf:
                reason = f"güven çok düşük ({whole_conf:.2f} < {required_conf:.2f})"

    if reason:
        if config.DEBUG_OCR:
            print(f"    [OCR-ELE] '{whole_text}' -> '{normalized}' (conf={whole_conf:.2f}) : {reason}")
        return None, -1.0

    if config.DEBUG_OCR:
        print(f"    [OCR-ADAY] '{whole_text}' -> '{normalized}' (conf={whole_conf:.2f})")

    return normalized, whole_conf


class PlateReader:
    def __init__(self, device: str):
        # DÜZELTME: Arapça kaldırıldı — "en"+"ar" karışık model, Latin harfleri
        # (özellikle 'A') Arapça rakamlarıyla (٨=8 gibi) karıştırıyordu.
        # Artık sadece Latin/İngilizce modeli kullanılıyor, çok daha temiz.
        self.reader = easyocr.Reader(["en"], gpu=(device == "cuda"), verbose=False)

        cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
        self.plate_cascade = cv2.CascadeClassifier(cascade_path)
        if self.plate_cascade.empty():
            print(f"[UYARI] Plaka cascade dosyası yüklenemedi: {cascade_path}. "
                  f"Sadece kontur tabanlı yedek yöntem kullanılacak.")
            self.plate_cascade = None

        if config.DEBUG_SAVE_CROPS:
            os.makedirs(config.DEBUG_CROPS_DIR, exist_ok=True)
        self._saved_crop_count = 0

    # ---- 1) Haar cascade ile plaka lokalizasyonu (birincil, en güvenilir) ----
    def _candidate_regions_haar(self, vehicle_img):
        if self.plate_cascade is None or vehicle_img is None or vehicle_img.size == 0:
            return []

        h, w = vehicle_img.shape[:2]
        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        detections = self.plate_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 12)
        )

        detections = sorted(detections, key=lambda box: box[2] * box[3], reverse=True)

        candidates = []
        for (x, y, cw, ch) in detections[:config.MAX_CANDIDATE_REGIONS]:
            pad_x, pad_y = int(cw * 0.10), int(ch * 0.30)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = vehicle_img[y1:y2, x1:x2]
            if crop.size > 0:
                candidates.append(crop)
        return candidates

    # ---- 2) Kontur tabanlı arama (yedek, Haar hiçbir şey bulamazsa devreye girer) ----
    def _candidate_regions_contour(self, vehicle_img):
        h, w = vehicle_img.shape[:2]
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
        candidates = []
        for _, (x, y, cw, ch) in scored[:config.MAX_CANDIDATE_REGIONS]:
            pad_x, pad_y = int(cw * 0.08), int(ch * 0.25)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = vehicle_img[y1:y2, x1:x2]
            if crop.size > 0:
                candidates.append(crop)
        return candidates

    def _candidate_regions(self, vehicle_img):
        if vehicle_img is None or vehicle_img.size == 0:
            return []

        candidates = self._candidate_regions_haar(vehicle_img)
        if not candidates:
            candidates = self._candidate_regions_contour(vehicle_img)

        # DÜZELTME: "tüm aracı dene" fallback'i kaldırıldı — kaporta/ızgara
        # dokusunun plaka gibi okunmasının ana sebebiydi. Tek kalan fallback,
        # plakanın en olası olduğu alt şerit (daha dar, daha az gürültülü).
        h = vehicle_img.shape[0]
        candidates.append(vehicle_img[int(h * 0.55):h, :])

        return candidates

    def _preprocess_variants(self, image):
        if image is None or image.size == 0:
            return []

        rgb = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if w < 320:
            scale = 320 / max(w, 1)
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if len(rgb.shape) == 3 else rgb
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.bilateralFilter(enhanced, 7, 50, 50)

        variants = [cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)]

        if config.MAX_VARIANTS_PER_CANDIDATE >= 2:
            variants.append(cv2.cvtColor(cv2.bitwise_not(enhanced), cv2.COLOR_GRAY2RGB))

        if config.MAX_VARIANTS_PER_CANDIDATE >= 3:
            _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2RGB))

        return variants[:config.MAX_VARIANTS_PER_CANDIDATE]

    def _maybe_save_debug_crop(self, image, region_idx, variant_idx):
        """DEBUG_SAVE_CROPS açıkken adayları diske yazar. Plakanın gerçekten
        hangi bölgede olduğunu GÖZLE görüp doğrulamak için kullanın."""
        if not config.DEBUG_SAVE_CROPS or image is None or image.size == 0:
            return
        if self._saved_crop_count >= config.DEBUG_MAX_SAVED_CROPS:
            return
        filename = os.path.join(
            config.DEBUG_CROPS_DIR, f"{self._saved_crop_count:04d}_r{region_idx}_v{variant_idx}.png"
        )
        cv2.imwrite(filename, image)
        self._saved_crop_count += 1

    def read_best(self, vehicle_img):
        best_text, best_conf = None, -1.0

        regions = self._candidate_regions(vehicle_img)
        for region_idx, candidate in enumerate(regions):
            candidate_best_conf = -1.0
            for variant_idx, variant in enumerate(self._preprocess_variants(candidate)):
                self._maybe_save_debug_crop(variant, region_idx, variant_idx)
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
                    break

            if best_conf >= config.EARLY_EXIT_CONFIDENCE:
                break

        return best_text, best_conf