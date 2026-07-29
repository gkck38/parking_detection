"""
Gelişmiş Plaka Bölgesi Bulma ve OCR Okuma Mantığı (Yüksek FPS ve Stabilite Odaklı)
"""
import os
import re
import math
import cv2
import numpy as np
import easyocr
import config

def normalize_plate_text(text: str) -> str:
    """Uluslararası plakaları bozmadan, TR plakalarını örüntü ile düzelten fonksiyon."""
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    
    if len(text) < 7:
        return text
        
    char_to_num = {'B':'3', 'O':'0', 'Q':'0', 'D':'0', 'Z':'2', 'S':'5', 'G':'6', 'I':'1', 'L':'4', 'A':'4'}
    num_to_char = {'3':'B', '0':'O', '2':'Z', '5':'S', '6':'G', '8':'B', '1':'I', '4':'A'}
    
    c1 = char_to_num.get(text[0], text[0])
    c2 = char_to_num.get(text[1], text[1])
    
    if c1.isdigit() and c2.isdigit():
        city_code = int(c1 + c2)
        if 1 <= city_code <= 81:
            fixed = list(text)
            fixed[0] = c1
            fixed[1] = c2
            
            if len(fixed) > 2:
                fixed[2] = num_to_char.get(fixed[2], fixed[2])
                
            for i in range(len(fixed)-1, 2, -1):
                if fixed[i].isdigit() or char_to_num.get(fixed[i], fixed[i]).isdigit():
                    fixed[i] = char_to_num.get(fixed[i], fixed[i])
                else:
                    break 
                    
            candidate = "".join(fixed)
            
            if 7 <= len(candidate) <= 9 and re.match(r"^(0[1-9]|[1-7][0-9]|8[0-1])[A-Z]{1,3}\d{2,4}$", candidate):
                return candidate
                
    return text

def _fragments_from_results(results):
    fragments = []
    for bbox, text, confidence in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        
        dx = bbox[1][0] - bbox[0][0]
        dy = bbox[1][1] - bbox[0][1]
        angle = math.degrees(math.atan2(dy, dx))
        
        fragments.append({
            "text": text,
            "conf": float(confidence),
            "cy": sum(ys) / 4.0,
            "x_min": min(xs),
            "width": max(w, 1.0),
            "height": max(h, 1.0),
            "rotation": angle
        })
    return fragments

def _group_fragments_into_lines(fragments):
    ordered = sorted(fragments, key=lambda f: f["cy"])
    used = [False] * len(ordered)
    lines = []
    for i, frag in enumerate(ordered):
        if used[i]: continue
        group = [frag]
        used[i] = True
        for j in range(i + 1, len(ordered)):
            if used[j]: continue
            other = ordered[j]
            base_tolerance = max(frag["height"], other["height"]) * 0.65
            angle_diff_penalty = abs(frag["rotation"] - other["rotation"]) * 0.1
            adaptive_tolerance = base_tolerance + angle_diff_penalty
            
            if abs(other["cy"] - frag["cy"]) <= adaptive_tolerance:
                group.append(other)
                used[j] = True
        group.sort(key=lambda f: f["x_min"])
        lines.append(group)
    return lines

def extract_plate_text_from_results(results):
    if not results: return None, -1.0
    fragments = _fragments_from_results(results)
    if not fragments: return None, -1.0
    lines = _group_fragments_into_lines(fragments)

    whole_text = "".join("".join(f["text"] for f in line) for line in lines)
    normalized = normalize_plate_text(whole_text)
    
    total_chars = sum(max(len(f["text"]), 1) for line in lines for f in line)
    base_conf = sum(f["conf"] * max(len(f["text"]), 1) for line in lines for f in line) / max(total_chars, 1)

    score = base_conf
    
    if len(normalized) < 7:
        score *= 0.1 
    elif len(normalized) > 10:
        score *= 0.3 
    
    has_letter = any(ch.isalpha() for ch in normalized)
    has_digit = any(ch.isdigit() for ch in normalized)
    if not has_letter or not has_digit:
        score *= 0.3 
        
    if 7 <= len(normalized) <= 9 and config.PLATE_RE.match(normalized):
        score = min(1.0, score * 1.2) 

    if score < config.MIN_ACCEPT_CONFIDENCE:
        if config.DEBUG_OCR:
            print(f"    [OCR-ELE] '{normalized}' (skor={score:.2f})")
        return None, -1.0

    if config.DEBUG_OCR:
        print(f"    [OCR-ADAY] '{normalized}' (skor={score:.2f})")
    
    return normalized, score

def compute_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1+w1, x2+w2), min(y1+h1, y2+h2)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0

class PlateReader:
    def __init__(self, device: str):
        self.reader = easyocr.Reader(["en"], gpu=(device == "cuda"), verbose=False)
        self._ocr_cache = {} 
        
        cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
        self.plate_cascade = cv2.CascadeClassifier()
        if not self.plate_cascade.load(cascade_path):
            print(f"[UYARI] Cascade yüklenemedi: {cascade_path}")
            self.plate_cascade = None

        if config.DEBUG_SAVE_CROPS:
            os.makedirs(config.DEBUG_CROPS_DIR, exist_ok=True)
        self._saved_crop_count = 0

    def _candidate_regions_haar(self, vehicle_img):
        if self.plate_cascade is None or vehicle_img is None or vehicle_img.size == 0: return []
        h, w = vehicle_img.shape[:2]
        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        # FİLTRE GÜÇLENDİRİLDİ: Izgarayı plaka sanmasın diye minNeighbors=5 ve minSize=(40,12) yapıldı.
        raw_detections = self.plate_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(40, 12))
        
        scored_boxes = []
        for (x, y, cw, ch) in raw_detections:
            aspect_ratio = cw / float(ch)
            if 1.5 <= aspect_ratio <= 6.0: 
                score = cw * ch
                scored_boxes.append({"box": (x, y, cw, ch), "score": score, "source": "haar"})
        return scored_boxes

    def _candidate_regions_contour(self, vehicle_img):
        if vehicle_img is None or vehicle_img.size == 0: return []
        h, w = vehicle_img.shape[:2]
        gray = cv2.cvtColor(vehicle_img, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        
        grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        _, thresh = cv2.threshold(abs_grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        scored_boxes = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            # FİLTRE GÜÇLENDİRİLDİ: Çöpleri elemek için minSize=(40,12) geri getirildi.
            if cw < 40 or ch < 12: continue
            
            aspect_ratio = cw / float(ch)
            if not (1.5 <= aspect_ratio <= 7.0): continue
            
            rect_area = cw * ch
            contour_area = cv2.contourArea(contour)
            rectangularity = contour_area / float(rect_area) if rect_area > 0 else 0
            
            density = cv2.countNonZero(thresh[y:y+ch, x:x+cw]) / float(rect_area)
            
            if rectangularity > 0.4 and density > 0.3:
                score = rect_area * rectangularity * density
                scored_boxes.append({"box": (x, y, cw, ch), "score": score, "source": "contour"})
                
        return scored_boxes

    def _candidate_regions(self, vehicle_img):
        if vehicle_img is None or vehicle_img.size == 0: return []
        
        haar_boxes = self._candidate_regions_haar(vehicle_img)
        contour_boxes = self._candidate_regions_contour(vehicle_img)
        
        all_boxes = haar_boxes + contour_boxes
        all_boxes.sort(key=lambda item: item["score"], reverse=True)
        
        final_candidates = []
        h, w = vehicle_img.shape[:2]
        
        for item in all_boxes:
            box = item["box"]
            overlap = False
            for f_item in final_candidates:
                if compute_iou(box, f_item["box"]) > 0.3:
                    overlap = True
                    break
            if not overlap:
                final_candidates.append(item)
                if len(final_candidates) >= config.MAX_CANDIDATE_REGIONS:
                    break
                    
        crops = []
        for item in final_candidates:
            x, y, cw, ch = item["box"]
            pad_x, pad_y = int(cw * 0.10), int(ch * 0.30)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = vehicle_img[y1:y2, x1:x2]
            if crop.size > 0: crops.append(crop)
            
        return crops

    def _preprocess_variants(self, image):
        if image is None or image.size == 0: return []
        rgb = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        
        if w < 320:
            scale = 320 / max(w, 1)
            # Sadece OCR'a girecek olan ufacık plaka kesitini büyütürken LANCZOS4 kullanıyoruz
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if len(rgb.shape) == 3 else rgb
        
        variants = []
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl1 = clahe.apply(gray)
        bi1 = cv2.bilateralFilter(cl1, 9, 75, 75)
        variants.append(cv2.cvtColor(bi1, cv2.COLOR_GRAY2RGB))
        
        if config.MAX_VARIANTS_PER_CANDIDATE >= 2:
            gamma = 1.5
            invGamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
            gamma_img = cv2.LUT(cl1, table)
            variants.append(cv2.cvtColor(gamma_img, cv2.COLOR_GRAY2RGB))
            
        if config.MAX_VARIANTS_PER_CANDIDATE >= 3:
            gaussian = cv2.GaussianBlur(cl1, (9,9), 10.0)
            unsharp = cv2.addWeighted(cl1, 1.5, gaussian, -0.5, 0, cl1)
            variants.append(cv2.cvtColor(unsharp, cv2.COLOR_GRAY2RGB))
            
        if config.MAX_VARIANTS_PER_CANDIDATE >= 4:
            thresh = cv2.adaptiveThreshold(cl1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            variants.append(cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB))

        return variants[:config.MAX_VARIANTS_PER_CANDIDATE]

    def _maybe_save_debug_crop(self, image, region_idx, variant_idx):
        if not getattr(config, 'DEBUG_SAVE_CROPS', False) or image is None or image.size == 0:
            return
        if self._saved_crop_count >= getattr(config, 'DEBUG_MAX_SAVED_CROPS', 100):
            return
        filename = os.path.join(
            config.DEBUG_CROPS_DIR, f"{self._saved_crop_count:04d}_r{region_idx}_v{variant_idx}.png"
        )
        cv2.imwrite(filename, image)
        self._saved_crop_count += 1

    def read_best(self, vehicle_img):
        best_text, best_score = None, -1.0
        
        # BÜYÜK HATA TEMİZLENDİ! Arabayı komple 2.0x büyütüp sistemi boğan o satırlar silindi.
        # Görüntü direkt aday bulucuya gidiyor.
        regions = self._candidate_regions(vehicle_img)
        
        for region_idx, candidate in enumerate(regions):
            region_best_score = -1.0
            
            for variant_idx, variant in enumerate(self._preprocess_variants(candidate)):
                self._maybe_save_debug_crop(variant, region_idx, variant_idx)
                
                variant_hash = hash(variant.tobytes())
                if variant_hash in self._ocr_cache:
                    results = self._ocr_cache[variant_hash]
                else:
                    try:
                        results = self.reader.readtext(variant, detail=1, paragraph=False, decoder="greedy")
                        self._ocr_cache[variant_hash] = results
                    except Exception as exc:
                        if getattr(config, 'DEBUG_OCR', False): 
                            print(f"    [OCR-HATA] bölge {region_idx} varyant {variant_idx}: {exc}")
                        continue

                text, score = extract_plate_text_from_results(results)
                
                if text and score > best_score:
                    best_text, best_score = text, score
                if score > region_best_score:
                    region_best_score = score
                    
                if region_best_score >= getattr(config, 'INSTANT_CONFIRM_CONFIDENCE', 0.85):
                    break
            
            if best_score >= getattr(config, 'EARLY_EXIT_CONFIDENCE', 0.70):
                break
                
        self._ocr_cache.clear()
        return best_text, best_score