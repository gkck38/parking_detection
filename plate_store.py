"""
Araç takibi + plaka hafızası + ASENKRON OCR işçisi.

DÜZELTME (donma/çökme): Eskiden OCR, ana video döngüsü içinde senkron
çalışıyordu (frame -> OCR -> sonraki frame). Bölge/varyant sayısı arttıkça
bu, saniyeler süren blokajlara ve "donma" hissine yol açıyordu.
Şimdi OCR işleri bir arka plan thread'ine (ThreadPoolExecutor, 1 worker)
kuyruklanıyor; ana döngü asla OCR'ı beklemiyor, sadece en son bilinen
etiketi çiziyor. Sonuç birkaç kare gecikmeli gelir ama akış donmaz.
"""
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

import config
from plate_ocr import PlateReader


@dataclass
class PlateHistory:
    samples: list = field(default_factory=list)  # [(text, confidence), ...]
    confirmed_plate: str | None = None
    last_seen_frame: int = 0
    last_bbox: tuple | None = None
    ocr_pending: bool = False  # aynı track için birden fazla OCR işi kuyruklanmasın

    def add_sample(self, text: str, confidence: float):
        self.samples.append((text, max(confidence, 0.1)))
        if len(self.samples) > config.SAMPLE_WINDOW:
            self.samples = self.samples[-config.SAMPLE_WINDOW:]

    def stable_candidate(self, minimum_samples: int, min_consensus_ratio: float = config.MIN_CONSENSUS_RATIO):
        """
        DÜZELTME (asla konsensüse ulaşmama): Eskiden sadece TAM OLARAK AYNI
        string'in kaç kere tekrar ettiğine bakılıyordu. Ama her karede OCR
        biraz farklı gürültülü bir varyant üretebiliyor ('34BC123', '3448C123',
        '48BL23', '34ABC123', '3ABC123' gibi) — bunların hiçbiri birebir
        tekrar etmediğinde oylar hiç birikmiyor, plaka asla kesinleşmiyordu.

        Artık: önce örnekler arasında en sık geçen UZUNLUK belirleniyor
        (ağırlıklı), sonra o uzunluktaki örnekler arasında POZİSYON POZİSYONA
        çoğunluk oylaması yapılıyor (her karakter konumu için en çok ağırlık
        alan karakter seçiliyor). Böylece hiçbir tekil okuma tam doğru
        olmasa bile, çoğunluk doğru karakterleri birleştirerek doğru plakayı
        yeniden inşa edebiliyoruz.
        """
        if len(self.samples) < minimum_samples:
            return None

        def sample_weight(text: str, conf: float) -> float:
            # Format'a uyan örnekler daha güvenilir kabul edilip biraz daha
            # ağırlıklı oy alır — belirsiz (uzunluk/karakter) durumlarda
            # doğru plakaya daha hızlı yakınsamayı sağlar.
            return conf * (1.5 if config.PLATE_RE.match(text) else 1.0)

        length_weights: dict[int, float] = {}
        for text, conf in self.samples:
            if not text:
                continue
            length_weights[len(text)] = length_weights.get(len(text), 0.0) + sample_weight(text, conf)

        if not length_weights:
            return None

        mode_length = max(length_weights, key=length_weights.get)
        total_weight = sum(length_weights.values())
        if length_weights[mode_length] / total_weight < min_consensus_ratio:
            return None  # uzunluk bile henüz istikrarlı değil

        same_length_samples = [(t, c) for t, c in self.samples if len(t) == mode_length]

        reconstructed = []
        for position in range(mode_length):
            char_weights: dict[str, float] = {}
            for text, conf in same_length_samples:
                ch = text[position]
                char_weights[ch] = char_weights.get(ch, 0.0) + sample_weight(text, conf)
            best_char = max(char_weights, key=char_weights.get)
            reconstructed.append(best_char)

        return "".join(reconstructed)


class VehiclePlateStore:
    def __init__(self, ocr_engine: PlateReader):
        self.ocr = ocr_engine
        self._history_by_track_id: dict[int, PlateHistory] = {}
        self._plate_owner_by_text: dict[str, int] = {}
        self.max_lost_frames = 30

        self._lock = threading.Lock()
        # 1 worker: EasyOCR Reader nesnesi thread-safe olmayabilir, tek worker
        # ile seri (ama ana döngüden bağımsız) çalıştırıyoruz.
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._jobs_in_flight = 0

    def shutdown(self):
        self._executor.shutdown(wait=True)

    # ---- yardımcılar (lock altında çağrılır) ----
    def _prune_stale_tracks_locked(self, frame_index: int):
        stale_ids = [
            tid for tid, h in self._history_by_track_id.items()
            if (frame_index - h.last_seen_frame) > self.max_lost_frames
        ]
        for tid in stale_ids:
            history = self._history_by_track_id.get(tid)
            if history and history.confirmed_plate:
                if self._plate_owner_by_text.get(history.confirmed_plate) == tid:
                    del self._plate_owner_by_text[history.confirmed_plate]
            del self._history_by_track_id[tid]

    @staticmethod
    def _looks_like_same_vehicle(history: PlateHistory, bbox) -> bool:
        if history.last_bbox is None:
            return True
        px1, py1, px2, py2 = history.last_bbox
        cx1, cy1, cx2, cy2 = bbox
        prev_w, prev_h = max(1, px2 - px1), max(1, py2 - py1)
        curr_w, curr_h = max(1, cx2 - cx1), max(1, cy2 - cy1)
        prev_cx, prev_cy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        curr_cx, curr_cy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
        center_distance = float(np.hypot(curr_cx - prev_cx, curr_cy - prev_cy))
        size_ref = max(40.0, (prev_w + prev_h + curr_w + curr_h) / 4.0)
        area_ratio = (curr_w * curr_h) / float(prev_w * prev_h)
        if area_ratio < 0.20 or area_ratio > 5.00:
            return False
        if center_distance > (3.0 * size_ref):
            return False
        return True

    @staticmethod
    def _is_consistent_with_history(history: "PlateHistory", candidate: str) -> bool:
        """
        Anında onayı sadece şu iki durumda serbest bırakır:
          1) Bu track için henüz başka örnek yok (ilk okuma, çelişecek kanıt yok), veya
          2) Aday, önceki örneklerden biriyle BİREBİR AYNI (gerçek bir tekrar/doğrulama).

        DÜZELTME: İlk denenen bulanık benzerlik (difflib) yaklaşımı işe
        yaramadı — plakalar genelde ortak rakamlar paylaştığından ('06...789'
        gibi), asıl belirleyici kısım (ortadaki harfler) tamamen farklı olsa
        bile genel string benzerliği yapay olarak yüksek çıkıyordu (örn.
        '06X789' ile '06TZ789' %77 "benzer" görünüyordu). Artık sadece
        gerçek bir tekrar anında onaya izin veriyor; aksi hâlde normal
        (pozisyon oylamalı) birikim sürecine bırakılıyor.
        """
        previous = [t for t, c in history.samples if t != candidate]
        if not previous:
            return True  # ilk okuma, henüz çelişen kanıt yok
        return candidate in previous  # sadece birebir tekrar anında onaylanır

    @staticmethod
    def _smart_correction(text: str) -> str:
        num_to_char = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}
        char_to_num = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}

        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())

        if len(cleaned) in (7, 8):
            best_candidate = None
            best_score = -1
            for letter_len in (1, 2, 3):
                for tail_len in (2, 3, 4):
                    if 2 + letter_len + tail_len != len(cleaned):
                        continue
                    head = "".join(char_to_num.get(ch, ch) for ch in cleaned[:2])
                    body = "".join(num_to_char.get(ch, ch) for ch in cleaned[2:2 + letter_len])
                    tail = "".join(char_to_num.get(ch, ch) for ch in cleaned[2 + letter_len:])
                    candidate = f"{head}{body}{tail}"
                    if re.fullmatch(rf"\d{{2}}[A-Z]{{{letter_len}}}\d{{{tail_len}}}", candidate):
                        score = sum(1 for src, dst in zip(cleaned, candidate) if src == dst)
                        if score > best_score:
                            best_score = score
                            best_candidate = candidate

            min_acceptable_score = len(cleaned) - 2
            if best_candidate is not None and best_score >= min_acceptable_score:
                cleaned = best_candidate

        corrected = list(cleaned)

        def get_neighbor(index, step):
            i = index + step
            while 0 <= i < len(corrected):
                if corrected[i].isalnum():
                    return corrected[i]
                i += step
            return None

        for i in range(len(corrected)):
            c = corrected[i]
            prev_c = get_neighbor(i, -1)
            next_c = get_neighbor(i, 1)
            prev_is_alpha = prev_c.isalpha() if prev_c else False
            next_is_alpha = next_c.isalpha() if next_c else False
            prev_is_digit = prev_c.isdigit() if prev_c else False
            next_is_digit = next_c.isdigit() if next_c else False
            if prev_is_alpha and next_is_alpha and c in num_to_char:
                corrected[i] = num_to_char[c]
            elif prev_is_digit and next_is_digit and c in char_to_num:
                corrected[i] = char_to_num[c]

        return "".join(corrected)

    def label_for(self, track_id: int) -> str:
        with self._lock:
            history = self._history_by_track_id.get(track_id)
            if history and history.confirmed_plate:
                return history.confirmed_plate
            return f"#{track_id}"

    # ---- ana giriş noktası: her kare için çağrılır, ASLA bloklamaz ----
    def update_from_detection(self, track_id: int, bbox, frame: np.ndarray, frame_index: int):
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        current_bbox = (x1, y1, x2, y2)

        with self._lock:
            self._prune_stale_tracks_locked(frame_index)

            if track_id not in self._history_by_track_id:
                self._history_by_track_id[track_id] = PlateHistory(
                    last_seen_frame=frame_index, last_bbox=current_bbox
                )

            history = self._history_by_track_id[track_id]

            if not self._looks_like_same_vehicle(history, current_bbox):
                if history.confirmed_plate and self._plate_owner_by_text.get(history.confirmed_plate) == track_id:
                    del self._plate_owner_by_text[history.confirmed_plate]
                history = PlateHistory(last_seen_frame=frame_index, last_bbox=current_bbox)
                self._history_by_track_id[track_id] = history

            history.last_seen_frame = frame_index
            history.last_bbox = current_bbox

            should_skip = (
                history.confirmed_plate is not None
                or history.ocr_pending
                or (frame_index + track_id) % config.OCR_INTERVAL != 0
                or self._jobs_in_flight >= config.MAX_OCR_JOBS_IN_FLIGHT
            )
            if should_skip:
                return

            cropped_vehicle = frame[y1:y2, x1:x2]
            if cropped_vehicle.size == 0 or (x2 - x1) < 90 or (y2 - y1) < 28:
                return

            # Kırpıntının kopyasını alıyoruz: frame nesnesi ana döngüde tekrar
            # kullanılıp üzerine yazılacağı için worker thread'e referans değil
            # bağımsız bir kopya vermemiz gerekiyor.
            crop_copy = cropped_vehicle.copy()
            history.ocr_pending = True
            self._jobs_in_flight += 1

        self._executor.submit(self._ocr_worker, track_id, crop_copy)

    # ---- arka plan thread'inde çalışır ----
    def _ocr_worker(self, track_id: int, crop_copy: np.ndarray):
        try:
            raw_text, raw_conf = self.ocr.read_best(crop_copy)
        except Exception as exc:
            if config.DEBUG_OCR:
                print(f"[OCR-WORKER-HATA] track #{track_id}: {exc}")
            raw_text, raw_conf = None, -1.0

        with self._lock:
            self._jobs_in_flight = max(0, self._jobs_in_flight - 1)
            history = self._history_by_track_id.get(track_id)
            if history is None:
                return  # track bu sırada silinmiş (stale) olabilir
            history.ocr_pending = False

            if not raw_text:
                if config.DEBUG_OCR:
                    print(f"[OCR] track #{track_id}: hiçbir aday bulunamadı")
                return

            corrected_plate = self._smart_correction(raw_text)
            history.add_sample(corrected_plate, raw_conf)
            if config.DEBUG_OCR:
                print(f"[OCR] track #{track_id}: '{raw_text}' -> düzeltilmiş '{corrected_plate}' "
                      f"(conf={raw_conf:.2f}, örnek sayısı={len(history.samples)})")

            # DÜZELTME: format tam uyuyorsa ve güven çok yüksekse, örnek
            # birikmesini beklemeden anında kesinleştir. Aksi hâlde her
            # karede biraz farklı gürültülü varyant geldiğinde konsensüs
            # asla oluşamayıp doğru okuma bile boşa gidiyordu.
            #
            # DÜZELTME 2 (tutarlılık kontrolü): Tek bir yüksek güvenli okuma,
            # önceki örneklerle çelişse bile anında kilitleniyordu (örn.
            # '06X789', '06X7789', '06IZ789' gibi üç örnek "IZ" gösterirken,
            # tek seferlik '06TZ789' (conf=0.74) hepsini görmezden gelip
            # yanlışlıkla kesinleşiyordu). Artık yeni aday, aynı uzunluktaki
            # ÖNCEKİ örneklerle karakter bazında en az %50 örtüşmüyorsa
            # anında onaylanmıyor; normal oylama sürecine bırakılıyor.
            is_instant_worthy = (
                raw_conf >= config.INSTANT_CONFIRM_CONFIDENCE
                and config.PLATE_RE.match(corrected_plate) is not None
                and self._is_consistent_with_history(history, corrected_plate)
            )

            candidate = corrected_plate if is_instant_worthy else history.stable_candidate(config.MIN_PLATE_SAMPLES)
            if candidate is None:
                return

            owner_track_id = self._plate_owner_by_text.get(candidate)
            if owner_track_id is not None and owner_track_id != track_id:
                history.samples = [(t, c) for (t, c) in history.samples if t != candidate]
                if config.DEBUG_OCR:
                    print(f"[OCR] '{candidate}' zaten track #{owner_track_id}'e ait, "
                          f"track #{track_id} için reddedildi")
                return

            history.confirmed_plate = candidate
            self._plate_owner_by_text[candidate] = track_id
            print(f"[SİSTEM ONAYI] Geçici ID: #{track_id} -> Kalıcı Plaka: {history.confirmed_plate}")