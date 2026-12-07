import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plate_ocr import compute_iou, extract_plate_text_from_results, normalize_plate_text  # noqa: E402


@pytest.mark.parametrize("raw, expected", [
    ("34AB123", "34AB123"),        # 2 harf + 3 rakam bozulmamalı
    ("34 ab 1234", "34AB1234"),    # boşluk/küçük harf temizlenir
    ("06A1234", "06A1234"),        # 1 harf + 4 rakam
    ("35ABC12", "35ABC12"),        # 3 harf + 2 rakam
    ("O6ABC123", "06ABC123"),      # il kodunda O -> 0
    ("34A8C12", "34ABC12"),        # harf bloğunda 8 -> B
    ("34ABC1Z", "34ABC12"),        # rakam bloğunda Z -> 2
    ("34-AB-123", "34AB123"),      # ayraçlar temizlenir
])
def test_normalize_turkish_plates(raw, expected):
    assert normalize_plate_text(raw) == expected


@pytest.mark.parametrize("raw", [
    "B123XYZ",       # yabancı plaka: dokunulmamalı
    "ABCDEFGH",      # il kodu yok
    "99AB123",       # geçersiz il kodu
    "12345",         # kısa metin
])
def test_normalize_leaves_non_turkish_text(raw):
    assert normalize_plate_text(raw) == raw


def _box(x, y, w=20, h=10):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_extract_joins_fragments_in_reading_order():
    results = [(_box(60, 0), "123", 0.9), (_box(0, 0), "34AB", 0.9)]
    text, score = extract_plate_text_from_results(results)
    assert text == "34AB123"
    assert score > 0.9


def test_extract_rejects_low_confidence():
    assert extract_plate_text_from_results([(_box(0, 0), "34AB123", 0.05)]) == (None, -1.0)


def test_extract_handles_empty():
    assert extract_plate_text_from_results([]) == (None, -1.0)


def test_compute_iou():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
